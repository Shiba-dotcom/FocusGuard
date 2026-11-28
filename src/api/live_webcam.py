"""
Quan ly phien Live Webcam Streaming (MJPEG + HUD 4 vung + Dieu khien truc tiep) tren FastAPI.

Thiet ke Thread-Safe Singleton:
- Chi mo duy nhat 1 ket noi camera (`cv2.CAP_DSHOW` tren Windows) trong luong nen `_worker_loop`.
- Nhieu ket noi `GET /webcam/stream` (hoac khi trinh duyet rerender nut bam) cung doc frame JPEG moi nhat
  qua `threading.Condition` ma khong tranh chap thiet bi camera va khong mat lich su `deque(maxlen=12)`.
- Moi lenh dieu khien (`calibrate`, `swap_model`, `toggle_landmarks`, `toggle_mute`, `reset`, `pomodoro_toggle`)
  di qua hang doi `queue.Queue` de thuc thi an toan tuyet doi ngay trong luong xu ly chinh.
"""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
import copy
from pathlib import Path
import queue
import threading
import time
from typing import Any, Deque, Dict, Iterator, Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

from src.api.schemas import LABEL_MAP_EN, LABEL_MAP_VI
from src.app.audio_alert import AsyncAudioAlerter
from src.app.calibrator import SessionCalibrator
from src.app.hud_renderer import HUDRenderer
from src.app.model_loader import CausalHistoryManager, CausalTemporalModelEngine, ModelPrediction
from src.app.pomodoro import PomodoroTimer, recommend_break
from src.app.rule_engine import GeometricRuleEngine, HybridDecision
from src.app.webcam_app import open_video_capture, resize_max_side, resolve_mirror_flag
from src.core.feature_extractor import (
    DEFAULT_WINDOW_SIZE_SEC,
    REF_EAR,
    FrameFeatures,
    aggregate_window_features,
    extract_frame_features,
)


def _encode_placeholder_jpeg(title: str, subtitle: str, accent_bgr: tuple[int, int, int] = (235, 210, 60)) -> bytes:
    canvas = np.full((480, 640, 3), 26, dtype=np.uint8)
    cv2.rectangle(canvas, (20, 170), (620, 310), (38, 42, 48), -1)
    cv2.rectangle(canvas, (20, 170), (620, 310), accent_bgr, 2)
    cv2.putText(canvas, title[:48], (42, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.68, accent_bgr, 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle[:68], (42, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (225, 228, 235), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


class LiveWebcamManager:
    """Bo quan ly luong Live Webcam + HUD + Hybrid ML/Rule Engine phuc vu Web UI."""

    def __init__(
        self,
        engines: Dict[str, CausalTemporalModelEngine],
        face_model_path: Path,
    ) -> None:
        self._base_engines = engines
        self._face_model_path = face_model_path

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cmd_queue: queue.Queue[tuple[int, str]] = queue.Queue()

        self._running: bool = False
        self._source: str = "0"
        self._frame_seq: int = 0
        self._cmd_seq: int = 0
        self._cmd_done_seq: int = 0
        self._latest_jpeg: bytes = _encode_placeholder_jpeg(
            "FocusGuard V2 Live Webcam",
            "Press 'Bat Live Webcam' on Web UI to start camera stream",
        )
        self._status: Dict[str, Any] = self._default_status()

    @staticmethod
    def _default_status() -> Dict[str, Any]:
        return {
            "running": False,
            "source": "0",
            "error": None,
            "fps": 0.0,
            "frames_processed": 0,
            "face_detected": False,
            "model_version": "v2b",
            "model_name": "CatBoost_multiclass_ct",
            "latency_ms": 0.0,
            "calibration_state": "DEFAULT",
            "calibration_progress": 0.0,
            "calibration_message": "DEFAULT (Click 'Hieu chuan 3s')",
            "is_calibrated": False,
            "ear_base": REF_EAR,
            "show_landmarks": True,
            "show_hud_overlay": False,
            "muted": False,
            "history_len": 0,
            "history_maxlen": 12,
            "next_anchor_sec": 0.0,
            "is_warmed_up": False,
            "gatekeeper_passed": False,
            "predicted_class": 0,
            "ml_level": 0,
            "rule_level": 0,
            "label_name": LABEL_MAP_EN[0],
            "label_vi": LABEL_MAP_VI[0],
            "reason": "Camera stopped",
            "risk_score": 0.0,
            "thresholds": [0.67, 1.33],
            "probabilities": {"focused_alert": 1.0, "low_vigilant": 0.0, "drowsy": 0.0},
            "ear": 0.0,
            "ear_raw": 0.0,
            "mar": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
            "roll": 0.0,
            "eye_closed_sec": 0.0,
            "nod_sec": 0.0,
            "yawn_sec": 0.0,
            "away_sec": 0.0,
            "face_lost_sec": 0.0,
            "rule_alert": False,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._status)

    def start(
        self,
        source: str = "0",
        model_version: str = "v2b",
        mirror: Optional[bool] = None,
        show_landmarks: bool = True,
        muted: bool = False,
    ) -> Dict[str, Any]:
        src_clean = str(source).strip() or "0"
        ver_clean = "v2c" if model_version == "v2c" else "v2b"

        with self._lock:
            already_same = self._running and self._thread is not None and self._thread.is_alive() and self._source == src_clean
        if already_same:
            cur_ver = self.get_status().get("model_version", "v2b")
            if cur_ver != ver_clean:
                self.control("swap_model")
            return self.get_status()

        self.stop()

        with self._lock:
            while not self._cmd_queue.empty():
                try:
                    self._cmd_queue.get_nowait()
                except queue.Empty:
                    break
            self._stop_event.clear()
            self._running = True
            self._source = src_clean
            self._frame_seq = 0
            self._cmd_seq = 0
            self._cmd_done_seq = 0
            st = self._default_status()
            st["running"] = True
            st["source"] = src_clean
            st["model_version"] = ver_clean
            st["show_landmarks"] = bool(show_landmarks)
            st["muted"] = bool(muted)
            st["reason"] = "Opening camera..."
            self._status = st

            t = threading.Thread(
                target=self._worker_loop,
                args=(src_clean, ver_clean, mirror, bool(show_landmarks), bool(muted)),
                name="FocusGuardLiveWebcamWorker",
                daemon=True,
            )
            self._thread = t
            t.start()

            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                if self._frame_seq > 0 or self._status.get("error") is not None or not self._running:
                    break
                self._cond.wait(timeout=0.15)

            return copy.deepcopy(self._status)

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        with self._lock:
            t = self._thread
            self._cond.notify_all()
        if t is not None and t.is_alive():
            t.join(timeout=5.0)
        with self._lock:
            self._thread = None
            self._running = False
            self._status["running"] = False
            if self._status.get("error") is None:
                self._status["reason"] = "Camera stopped"
                self._latest_jpeg = _encode_placeholder_jpeg(
                    "FocusGuard V2 Live Webcam",
                    "Camera stopped. Click 'Bat Live Webcam' to resume.",
                )
            self._frame_seq += 1
            self._cond.notify_all()
            return copy.deepcopy(self._status)

    def control(self, action: str) -> Dict[str, Any]:
        valid_actions = {
            "calibrate",
            "swap_model",
            "toggle_landmarks",
            "toggle_mute",
            "toggle_hud",
            "reset",
            "pomodoro_toggle",
            "pomodoro_reset",
        }
        if action not in valid_actions:
            raise ValueError(f"Hành động không hợp lệ: {action}")
        with self._lock:
            if not self._running:
                return copy.deepcopy(self._status)
            self._cmd_seq += 1
            target_cmd_seq = self._cmd_seq
            self._cmd_queue.put((target_cmd_seq, action))
            deadline = time.perf_counter() + 2.0
            while self._running and self._cmd_done_seq < target_cmd_seq and time.perf_counter() < deadline:
                self._cond.wait(timeout=0.1)
            return copy.deepcopy(self._status)

    def mjpeg_generator(self) -> Iterator[bytes]:
        """Sinh luong multipart/x-mixed-replace cho the <img> tren trinh duyet."""
        last_sent_seq = -1
        while True:
            with self._lock:
                if not self._running:
                    jpg = self._latest_jpeg
                    if jpg:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    break
                if self._frame_seq == last_sent_seq:
                    self._cond.wait(timeout=0.5)
                if not self._running:
                    jpg = self._latest_jpeg
                    if jpg:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    break
                seq = self._frame_seq
                jpg = self._latest_jpeg

            if seq != last_sent_seq and jpg:
                last_sent_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

    def _create_landmarker(self) -> Any:
        base_options = mp_python.BaseOptions(
            model_asset_path=str(self._face_model_path),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        )
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)

    def _worker_loop(
        self,
        source: str,
        initial_ver: str,
        mirror: Optional[bool],
        show_landmarks: bool,
        muted: bool,
    ) -> None:
        cv2.setNumThreads(1)
        cap = None
        alerter = AsyncAudioAlerter(cooldown_sec=3.5, muted=muted, dry_run=False)
        try:
            cap, is_webcam = open_video_capture(source)
            use_mirror = resolve_mirror_flag(mirror, is_webcam)
            if not is_webcam:
                alerter.muted = True  # Nguon file video test khong phat am thanh loa ngoai

            video_fps = cap.get(cv2.CAP_PROP_FPS)
            if not video_fps or video_fps <= 1.0 or video_fps > 120.0 or np.isnan(video_fps):
                video_fps = 30.0

            cur_ver = initial_ver
            eng = copy.copy(self._base_engines[cur_ver])
            eng.reset_ema()
            history = CausalHistoryManager(eng.temporal_config, window_size_sec=DEFAULT_WINDOW_SIZE_SEC)
            calibrator = SessionCalibrator()
            rule_engine = GeometricRuleEngine()
            hud = HUDRenderer(show_landmarks=show_landmarks)
            show_hud_overlay = False
            pomodoro = PomodoroTimer(work_sec=1500.0, break_sec=300.0)
            last_pomo_action = "CONTINUE"

            frame_deque: Deque[FrameFeatures] = deque()
            wall_start = time.perf_counter()
            last_wall_tick = wall_start
            session_start_ts: Optional[float] = None
            prev_frame_ts: Optional[float] = None
            last_ml_infer_ts: Optional[float] = None
            last_ml_pred: Optional[ModelPrediction] = None
            last_gatekeeper_passed = False
            last_ts_ms = -1
            frame_idx = 0
            fps_smooth = float(min(video_fps, 30.0))

            tp_ctx = threadpool_limits(limits=1, user_api="openmp") if threadpool_limits is not None else nullcontext()
            with tp_ctx, self._create_landmarker() as landmarker:
                while not self._stop_event.is_set():
                    t_loop_start = time.perf_counter()
                    ret, raw_bgr = cap.read()
                    if not ret or raw_bgr is None:
                        if not is_webcam:
                            # Quay vong video file khi chay che do mo phong stream
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, raw_bgr = cap.read()
                        if not ret or raw_bgr is None:
                            break

                    if use_mirror:
                        raw_bgr = cv2.flip(raw_bgr, 1)

                    proc_bgr = resize_max_side(raw_bgr, max_side=640)
                    h, w = proc_bgr.shape[:2]

                    now_wall = time.perf_counter()
                    ts_sec = now_wall - wall_start
                    ts_ms = int(round(ts_sec * 1000.0))
                    if ts_ms <= last_ts_ms:
                        ts_ms = last_ts_ms + 1
                        ts_sec = ts_ms / 1000.0
                    last_ts_ms = ts_ms

                    if session_start_ts is None:
                        session_start_ts = ts_sec

                    # Xu ly cac lenh dieu khien tu Web UI
                    drained_cmd_seq = 0
                    while True:
                        try:
                            cmd_seq, cmd = self._cmd_queue.get_nowait()
                        except queue.Empty:
                            break
                        drained_cmd_seq = max(drained_cmd_seq, cmd_seq)
                        if cmd == "calibrate":
                            calibrator.start(ts_sec)
                        elif cmd == "swap_model":
                            cur_ver = "v2c" if cur_ver == "v2b" else "v2b"
                            eng = copy.copy(self._base_engines[cur_ver])
                            eng.reset_ema()
                            last_ml_pred = None
                            last_ml_infer_ts = None
                        elif cmd == "toggle_landmarks":
                            hud.toggle_landmarks()
                        elif cmd == "toggle_mute":
                            alerter.toggle_mute()
                        elif cmd == "toggle_hud":
                            show_hud_overlay = not show_hud_overlay
                        elif cmd == "reset":
                            frame_deque.clear()
                            history.reset()
                            eng.reset_ema()
                            rule_engine.reset()
                            alerter.reset_cooldown()
                            session_start_ts = ts_sec
                            last_ml_infer_ts = None
                            last_ml_pred = None
                            last_gatekeeper_passed = False
                        elif cmd == "pomodoro_toggle":
                            pomodoro.toggle(now_wall)
                        elif cmd == "pomodoro_reset":
                            pomodoro.reset()

                    dt_frame = (ts_sec - prev_frame_ts) if prev_frame_ts is not None else (1.0 / 30.0)
                    prev_frame_ts = ts_sec

                    frame_rgb = np.ascontiguousarray(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    det_result = landmarker.detect_for_video(mp_img, ts_ms)

                    raw_feat = extract_frame_features(det_result, w, h, timestamp_sec=ts_sec)
                    calib_done_now = calibrator.update(raw_feat, ts_sec)
                    ml_feat = calibrator.calibrate_for_ml(raw_feat)
                    rule_feat = calibrator.calibrate_for_rule(ml_feat)

                    frame_deque.append(ml_feat)
                    while frame_deque and (ts_sec - frame_deque[0].timestamp_sec) > DEFAULT_WINDOW_SIZE_SEC:
                        frame_deque.popleft()

                    if calib_done_now:
                        frame_deque = deque(calibrator.calibrate_for_ml(f) for f in frame_deque)
                        history.reset()
                        eng.reset_ema()
                        rule_engine.reset()
                        last_ml_infer_ts = None
                        last_ml_pred = None
                        session_start_ts = ts_sec - (
                            (frame_deque[-1].timestamp_sec - frame_deque[0].timestamp_sec)
                            if len(frame_deque) >= 2
                            else 0.0
                        )

                    rule_status = rule_engine.update_frame(rule_feat, dt_sec=dt_frame)
                    session_elapsed = max(0.0, ts_sec - session_start_ts)
                    win_span = (
                        (frame_deque[-1].timestamp_sec - frame_deque[0].timestamp_sec)
                        if len(frame_deque) >= 2
                        else 0.0
                    )

                    need_ml = (last_ml_infer_ts is None) or ((ts_sec - last_ml_infer_ts) >= 0.5)
                    if need_ml:
                        last_ml_infer_ts = ts_sec
                        win_feat = aggregate_window_features(
                            list(frame_deque),
                            window_size_sec=DEFAULT_WINDOW_SIZE_SEC,
                            ear_base=calibrator.baseline.ear if calibrator.is_calibrated else REF_EAR,
                        )
                        gate_ok = bool(win_span >= 2.0 and win_feat.valid_frame_ratio >= 0.50)
                        last_gatekeeper_passed = gate_ok

                        if gate_ok:
                            x_curr = history.extract_base_vector(win_feat)
                            seq_2d, _, _ = history.step_live(
                                x_curr,
                                now_ts_sec=ts_sec,
                                session_elapsed_sec=session_elapsed,
                                valid_window=True,
                            )
                            last_ml_pred = eng.predict_sequence(
                                seq_2d,
                                update_ema=True,
                                is_warmed_up=bool(history.anchor_count >= 3),
                            )
                        elif last_ml_pred is not None:
                            last_ml_pred = eng.hold_last(
                                history_len=max(1, history.anchor_count),
                                is_warmed_up=bool(history.anchor_count >= 3),
                            )

                    decision: HybridDecision = rule_engine.decide(
                        ml_pred=last_ml_pred,
                        rule_status=rule_status,
                        dt_sec=dt_frame,
                        gatekeeper_passed=last_gatekeeper_passed,
                    )

                    if decision.should_trigger_audio:
                        alerter.trigger()
                    elif decision.rule_level == 1 and (
                        "FACE LOST" in decision.reason or "LOOKING AWAY" in decision.reason
                    ):
                        alerter.trigger_attention()

                    pomodoro.update(now_wall)
                    if need_ml:
                        p_rec = recommend_break(
                            risk_score=decision.risk_score,
                            predicted_class=decision.final_level,
                            elapsed_study_min=pomodoro.elapsed_work_sec(now_wall) / 60.0,
                            planned_work_min=25.0,
                            rule_alert=(decision.rule_level == 2),
                        )
                        last_pomo_action = str(p_rec["action"])

                    pomo_lines = None
                    if pomodoro.started:
                        rem_s = int(round(pomodoro.remaining(now_wall)))
                        pm, ps = divmod(rem_s, 60)
                        ph_lbl = "WORK" if pomodoro.phase == "work" else "BREAK"
                        st_lbl = "" if pomodoro.running else " (PAUSED)"
                        pomo_lines = [
                            f"POMO {ph_lbl} {pm:02d}:{ps:02d}{st_lbl}",
                            f"Done: {pomodoro.completed} | AI: {last_pomo_action}",
                        ]

                    wall_dt = max(now_wall - last_wall_tick, 1e-4)
                    last_wall_tick = now_wall
                    fps_smooth = 0.15 * (1.0 / wall_dt) + 0.85 * fps_smooth

                    face_lms = det_result.face_landmarks[0] if getattr(det_result, "face_landmarks", None) else None
                    calib_status = calibrator.get_status(ts_sec)
                    next_anchor_sec = history.next_anchor_countdown_sec(ts_sec, session_elapsed)
                    hist_len_show = last_ml_pred.history_len if last_ml_pred is not None else history.anchor_count
                    infer_ms_show = last_ml_pred.infer_ms if last_ml_pred is not None else 0.0

                    if show_hud_overlay:
                        hud_frame = hud.render(
                            frame_bgr=proc_bgr,
                            decision=decision,
                            ml_pred=last_ml_pred,
                            calib_status=calib_status,
                            rule_frame=rule_feat,
                            fps=fps_smooth,
                            history_len=hist_len_show,
                            history_maxlen=history.deque_maxlen,
                            next_anchor_sec=next_anchor_sec,
                            model_tag=eng.model_tag,
                            model_infer_ms=infer_ms_show,
                            muted=alerter.muted,
                            frame_count=frame_idx,
                            face_landmarks=face_lms,
                            pomodoro_lines=pomo_lines,
                        )
                    else:
                        hud_frame = hud.render_clean(
                            frame_bgr=proc_bgr,
                            decision=decision,
                            calib_status=calib_status,
                            frame_count=frame_idx,
                            face_landmarks=face_lms,
                        )

                    ok_jpg, buf_jpg = cv2.imencode(".jpg", hud_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok_jpg:
                        probs_arr = (
                            last_ml_pred.probs.tolist()
                            if last_ml_pred is not None
                            else [1.0, 0.0, 0.0]
                        )
                        ths_list = (
                            [float(last_ml_pred.thresholds[0]), float(last_ml_pred.thresholds[1])]
                            if last_ml_pred is not None
                            else [float(eng.thresholds[0]), float(eng.thresholds[1])]
                        )
                        rs = decision.rule_status
                        snap = {
                            "running": True,
                            "source": source,
                            "error": None,
                            "fps": round(float(fps_smooth), 1),
                            "frames_processed": int(frame_idx + 1),
                            "face_detected": bool(raw_feat.valid),
                            "model_version": eng.model_tag,
                            "model_name": eng.model_name,
                            "latency_ms": round(float(infer_ms_show), 2),
                            "calibration_state": calib_status.state,
                            "calibration_progress": round(float(calib_status.progress), 2),
                            "calibration_message": str(calib_status.message),
                            "is_calibrated": bool(calibrator.is_calibrated),
                            "ear_base": round(float(calibrator.baseline.ear), 4),
                            "show_landmarks": bool(hud.show_landmarks),
                            "show_hud_overlay": bool(show_hud_overlay),
                            "muted": bool(alerter.muted),
                            "history_len": int(hist_len_show),
                            "history_maxlen": int(history.deque_maxlen),
                            "next_anchor_sec": round(float(next_anchor_sec), 1),
                            "is_warmed_up": bool(hist_len_show >= 3),
                            "gatekeeper_passed": bool(decision.gatekeeper_passed),
                            "predicted_class": int(decision.final_level),
                            "ml_level": int(decision.ml_level),
                            "rule_level": int(decision.rule_level),
                            "label_name": LABEL_MAP_EN[int(decision.final_level)],
                            "label_vi": LABEL_MAP_VI[int(decision.final_level)],
                            "reason": str(decision.reason),
                            "risk_score": round(float(decision.risk_score), 4),
                            "thresholds": ths_list,
                            "probabilities": {
                                "focused_alert": round(float(probs_arr[0]), 4),
                                "low_vigilant": round(float(probs_arr[1]), 4),
                                "drowsy": round(float(probs_arr[2]), 4),
                            },
                            "ear": round(float(rule_feat.ear), 4),
                            "ear_raw": round(float(rule_feat.ear_raw if rule_feat.ear_raw is not None else rule_feat.ear), 4),
                            "mar": round(float(rule_feat.mar), 4),
                            "pitch": round(float(rule_feat.pitch), 2),
                            "yaw": round(float(rule_feat.yaw), 2),
                            "roll": round(float(rule_feat.roll), 2),
                            "eye_closed_sec": round(float(rs.eye_closed_sec), 1),
                            "nod_sec": round(float(rs.nod_sec), 1),
                            "yawn_sec": round(float(rs.yawn_sec), 1),
                            "away_sec": round(float(rs.away_sec), 1),
                            "face_lost_sec": round(float(rs.face_lost_sec), 1),
                            "rule_alert": bool(decision.rule_level == 2),
                        }
                        with self._lock:
                            self._latest_jpeg = buf_jpg.tobytes()
                            self._frame_seq += 1
                            if drained_cmd_seq > self._cmd_done_seq:
                                self._cmd_done_seq = drained_cmd_seq
                            self._status = snap
                            self._cond.notify_all()

                    frame_idx += 1
                    if not is_webcam:
                        elapsed_iter = time.perf_counter() - t_loop_start
                        sleep_needed = max(0.0, (1.0 / min(video_fps, 25.0)) - elapsed_iter)
                        if sleep_needed > 0.0:
                            time.sleep(sleep_needed)

        except Exception as exc:
            err_msg = str(exc)
            err_jpg = _encode_placeholder_jpeg(
                "Khong mo duoc Camera",
                err_msg,
                accent_bgr=(50, 50, 235),
            )
            with self._lock:
                self._running = False
                self._status["running"] = False
                self._status["error"] = err_msg
                self._status["reason"] = err_msg
                self._latest_jpeg = err_jpg
                self._frame_seq += 1
                self._cond.notify_all()
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            alerter.close()
            with self._lock:
                self._running = False
                self._status["running"] = False
                self._cond.notify_all()
