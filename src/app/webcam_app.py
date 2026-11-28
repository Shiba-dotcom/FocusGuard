"""
Ung dung Desktop Webcam Thoi gian thuc FocusGuard V2 (Phase 5).

Ho tro ca Webcam truc tiep (--source 0) lan file video (--source path/to/video.mp4)
cung che do --headless de kiem thu tu dong khong can man hinh hay webcam vat ly.
"""

from __future__ import annotations

import os

# Khoa don luong OpenMP/BLAS truoc khi import thu vien tinh toan.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
from typing import Any, Deque, Dict, Optional, Tuple
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

from src.app.audio_alert import AsyncAudioAlerter
from src.app.calibrator import SessionCalibrator
from src.app.hud_renderer import HUDRenderer
from src.app.model_loader import CausalHistoryManager, CausalTemporalModelEngine, ModelPrediction
from src.app.pomodoro import PomodoroTimer, recommend_break
from src.app.rule_engine import GeometricRuleEngine, HybridDecision, RuleConfig
from src.core.feature_extractor import (
    DEFAULT_WINDOW_SIZE_SEC,
    REF_EAR,
    FrameFeatures,
    aggregate_window_features,
    extract_frame_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_FACE_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
DEFAULT_V2B_DIR = PROJECT_ROOT / "models" / "models_v2b"
DEFAULT_V2C_DIR = PROJECT_ROOT / "models" / "models_v2c"
WINDOW_NAME = "FocusGuard V2 - Real-Time Study Attention Monitor"


def _configure_utf8_stdio() -> None:
    """Ep stdout/stderr dung UTF-8 de tranh loi cp1252 tren terminal Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def is_webcam_source(source: str) -> bool:
    """Kiem tra --source co phai chi so webcam nguyen (0, 1, ...) hay duong dan file video."""
    token = str(source).strip()
    if token.startswith("-"):
        return False
    return token.isdigit()


def resolve_mirror_flag(mirror_arg: Optional[bool], is_webcam: bool) -> bool:
    """Neu nguoi dung khong chi dinh --mirror/--no-mirror, bat mac dinh cho webcam va tat cho video."""
    if mirror_arg is not None:
        return bool(mirror_arg)
    return bool(is_webcam)


def resize_max_side(frame_bgr: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Thu nho giu nguyen ty le sao cho canh dai nhat <= max_side (khop 100% Step 02)."""
    if max_side <= 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return frame_bgr
    scale = max_side / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def ensure_face_landmarker_model(model_path: Path) -> Path:
    """Kiem tra models/face_landmarker.task; neu thieu thi tai tu Google Storage."""
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Dang tai MediaPipe face_landmarker.task ve {model_path} ...")
    urllib.request.urlretrieve(DEFAULT_FACE_MODEL_URL, model_path)
    print(f"[PASS] Da tai xong {model_path} ({model_path.stat().st_size:,} bytes)")
    return model_path


def open_video_capture(source: str) -> Tuple[cv2.VideoCapture, bool]:
    """
    Mo nguon hinh anh: uu tien cv2.CAP_DSHOW cho webcam tren Windows de mo/dong tuc thoi
    (tu dong fallback sang backend mac dinh neu CAP_DSHOW that bai).
    """
    webcam = is_webcam_source(source)
    if webcam:
        cam_idx = int(str(source).strip())
        dshow_backend = getattr(cv2, "CAP_DSHOW", None)
        cap = cv2.VideoCapture(cam_idx, dshow_backend) if (os.name == "nt" and dshow_backend is not None) else cv2.VideoCapture(cam_idx)
        if not cap.isOpened() and os.name == "nt" and dshow_backend is not None:
            cap.release()
            cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            raise RuntimeError(f"Khong the mo webcam chi so {cam_idx}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap, True

    video_path = Path(source)
    if not video_path.exists():
        raise FileNotFoundError(f"Khong tim thay file video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Khong the mo file video: {video_path}")
    return cap, False


class WebcamAppSession:
    """Bo dieu phoi tron ven phien giam sat thoi gian thuc (Webcam hoac Video)."""

    def __init__(
        self,
        model_dir: Path,
        face_model_path: Path,
        ema_alpha_override: Optional[float] = None,
        ml_interval_sec: float = 0.5,
        max_side: int = 640,
        rule_config: Optional[RuleConfig] = None,
        cooldown_sec: float = 5.0,
        muted: bool = False,
        show_landmarks: bool = False,
        dry_run_audio: bool = False,
        api_url: Optional[str] = None,
        pomodoro_work_min: float = 25.0,
        pomodoro_break_min: float = 5.0,
        pomodoro_autostart: bool = False,
    ) -> None:
        self.engine = CausalTemporalModelEngine(model_dir=model_dir, ema_alpha_override=ema_alpha_override)
        self.history = CausalHistoryManager(self.engine.temporal_config, window_size_sec=DEFAULT_WINDOW_SIZE_SEC)
        self.calibrator = SessionCalibrator()
        self.rule_engine = GeometricRuleEngine(config=rule_config)
        self.alerter = AsyncAudioAlerter(cooldown_sec=cooldown_sec, muted=muted, dry_run=dry_run_audio)
        self.hud = HUDRenderer(show_landmarks=show_landmarks)

        self.face_model_path = ensure_face_landmarker_model(face_model_path)
        self.ema_alpha_override = ema_alpha_override
        self.ml_interval_sec = float(max(0.2, ml_interval_sec))
        self.max_side = int(max_side)

        self.api_url: Optional[str] = api_url.strip().rstrip("/") if api_url and api_url.strip() else None
        self._http_session: Any = None
        self._api_warned: bool = False
        self.api_calls: int = 0
        self.api_failures: int = 0

        self.pomodoro_work_min: float = float(max(0.5, pomodoro_work_min))
        self.pomodoro_break_min: float = float(max(0.25, pomodoro_break_min))
        self.pomodoro = PomodoroTimer(
            work_sec=self.pomodoro_work_min * 60.0,
            break_sec=self.pomodoro_break_min * 60.0,
        )
        self.pomodoro_autostart: bool = bool(pomodoro_autostart)
        self._last_pomo_action: str = "CONTINUE"

        self.v2b_dir = DEFAULT_V2B_DIR
        self.v2c_dir = DEFAULT_V2C_DIR

        self.frame_deque: Deque[FrameFeatures] = deque()
        self.session_start_ts: Optional[float] = None
        self.prev_frame_ts: Optional[float] = None
        self.last_ml_infer_ts: Optional[float] = None
        self.last_ml_pred: Optional[ModelPrediction] = None
        self.last_gatekeeper_passed: bool = False
        self.last_decision: Optional[HybridDecision] = None

    def reset_session(self, now_ts_sec: float) -> None:
        """Reset cua so 10s, lich su deque(maxlen=12), EMA va cac bo dem Rule."""
        self.frame_deque.clear()
        self.history.reset()
        self.engine.reset_ema()
        self.rule_engine.reset()
        self.alerter.reset_cooldown()
        self.session_start_ts = float(now_ts_sec)
        self.last_ml_infer_ts = None
        self.last_ml_pred = None
        self.last_gatekeeper_passed = False

    def recalibrate_existing_buffer(self) -> None:
        """Hieu chuan lai toan bo frame dang giu trong frame_deque sau khi xong phim 'C'."""
        recal: Deque[FrameFeatures] = deque(
            self.calibrator.calibrate_for_ml(f) for f in self.frame_deque
        )
        self.frame_deque = recal
        self.history.reset()
        self.engine.reset_ema()
        self.rule_engine.reset()
        self.last_ml_infer_ts = None
        self.last_ml_pred = None

    def swap_model_live(self) -> str:
        """Chuyen nong giua models_v2b <-> models_v2c ma van giu nguyen lich su deque."""
        target = self.v2c_dir if self.engine.model_tag == "v2b" else self.v2b_dir
        if target.exists():
            self.engine.hot_swap_model(target, ema_alpha_override=self.ema_alpha_override)
            self.last_ml_pred = None
            self.last_ml_infer_ts = None
        return self.engine.model_tag

    def _predict_via_api(self, seq_2d: np.ndarray, is_warm: bool) -> ModelPrediction:
        """Goi POST /predict/sample toi FastAPI; tu dong fallback sang model local neu API loi/timeout."""
        assert self.api_url is not None
        try:
            if self._http_session is None:
                import requests

                self._http_session = requests.Session()

            base_cols = self.history.base_features
            rows = [
                {col: float(row[idx]) for idx, col in enumerate(base_cols)}
                for row in seq_2d
            ]
            payload = {
                "sample": rows[-1],
                "history": rows[:-1],
                "model_version": self.engine.model_tag,
            }
            t0 = time.perf_counter()
            resp = self._http_session.post(
                f"{self.api_url}/predict/sample",
                json=payload,
                timeout=(0.5, 1.5),
            )
            resp.raise_for_status()
            data = resp.json()
            roundtrip_ms = (time.perf_counter() - t0) * 1000.0
            self.api_calls += 1
            return self.engine.finalize_prediction(
                raw_probs=np.asarray(data["raw_probabilities"], dtype=np.float64),
                raw_risk=float(data["raw_risk_score"]),
                history_len=int(seq_2d.shape[0]),
                update_ema=True,
                is_warmed_up=is_warm,
                infer_ms=roundtrip_ms,
            )
        except Exception as exc:
            self.api_failures += 1
            if not self._api_warned:
                print(f"[WARN] Khong goi duoc API {self.api_url} ({exc}); tu dong fallback sang model local.")
                self._api_warned = True
            return self.engine.predict_sequence(
                seq_2d,
                update_ema=True,
                is_warmed_up=is_warm,
            )

    def _create_landmarker(self) -> Any:
        base_options = mp_python.BaseOptions(
            model_asset_path=str(self.face_model_path),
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

    def run(
        self,
        source: str,
        mirror: Optional[bool] = None,
        headless: bool = False,
        max_seconds: Optional[float] = None,
        auto_calibrate: bool = False,
        save_video: Optional[Path] = None,
        export_json: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Chay vong lap xu ly chinh va tra ve tu dien thong ke phien."""
        cv2.setNumThreads(1)
        cap, is_webcam = open_video_capture(source)
        use_mirror = resolve_mirror_flag(mirror, is_webcam)

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if not video_fps or video_fps <= 1.0 or video_fps > 120.0 or np.isnan(video_fps):
            video_fps = 30.0

        writer: Optional[cv2.VideoWriter] = None
        wall_start = time.perf_counter()
        if self.pomodoro_autostart and not self.pomodoro.started:
            self.pomodoro.toggle(wall_start)
        last_ts_ms = -1
        frame_idx = 0
        valid_face_frames = 0
        ml_infer_count = 0
        fps_smooth = float(video_fps)
        last_wall_tick = wall_start
        level_counts = {0: 0, 1: 0, 2: 0}
        max_risk_seen = 0.0
        auto_calib_triggered = False

        tp_ctx = threadpool_limits(limits=1, user_api="openmp") if threadpool_limits is not None else nullcontext()
        try:
            with tp_ctx, self._create_landmarker() as landmarker:
                while cap.isOpened():
                    ret, raw_bgr = cap.read()
                    if not ret or raw_bgr is None:
                        break

                    if use_mirror:
                        raw_bgr = cv2.flip(raw_bgr, 1)

                    proc_bgr = resize_max_side(raw_bgr, max_side=self.max_side)
                    h, w = proc_bgr.shape[:2]

                    now_wall = time.perf_counter()
                    if is_webcam:
                        ts_sec = now_wall - wall_start
                        ts_ms = int(round(ts_sec * 1000.0))
                    else:
                        pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                        if pos_msec and pos_msec > 0.0:
                            ts_ms = int(round(pos_msec))
                        else:
                            ts_ms = int(round((frame_idx / video_fps) * 1000.0))
                        ts_sec = ts_ms / 1000.0

                    if ts_ms <= last_ts_ms:
                        ts_ms = last_ts_ms + 1
                        ts_sec = ts_ms / 1000.0
                    last_ts_ms = ts_ms

                    if max_seconds is not None and ts_sec > float(max_seconds):
                        break

                    if self.session_start_ts is None:
                        self.session_start_ts = ts_sec
                    if auto_calibrate and not auto_calib_triggered:
                        self.calibrator.start(ts_sec)
                        auto_calib_triggered = True

                    dt_frame = (ts_sec - self.prev_frame_ts) if self.prev_frame_ts is not None else (1.0 / video_fps)
                    self.prev_frame_ts = ts_sec

                    frame_rgb = np.ascontiguousarray(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    det_result = landmarker.detect_for_video(mp_img, ts_ms)

                    raw_feat = extract_frame_features(det_result, w, h, timestamp_sec=ts_sec)
                    if raw_feat.valid:
                        valid_face_frames += 1

                    calib_done_now = self.calibrator.update(raw_feat, ts_sec)
                    ml_feat = self.calibrator.calibrate_for_ml(raw_feat)
                    rule_feat = self.calibrator.calibrate_for_rule(ml_feat)

                    self.frame_deque.append(ml_feat)
                    while self.frame_deque and (ts_sec - self.frame_deque[0].timestamp_sec) > DEFAULT_WINDOW_SIZE_SEC:
                        self.frame_deque.popleft()

                    if calib_done_now:
                        self.recalibrate_existing_buffer()
                        self.session_start_ts = ts_sec - (
                            (self.frame_deque[-1].timestamp_sec - self.frame_deque[0].timestamp_sec)
                            if len(self.frame_deque) >= 2
                            else 0.0
                        )

                    rule_status = self.rule_engine.update_frame(rule_feat, dt_sec=dt_frame)
                    session_elapsed = max(0.0, ts_sec - self.session_start_ts)
                    win_span = (
                        (self.frame_deque[-1].timestamp_sec - self.frame_deque[0].timestamp_sec)
                        if len(self.frame_deque) >= 2
                        else 0.0
                    )

                    need_ml = (self.last_ml_infer_ts is None) or ((ts_sec - self.last_ml_infer_ts) >= self.ml_interval_sec)
                    if need_ml:
                        self.last_ml_infer_ts = ts_sec
                        win_feat = aggregate_window_features(
                            list(self.frame_deque),
                            window_size_sec=DEFAULT_WINDOW_SIZE_SEC,
                            ear_base=self.calibrator.baseline.ear if self.calibrator.is_calibrated else REF_EAR,
                        )
                        gate_ok = bool(win_span >= 2.0 and win_feat.valid_frame_ratio >= 0.50)
                        self.last_gatekeeper_passed = gate_ok

                        if gate_ok:
                            x_curr = self.history.extract_base_vector(win_feat)
                            seq_2d, _, _ = self.history.step_live(
                                x_curr,
                                now_ts_sec=ts_sec,
                                session_elapsed_sec=session_elapsed,
                                valid_window=True,
                            )
                            warm_now = bool(self.history.anchor_count >= 3)
                            if self.api_url:
                                self.last_ml_pred = self._predict_via_api(seq_2d, is_warm=warm_now)
                            else:
                                self.last_ml_pred = self.engine.predict_sequence(
                                    seq_2d,
                                    update_ema=True,
                                    is_warmed_up=warm_now,
                                )
                            ml_infer_count += 1
                        elif self.last_ml_pred is not None:
                            self.last_ml_pred = self.engine.hold_last(
                                history_len=max(1, self.history.anchor_count),
                                is_warmed_up=bool(self.history.anchor_count >= 3),
                            )

                    decision = self.rule_engine.decide(
                        ml_pred=self.last_ml_pred,
                        rule_status=rule_status,
                        dt_sec=dt_frame,
                        gatekeeper_passed=self.last_gatekeeper_passed,
                    )
                    self.last_decision = decision
                    level_counts[decision.final_level] += 1
                    max_risk_seen = max(max_risk_seen, decision.risk_score)

                    self.pomodoro.update(now_wall)
                    if need_ml:
                        el_work_min = self.pomodoro.elapsed_work_sec(now_wall) / 60.0
                        pomo_rec = recommend_break(
                            risk_score=decision.risk_score,
                            predicted_class=decision.final_level,
                            elapsed_study_min=el_work_min,
                            planned_work_min=self.pomodoro_work_min,
                            rule_alert=(decision.rule_level == 2),
                        )
                        self._last_pomo_action = str(pomo_rec["action"])

                    pomo_lines = None
                    if self.pomodoro.started:
                        rem_s = int(round(self.pomodoro.remaining(now_wall)))
                        pm, ps = divmod(rem_s, 60)
                        ph_name = "WORK" if self.pomodoro.phase == "work" else "BREAK"
                        p_state = "" if self.pomodoro.running else " (PAUSED)"
                        pomo_lines = [
                            f"POMO {ph_name} {pm:02d}:{ps:02d}{p_state}",
                            f"Done: {self.pomodoro.completed} | AI: {self._last_pomo_action}",
                        ]

                    if decision.should_trigger_audio:
                        self.alerter.trigger(now_ts=ts_sec if not is_webcam else None)
                    elif decision.rule_level == 1 and (
                        "FACE LOST" in decision.reason or "LOOKING AWAY" in decision.reason
                    ):
                        self.alerter.trigger_attention(now_ts=ts_sec if not is_webcam else None)

                    wall_dt = max(now_wall - last_wall_tick, 1e-4)
                    last_wall_tick = now_wall
                    inst_fps = 1.0 / wall_dt
                    fps_smooth = 0.15 * inst_fps + 0.85 * fps_smooth

                    face_lms = det_result.face_landmarks[0] if getattr(det_result, "face_landmarks", None) else None
                    calib_status = self.calibrator.get_status(ts_sec)
                    next_anchor_sec = self.history.next_anchor_countdown_sec(ts_sec, session_elapsed)
                    hist_len_show = self.last_ml_pred.history_len if self.last_ml_pred is not None else self.history.anchor_count
                    infer_ms_show = self.last_ml_pred.infer_ms if self.last_ml_pred is not None else 0.0

                    hud_frame = self.hud.render(
                        frame_bgr=proc_bgr,
                        decision=decision,
                        ml_pred=self.last_ml_pred,
                        calib_status=calib_status,
                        rule_frame=rule_feat,
                        fps=fps_smooth,
                        history_len=hist_len_show,
                        history_maxlen=self.history.deque_maxlen,
                        next_anchor_sec=next_anchor_sec,
                        model_tag=self.engine.model_tag,
                        model_infer_ms=infer_ms_show,
                        muted=self.alerter.muted,
                        frame_count=frame_idx,
                        face_landmarks=face_lms,
                        pomodoro_lines=pomo_lines,
                    )

                    if save_video is not None:
                        if writer is None:
                            save_video.parent.mkdir(parents=True, exist_ok=True)
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(save_video), fourcc, float(video_fps), (w, h))
                        writer.write(hud_frame)

                    if not headless:
                        cv2.imshow(WINDOW_NAME, hud_frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), ord("Q"), 27):
                            break
                        elif key in (ord("c"), ord("C")):
                            self.calibrator.start(ts_sec)
                        elif key in (ord("p"), ord("P")):
                            self.pomodoro.toggle(now_wall)
                        elif key in (ord("m"), ord("M")):
                            self.alerter.toggle_mute()
                        elif key in (ord("v"), ord("V")):
                            self.swap_model_live()
                        elif key in (ord("l"), ord("L")):
                            self.hud.toggle_landmarks()
                        elif key in (ord("r"), ord("R")):
                            self.reset_session(ts_sec)

                    frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if not headless:
                cv2.destroyAllWindows()
            if self._http_session is not None:
                try:
                    self._http_session.close()
                except Exception:
                    pass
                self._http_session = None
            self.alerter.close()

        total_wall = max(time.perf_counter() - wall_start, 1e-4)
        summary: Dict[str, Any] = {
            "source": str(source),
            "is_webcam": bool(is_webcam),
            "mirror": bool(use_mirror),
            "model_dir": str(self.engine.model_dir),
            "model_tag": self.engine.model_tag,
            "model_name": self.engine.model_name,
            "ema_alpha": float(self.engine.ema_alpha),
            "frames_processed": int(frame_idx),
            "valid_face_frames": int(valid_face_frames),
            "valid_face_ratio": float(valid_face_frames / max(frame_idx, 1)),
            "ml_infer_count": int(ml_infer_count),
            "history_anchors": int(self.history.anchor_count),
            "is_calibrated": bool(self.calibrator.is_calibrated),
            "calibrated_ear_base": float(self.calibrator.baseline.ear),
            "audio_triggers": int(self.alerter.trigger_count),
            "max_risk_score": float(max_risk_seen),
            "final_level": int(self.last_decision.final_level) if self.last_decision else 0,
            "level_counts": level_counts,
            "api_url": self.api_url,
            "api_calls": int(self.api_calls),
            "api_failures": int(self.api_failures),
            "pomodoro_completed": int(self.pomodoro.completed),
            "wall_elapsed_sec": float(total_wall),
            "throughput_fps": float(frame_idx / total_wall),
        }

        if export_json is not None:
            export_json.parent.mkdir(parents=True, exist_ok=True)
            export_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FocusGuard V2 - Phase 5 Real-Time Attention Monitor")
    parser.add_argument("--source", type=str, default="0", help="Chi so webcam (0, 1) hoac duong dan video (.mp4/.avi)")
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_V2B_DIR), help="Thu muc model (mac dinh: models/models_v2b)")
    parser.add_argument("--face-model", type=str, default=str(DEFAULT_FACE_MODEL_PATH), help="Duong dan face_landmarker.task")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=None, help="Lat guong khung hinh (mac dinh bat cho webcam, tat cho video)")
    parser.add_argument("--ema-alpha", type=float, default=None, help="Ghi de he so EMA alpha (mac dinh theo metadata: 0.55 v2b / 0.45 v2c)")
    parser.add_argument("--ml-interval", type=float, default=0.5, help="Chu ky suy luan ML tinh bang giay (0.5 - 1.0s)")
    parser.add_argument("--max-side", type=int, default=640, help="Canh dai toi da khi resize (khop Phase 2 = 640px)")

    # Tham so tinh chinh nhanh Rule & Audio trong buoi demo
    parser.add_argument("--eye-sec", type=float, default=1.5, help="Nguong thoi gian nham mat kich hoat RED (giay)")
    parser.add_argument("--nod-deg", type=float, default=-20.0, help="Nguong goc pitch_cal kich hoat guc dau RED (do, am = cui)")
    parser.add_argument("--nod-sec", type=float, default=1.5, help="Thoi gian duy tri guc dau RED (giay)")
    parser.add_argument("--yawn-mar", type=float, default=0.25, help="Nguong MAR phat hien ngap (mac dinh 0.25)")
    parser.add_argument("--yawn-sec", type=float, default=1.0, help="Thoi gian duy tri ngap kich hoat YELLOW (giay)")
    parser.add_argument("--cooldown-sec", type=float, default=5.0, help="Thoi gian nghi giua 2 lan keu am thanh (giay)")

    parser.add_argument("--mute", action="store_true", help="Tat am thanh luc khoi dong")
    parser.add_argument("--landmarks", action="store_true", help="Bat ve diem moc mat/moi luc khoi dong")
    parser.add_argument("--auto-calibrate", action="store_true", help="Tu dong bat hieu chuan 3s ngay khi mo phien")
    parser.add_argument("--headless", action="store_true", help="Khong mo cua so GUI (phuc vu test tu dong)")
    parser.add_argument("--max-seconds", type=float, default=None, help="Dung sau N giay (tuy chon cho test)")
    parser.add_argument("--save-video", type=str, default=None, help="Luu video HUD dau ra (.mp4)")
    parser.add_argument("--export-json", type=str, default=None, help="Xuat bao cao tong ket phien ra JSON")
    parser.add_argument("--api-url", type=str, default=None, help="URL FastAPI Backend (vd: http://127.0.0.1:8000); mac dinh None chay offline local")
    parser.add_argument("--pomodoro-work", type=float, default=25.0, help="Thoi luong phien hoc Pomodoro (phut, mac dinh 25)")
    parser.add_argument("--pomodoro-break", type=float, default=5.0, help="Thoi luong phien nghi Pomodoro (phut, mac dinh 5)")
    parser.add_argument("--pomodoro", action="store_true", help="Tu dong bat dong ho Pomodoro ngay khi mo phien")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    _configure_utf8_stdio()
    args = build_arg_parser().parse_args(argv)

    rule_cfg = RuleConfig(
        eye_closed_sec=args.eye_sec,
        nod_pitch_deg=args.nod_deg,
        nod_sec=args.nod_sec,
        yawn_mar=args.yawn_mar,
        yawn_sec=args.yawn_sec,
    )

    session = WebcamAppSession(
        model_dir=Path(args.model_dir),
        face_model_path=Path(args.face_model),
        ema_alpha_override=args.ema_alpha,
        ml_interval_sec=args.ml_interval,
        max_side=args.max_side,
        rule_config=rule_cfg,
        cooldown_sec=args.cooldown_sec,
        muted=args.mute,
        show_landmarks=args.landmarks,
        dry_run_audio=args.headless,
        api_url=args.api_url,
        pomodoro_work_min=args.pomodoro_work,
        pomodoro_break_min=args.pomodoro_break,
        pomodoro_autostart=args.pomodoro,
    )
    summary = session.run(
        source=args.source,
        mirror=args.mirror,
        headless=args.headless,
        max_seconds=args.max_seconds,
        auto_calibrate=args.auto_calibrate,
        save_video=Path(args.save_video) if args.save_video else None,
        export_json=Path(args.export_json) if args.export_json else None,
    )
    print(
        f"[DONE] model={summary['model_tag']} ({summary['model_name']}) | "
        f"frames={summary['frames_processed']} (face={summary['valid_face_ratio']:.1%}) | "
        f"FPS={summary['throughput_fps']:.1f} | anchors={summary['history_anchors']} | "
        f"max_risk={summary['max_risk_score']:.3f}"
    )


if __name__ == "__main__":
    main()
