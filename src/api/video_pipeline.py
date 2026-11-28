"""
Pipeline phan tich file video buoi hoc (stateless per-request) cho POST /predict/video.

Moi request tao rieng 1 doi tuong MediaPipe FaceLandmarker (VIDEO mode) trong khoi `with`
va dong sach ngay khi ket thuc de khong bao gio xung dot monotonic timestamp giua cac lan upload.
"""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
import copy
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

from src.api.schemas import LABEL_MAP_EN
from src.app.calibrator import SessionCalibrator
from src.app.hud_renderer import HUDRenderer
from src.app.model_loader import CausalHistoryManager, CausalTemporalModelEngine, ModelPrediction
from src.app.pomodoro import recommend_break
from src.app.rule_engine import GeometricRuleEngine, HybridDecision
from src.app.webcam_app import resize_max_side
from src.core.feature_extractor import (
    DEFAULT_WINDOW_SIZE_SEC,
    REF_EAR,
    FrameFeatures,
    aggregate_window_features,
    extract_frame_features,
)

ALERT_TAGS: Tuple[str, ...] = (
    "MICROSLEEP",
    "HEAD NOD",
    "YAWNING",
    "LOOKING AWAY",
    "FACE LOST",
)


def _create_video_landmarker(face_model_path: Path) -> Any:
    base_options = mp_python.BaseOptions(
        model_asset_path=str(face_model_path),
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


def analyze_video(
    video_path: Path,
    filename: str,
    engine: CausalTemporalModelEngine,
    face_model_path: Path,
    max_seconds: float = 120.0,
    target_fps: float = 15.0,
    auto_calibrate: bool = True,
    planned_work_min: float = 25.0,
    ml_interval_sec: float = 0.5,
    max_side: int = 640,
    hud_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Phan tich video hoc tap va tra ve timeline Risk Score, % trang thai, canh bao Rule & Pomodoro.
    """
    t_wall_start = time.perf_counter()
    cv2.setNumThreads(1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Không thể mở file video: {filename}")

    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    if not raw_fps or raw_fps <= 1.0 or raw_fps > 120.0 or np.isnan(raw_fps):
        video_fps = 30.0
    else:
        video_fps = float(raw_fps)

    total_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    est_duration_sec = (total_frames_meta / video_fps) if total_frames_meta > 0 else 0.0

    stride = max(1, int(round(video_fps / max(1.0, float(target_fps)))))
    analysis_fps = float(video_fps / stride)

    eng = copy.copy(engine)
    eng.reset_ema()
    history = CausalHistoryManager(eng.temporal_config, window_size_sec=DEFAULT_WINDOW_SIZE_SEC)
    calibrator = SessionCalibrator()
    rule_engine = GeometricRuleEngine()

    frame_deque: Deque[FrameFeatures] = deque()
    session_start_ts: Optional[float] = None
    prev_frame_ts: Optional[float] = None
    last_ml_infer_ts: Optional[float] = None
    last_ml_pred: Optional[ModelPrediction] = None
    last_gatekeeper_passed: bool = False
    last_decision: Optional[HybridDecision] = None

    last_ts_ms = -1
    raw_idx = 0
    frames_analyzed = 0
    valid_face_frames = 0
    ml_infer_count = 0
    truncated = False
    auto_calib_triggered = False
    last_analyzed_ts = 0.0

    level_time: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    frame_level_trace: List[Tuple[float, float, int]] = []
    timeline: List[Dict[str, Any]] = []
    rule_alerts: List[Dict[str, Any]] = []
    active_alerts: Dict[str, Dict[str, Any]] = {}

    hud = HUDRenderer(show_landmarks=True) if hud_output_path is not None else None
    hud_writer: Optional[cv2.VideoWriter] = None

    tp_ctx = threadpool_limits(limits=1, user_api="openmp") if threadpool_limits is not None else nullcontext()
    try:
        with tp_ctx, _create_video_landmarker(face_model_path) as landmarker:
            while cap.isOpened():
                ret, raw_bgr = cap.read()
                if not ret or raw_bgr is None:
                    break

                ts_sec = raw_idx / video_fps
                if ts_sec > float(max_seconds):
                    truncated = True
                    break

                if raw_idx % stride != 0:
                    raw_idx += 1
                    continue

                ts_ms = int(round(ts_sec * 1000.0))
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                    ts_sec = ts_ms / 1000.0
                last_ts_ms = ts_ms
                last_analyzed_ts = ts_sec

                if session_start_ts is None:
                    session_start_ts = ts_sec
                if auto_calibrate and not auto_calib_triggered:
                    calibrator.start(ts_sec)
                    auto_calib_triggered = True

                dt_frame = (ts_sec - prev_frame_ts) if prev_frame_ts is not None else (1.0 / analysis_fps)
                prev_frame_ts = ts_sec

                proc_bgr = resize_max_side(raw_bgr, max_side=max_side)
                h, w = proc_bgr.shape[:2]
                frame_rgb = np.ascontiguousarray(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                det_result = landmarker.detect_for_video(mp_img, ts_ms)

                raw_feat = extract_frame_features(det_result, w, h, timestamp_sec=ts_sec)
                if raw_feat.valid:
                    valid_face_frames += 1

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

                need_ml = (last_ml_infer_ts is None) or ((ts_sec - last_ml_infer_ts) >= ml_interval_sec)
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
                        ml_infer_count += 1
                    elif last_ml_pred is not None:
                        last_ml_pred = eng.hold_last(
                            history_len=max(1, history.anchor_count),
                            is_warmed_up=bool(history.anchor_count >= 3),
                        )

                decision = rule_engine.decide(
                    ml_pred=last_ml_pred,
                    rule_status=rule_status,
                    dt_sec=dt_frame,
                    gatekeeper_passed=last_gatekeeper_passed,
                )
                last_decision = decision
                level_time[decision.final_level] += dt_frame
                frame_level_trace.append((ts_sec, dt_frame, decision.final_level))

                if need_ml:
                    timeline.append(
                        {
                            "t_sec": round(float(ts_sec), 2),
                            "risk_score": round(float(decision.risk_score), 4),
                            "ml_class": int(decision.ml_level),
                            "final_level": int(decision.final_level),
                            "gatekeeper_passed": bool(last_gatekeeper_passed),
                        }
                    )

                current_tags = set()
                if rule_status.rule_level > 0:
                    for tag in ALERT_TAGS:
                        if tag in rule_status.reason:
                            current_tags.add(tag)

                for tag in list(active_alerts.keys()):
                    if tag not in current_tags:
                        ev = active_alerts.pop(tag)
                        if len(rule_alerts) < 100:
                            rule_alerts.append(ev)

                for tag in current_tags:
                    if tag not in active_alerts:
                        active_alerts[tag] = {
                            "t_start_sec": round(float(ts_sec), 2),
                            "t_end_sec": round(float(ts_sec), 2),
                            "level": int(rule_status.rule_level),
                            "reason": str(rule_status.reason),
                        }
                    else:
                        active_alerts[tag]["t_end_sec"] = round(float(ts_sec), 2)
                        active_alerts[tag]["level"] = max(
                            int(active_alerts[tag]["level"]), int(rule_status.rule_level)
                        )
                        active_alerts[tag]["reason"] = str(rule_status.reason)

                if hud is not None and hud_output_path is not None:
                    if hud_writer is None:
                        hud_output_path.parent.mkdir(parents=True, exist_ok=True)
                        hud_writer = cv2.VideoWriter(
                            str(hud_output_path),
                            cv2.VideoWriter_fourcc(*"VP80"),
                            float(analysis_fps),
                            (w, h),
                        )
                    if hud_writer is not None and hud_writer.isOpened():
                        face_lms = det_result.face_landmarks[0] if getattr(det_result, "face_landmarks", None) else None
                        calib_status = calibrator.get_status(ts_sec)
                        next_anchor = history.next_anchor_countdown_sec(ts_sec, session_elapsed)
                        hist_len_s = last_ml_pred.history_len if last_ml_pred is not None else history.anchor_count
                        inf_ms_s = last_ml_pred.infer_ms if last_ml_pred is not None else 0.0
                        hud_frame = hud.render(
                            frame_bgr=proc_bgr,
                            decision=decision,
                            ml_pred=last_ml_pred,
                            calib_status=calib_status,
                            rule_frame=rule_feat,
                            fps=analysis_fps,
                            history_len=hist_len_s,
                            history_maxlen=history.deque_maxlen,
                            next_anchor_sec=next_anchor,
                            model_tag=eng.model_tag,
                            model_infer_ms=inf_ms_s,
                            muted=True,
                            frame_count=frames_analyzed,
                            face_landmarks=face_lms,
                        )
                        hud_writer.write(hud_frame)

                frames_analyzed += 1
                raw_idx += 1
    finally:
        if hud_writer is not None:
            hud_writer.release()
        cap.release()

    for ev in active_alerts.values():
        if len(rule_alerts) < 100:
            rule_alerts.append(ev)
    rule_alerts.sort(key=lambda item: item["t_start_sec"])

    if frames_analyzed == 0:
        raise ValueError("Video rỗng hoặc không đọc được khung hình hợp lệ nào.")

    analyzed_sec = round(float(last_analyzed_ts + (1.0 / analysis_fps)), 2)
    duration_sec = round(float(max(est_duration_sec, analyzed_sec)), 2)

    tot_time = sum(level_time.values())
    if tot_time > 0.0:
        focused_pct = round(100.0 * level_time[0] / tot_time, 2)
        low_vigilant_pct = round(100.0 * level_time[1] / tot_time, 2)
        drowsy_pct = round(max(0.0, 100.0 - focused_pct - low_vigilant_pct), 2)
    else:
        focused_pct, low_vigilant_pct, drowsy_pct = 100.0, 0.0, 0.0

    dom_level = max((0, 1, 2), key=lambda k: level_time[k])
    risk_vals = [float(pt["risk_score"]) for pt in timeline]
    mean_risk = round(float(np.mean(risk_vals)), 4) if risk_vals else 0.0
    max_risk = round(float(np.max(risk_vals)), 4) if risk_vals else 0.0

    cutoff_30s = max(0.0, last_analyzed_ts - 30.0)
    recent_time_by_lvl: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    for t_s, dt_s, lvl_s in frame_level_trace:
        if t_s >= cutoff_30s:
            recent_time_by_lvl[lvl_s] += dt_s
    recent_dom_level = max((0, 1, 2), key=lambda k: recent_time_by_lvl[k])

    recent_risks = [float(pt["risk_score"]) for pt in timeline if float(pt["t_sec"]) >= cutoff_30s]
    recent_mean_risk = float(np.mean(recent_risks)) if recent_risks else mean_risk
    has_red_alert = any(int(a["level"]) >= 2 for a in rule_alerts)

    recommendation = recommend_break(
        risk_score=recent_mean_risk,
        predicted_class=recent_dom_level,
        elapsed_study_min=analyzed_sec / 60.0,
        planned_work_min=planned_work_min,
        rule_alert=has_red_alert,
    )

    latency_ms = round((time.perf_counter() - t_wall_start) * 1000.0, 2)
    return {
        "model_version": eng.model_tag,
        "model_name": eng.model_name,
        "thresholds": [float(eng.thresholds[0]), float(eng.thresholds[1])],
        "video": {
            "filename": filename,
            "duration_sec": duration_sec,
            "analyzed_sec": analyzed_sec,
            "fps": round(video_fps, 2),
            "analysis_fps": round(analysis_fps, 2),
            "frames_analyzed": int(frames_analyzed),
            "truncated": bool(truncated),
        },
        "face_detected_ratio": round(float(valid_face_frames / max(frames_analyzed, 1)), 4),
        "calibration": {
            "auto_calibrated": bool(calibrator.is_calibrated),
            "ear_base": round(float(calibrator.baseline.ear), 4),
        },
        "summary": {
            "focused_pct": focused_pct,
            "low_vigilant_pct": low_vigilant_pct,
            "drowsy_pct": drowsy_pct,
            "dominant_level": int(dom_level),
            "dominant_label": LABEL_MAP_EN[int(dom_level)],
            "mean_risk": mean_risk,
            "max_risk": max_risk,
            "final_level": int(last_decision.final_level) if last_decision is not None else 0,
            "ml_inferences": int(ml_infer_count),
            "history_anchors": int(history.anchor_count),
        },
        "timeline": timeline,
        "rule_alerts": rule_alerts,
        "recommendation": recommendation,
        "latency_ms": latency_ms,
    }
