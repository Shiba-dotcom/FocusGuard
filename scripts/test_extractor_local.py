"""
Script kiểm thử Phase 1 (Schema v2) cho module lõi src/core/feature_extractor.py.

Hỗ trợ 3 chế độ:
1. --mode synthetic (Mặc định): Không cần webcam hay mediapipe, kiểm chứng đầy đủ:
   - Hợp đồng Schema v2 (33 cột: 12 Metadata + 20 Features ML bất biến phiên quay + 1 Label)
   - Độc lập FPS (15 FPS vs 30 FPS) trên cửa sổ 10.0 giây
   - Hiệu chuẩn nhân tỷ lệ EAR (REF_EAR = 0.280) + lọc nháy mắt baseline (eye_blink < 0.30) + cột đối chứng thô
   - Tính bất biến góc đặt camera và chống nhiễu spike của pitch_drop_max (median - P5)
   - Phân tách blink_rate [0.05s, 0.40s] và avg_closure_duration_sec [0.05s, 3.00s]
   - Ánh xạ 3 lớp thuần UTA-RLDD (0 - Alert, 5 - Low Vigilant, 10 - Drowsy)
2. --mode video --video <path>: Chạy MediaPipe Face Landmarker trên 1 video mẫu.
3. --mode webcam: Chạy trực tiếp trên Webcam trong 12 giây để đo 20 đặc trưng & FPS.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.feature_extractor import (
    BASELINE_MAX_BLINK_SCORE,
    CSV_COLUMNS,
    DEFAULT_THRESHOLDS,
    DEFAULT_WINDOW_SIZE_SEC,
    EAR_BASE_CLIP_MAX,
    EAR_BASE_CLIP_MIN,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    REF_EAR,
    SCHEMA_VERSION,
    FrameFeatures,
    UserBaseline,
    WindowFeatures,
    aggregate_window_features,
    apply_ear_calibration,
    apply_session_pose_calibration,
    compute_ear_scale,
    compute_euler_angles_from_matrix,
    extract_frame_features,
    map_target_label,
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"


def _configure_utf8_stdio() -> None:
    """Ép stdout/stderr dùng UTF-8 để tránh crash UnicodeEncodeError trên Windows cp1252."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _simulate_window(
    fps: int = 30,
    duration_sec: float = DEFAULT_WINDOW_SIZE_SEC,
    base_ear: float = 0.28,
    closed_intervals: Optional[List[tuple[float, float]]] = None,
    yawn_intervals: Optional[List[tuple[float, float]]] = None,
    nod_intervals: Optional[List[tuple[float, float, float]]] = None,
    base_pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 1.0,
    gaze_off_ratio: float = 0.0,
    brow_down: float = 0.05,
    brow_inner_up: float = 0.04,
    mouth_frown: float = 0.03,
) -> List[FrameFeatures]:
    """Tạo chuỗi FrameFeatures giả lập theo thời gian thực để kiểm thử các kịch bản."""
    n_frames = int(round(fps * duration_sec))
    timestamps = np.linspace(0.0, duration_sec, num=n_frames, endpoint=False)
    closed_intervals = closed_intervals or []
    yawn_intervals = yawn_intervals or []
    nod_intervals = nod_intervals or []
    frames: List[FrameFeatures] = []

    for i, t in enumerate(timestamps):
        is_closed = any(start <= t < end for start, end in closed_intervals)
        is_yawn = any(start <= t < end for start, end in yawn_intervals)
        is_gaze_off = (i / max(n_frames, 1)) < gaze_off_ratio

        pitch_val = base_pitch_deg
        for n_start, n_end, drop_deg in nod_intervals:
            if n_start <= t < n_end:
                pitch_val = base_pitch_deg - abs(drop_deg)
                break

        ear = 0.14 if is_closed else base_ear
        eye_blink = 0.82 if is_closed else 0.04
        mar = 0.35 if is_yawn else 0.015

        frames.append(
            FrameFeatures(
                timestamp_sec=float(t),
                valid=True,
                ear=ear,
                ear_raw=ear,
                mar=mar,
                pitch=float(pitch_val),
                yaw=float(yaw_deg),
                roll=float(roll_deg),
                gaze_x_dev=0.22 if is_gaze_off else 0.03,
                gaze_y_dev=0.04,
                is_gaze_off=is_gaze_off and (ear >= DEFAULT_THRESHOLDS["ear_closed_threshold"]),
                eye_blink_score=eye_blink,
                brow_down=brow_down,
                brow_inner_up=brow_inner_up,
                mouth_frown=mouth_frown,
            )
        )
    return frames


def _print_window_table(title: str, win: WindowFeatures) -> None:
    """In bảng 20 đặc trưng ML + metadata thô rõ ràng ra màn hình."""
    print(f"\n--- {title} (valid_frame_ratio = {win.valid_frame_ratio:.2f}) ---")
    data = win.to_dict()
    for col in FEATURE_COLUMNS:
        print(f"  {col:<26}: {data[col]:.4f}")
    print(
        f"  [Raw/Ablation] ear_base={win.ear_base:.4f}, "
        f"ear_mean_raw={win.ear_mean_raw:.4f}, perclos_raw={win.perclos_raw:.4f}, "
        f"pitch_mean_raw={win.pitch_mean_raw:.2f}"
    )


def run_synthetic_tests() -> None:
    """Chạy toàn bộ suite kiểm thử toán học Schema v2 không cần webcam."""
    _configure_utf8_stdio()
    print("=" * 74)
    print(f"KIỂM THỬ PHASE 1: CORE FEATURE EXTRACTOR (SCHEMA V{SCHEMA_VERSION})")
    print("=" * 74)

    # ------------------------------------------------------------------
    # TEST 1: Hợp đồng Schema v2 & 3 trạng thái UTA-RLDD trên cửa sổ 10.0s
    # ------------------------------------------------------------------
    assert len(METADATA_COLUMNS) == 12, f"Kỳ vọng 12 cột metadata, nhận {len(METADATA_COLUMNS)}"
    assert len(FEATURE_COLUMNS) == 20, f"Kỳ vọng 20 đặc trưng ML, nhận {len(FEATURE_COLUMNS)}"
    assert len(CSV_COLUMNS) == 33, f"Kỳ vọng 33 cột CSV, nhận {len(CSV_COLUMNS)}"
    for forbidden in ("pitch_mean", "yaw_mean", "roll_mean", "pitch_abs_mean"):
        assert forbidden not in FEATURE_COLUMNS, f"Không được đưa góc đầu tĩnh {forbidden} vào ML!"
    assert DEFAULT_THRESHOLDS["mar_yawn_threshold"] == 0.25

    focused_frames = _simulate_window(
        fps=30,
        duration_sec=10.0,
        base_ear=0.29,
        closed_intervals=[(2.0, 2.15), (6.5, 6.65)],  # 2 lần chớp mắt nhanh 0.15s
        base_pitch_deg=-3.0,
    )
    low_vigilant_frames = _simulate_window(
        fps=30,
        duration_sec=10.0,
        base_ear=0.245,
        closed_intervals=[(1.5, 1.82), (4.5, 4.84), (7.8, 8.12)],  # Chớp mắt chậm ~0.32s
        nod_intervals=[(5.0, 6.2, 6.0)],
        base_pitch_deg=-3.0,
        gaze_off_ratio=0.15,
        brow_inner_up=0.22,
        mouth_frown=0.12,
    )
    drowsy_frames = _simulate_window(
        fps=30,
        duration_sec=10.0,
        base_ear=0.23,
        closed_intervals=[(0.8, 3.0), (5.5, 8.0)],   # 2 cơn nhắm mắt kéo dài (2.2s và 2.5s)
        yawn_intervals=[(3.5, 4.7)],                 # Ngáp 1.2s với MAR=0.35 > 0.25
        nod_intervals=[(6.0, 7.8, 18.0)],            # Gục đầu sâu 18 độ
        base_pitch_deg=-3.0,
    )

    w_focused = aggregate_window_features(focused_frames, window_size_sec=10.0)
    w_low_vig = aggregate_window_features(low_vigilant_frames, window_size_sec=10.0)
    w_drowsy = aggregate_window_features(drowsy_frames, window_size_sec=10.0)

    _print_window_table("Lớp 0 - Focused / Alert (10s)", w_focused)
    _print_window_table("Lớp 1 - Low_Vigilant / Early_Fatigue (10s)", w_low_vig)
    _print_window_table("Lớp 2 - Drowsy_Disengaged (10s)", w_drowsy)

    for name, w in [("Focused", w_focused), ("Low_Vigilant", w_low_vig), ("Drowsy", w_drowsy)]:
        vec = w.to_vector()
        assert vec.shape == (20,), f"{name}: vector phải có đúng 20 chiều!"
        assert np.all(np.isfinite(vec)), f"{name}: phát hiện NaN hoặc Inf!"

    assert w_drowsy.perclos > 0.40, f"Kỳ vọng PERCLOS cao khi buồn ngủ, thực tế: {w_drowsy.perclos}"
    assert w_drowsy.yawn_ratio > 0.10, f"Kỳ vọng yawn_ratio > 0.10 ở ngưỡng 0.25, thực tế: {w_drowsy.yawn_ratio}"
    assert w_drowsy.mar_p90 > 0.25, f"Kỳ vọng mar_p90 > 0.25 khi ngáp, thực tế: {w_drowsy.mar_p90}"
    assert w_low_vig.avg_closure_duration_sec > w_focused.avg_closure_duration_sec
    assert w_drowsy.avg_closure_duration_sec > 2.0

    # ------------------------------------------------------------------
    # TEST 2: Chứng minh tính độc lập tốc độ khung hình (15 FPS vs 30 FPS)
    # ------------------------------------------------------------------
    actions = [(1.0, 2.5), (4.5, 4.65), (7.2, 7.35)]
    frames_15fps = _simulate_window(fps=15, duration_sec=10.0, base_ear=0.28, closed_intervals=actions)
    frames_30fps = _simulate_window(fps=30, duration_sec=10.0, base_ear=0.28, closed_intervals=actions)

    w_15 = aggregate_window_features(frames_15fps, window_size_sec=10.0)
    w_30 = aggregate_window_features(frames_30fps, window_size_sec=10.0)

    print("\n--- TEST 2: CHỨNG MINH FPS-AGNOSTIC (15 FPS vs 30 FPS trên 10.0s) ---")
    print(f"  15 FPS -> PERCLOS: {w_15.perclos:.4f}, blink_rate: {w_15.blink_rate:.2f}, avg_closure: {w_15.avg_closure_duration_sec:.3f}s")
    print(f"  30 FPS -> PERCLOS: {w_30.perclos:.4f}, blink_rate: {w_30.blink_rate:.2f}, avg_closure: {w_30.avg_closure_duration_sec:.3f}s")

    assert abs(w_15.perclos - w_30.perclos) < 0.04
    assert abs(w_15.blink_rate - w_30.blink_rate) < 0.20
    assert abs(w_15.avg_closure_duration_sec - w_30.avg_closure_duration_sec) < 0.08

    # ------------------------------------------------------------------
    # TEST 3: Hiệu chuẩn Nhân Tỷ lệ EAR + Lọc nháy mắt Baseline + Giữ góc đầu thô
    # ------------------------------------------------------------------
    # Tạo đoạn baseline 10s có xen 2 giây nhắm/chớp mắt (eye_blink = 0.85) để kiểm chứng lọc < 0.30
    calib_frames = _simulate_window(
        fps=30,
        duration_sec=10.0,
        base_ear=0.19,
        closed_intervals=[(1.0, 1.4), (3.0, 4.5), (6.0, 6.5)],
        base_pitch_deg=-12.0,
        yaw_deg=7.5,
    )
    user_base = UserBaseline.from_frames(calib_frames, max_blink_score=BASELINE_MAX_BLINK_SCORE)
    assert user_base is not None
    assert abs(user_base.ear - 0.19) < 1e-6, f"Lọc nháy mắt thất bại: ear_base={user_base.ear}"

    # Kiểm chứng chặn biên clip [0.12, 0.45]
    assert math.isclose(compute_ear_scale(0.05), REF_EAR / EAR_BASE_CLIP_MIN, rel_tol=1e-6)
    assert math.isclose(compute_ear_scale(0.80), REF_EAR / EAR_BASE_CLIP_MAX, rel_tol=1e-6)

    small_eye_live = _simulate_window(
        fps=30,
        duration_sec=10.0,
        base_ear=0.19,
        closed_intervals=[(4.0, 4.16)],  # 1 lần chớp mắt bình thường 0.16s
        base_pitch_deg=-12.0,
        yaw_deg=7.5,
    )
    calibrated_live = [apply_ear_calibration(f, user_base, ref_ear=REF_EAR) for f in small_eye_live]
    w_cal = aggregate_window_features(calibrated_live, window_size_sec=10.0, ear_base=user_base.ear)

    print("\n--- TEST 3: HIỆU CHUẨN NHÂN TỶ LỆ EAR (NGƯỜI MẮT NHỎ ear_base=0.19) ---")
    print(f"  Raw Ablation -> ear_mean_raw: {w_cal.ear_mean_raw:.4f}, perclos_raw: {w_cal.perclos_raw:.4f}")
    print(f"  Calibrated   -> ear_mean:     {w_cal.ear_mean:.4f}, perclos:     {w_cal.perclos:.4f}, ear_base: {w_cal.ear_base:.4f}")

    assert w_cal.perclos_raw > 0.90, "Cột thô ear_mean_raw=0.19 phải phản ánh perclos_raw > 0.90"
    assert abs(w_cal.ear_mean - REF_EAR) < 0.015, "EAR sau nhân tỷ lệ phải về quanh REF_EAR=0.280"
    assert w_cal.perclos < 0.05, f"PERCLOS sau hiệu chuẩn phải < 0.05, thực tế {w_cal.perclos}"
    # Đảm bảo apply_ear_calibration KHÔNG đụng tới góc đầu (chống Session Leakage)
    assert math.isclose(w_cal.pitch_mean_raw, -12.0, abs_tol=1e-5)
    assert math.isclose(w_cal.yaw_mean_raw, 7.5, abs_tol=1e-5)

    # Kiểm chứng apply_session_pose_calibration CHỈ dùng cho App rule
    pose_cal_frame = apply_session_pose_calibration(calibrated_live[0], user_base)
    assert abs(pose_cal_frame.pitch) < 1e-5 and abs(pose_cal_frame.yaw) < 1e-5
    assert math.isclose(pose_cal_frame.ear, calibrated_live[0].ear, rel_tol=1e-6)

    # Kiểm chứng nhánh fallback top-50% khi ít open_frames (< max(5, 15% valid_frames))
    low_blink_bias_frames = _simulate_window(fps=30, duration_sec=10.0, base_ear=0.19)
    for f in low_blink_bias_frames:
        f.eye_blink_score = 0.35
    for idx in (10, 200):
        low_blink_bias_frames[idx].eye_blink_score = 0.10
        low_blink_bias_frames[idx].ear = 0.40
        low_blink_bias_frames[idx].ear_raw = 0.40

    fallback_base = UserBaseline.from_frames(low_blink_bias_frames, max_blink_score=BASELINE_MAX_BLINK_SCORE)
    assert fallback_base is not None
    assert fallback_base.n_frames_used == 150, (
        f"Kỳ vọng fallback dùng top-50% (150 frames), thực tế={fallback_base.n_frames_used}"
    )
    assert abs(fallback_base.ear - 0.19) < 1e-6, (
        f"Fallback top-50% bị kéo lệch bởi 2 frame nhiễu: ear_base={fallback_base.ear}"
    )

    # ------------------------------------------------------------------
    # TEST 4: Tính bất biến góc đặt camera & chống nhiễu spike của pitch_drop_max
    # ------------------------------------------------------------------
    nod_high_cam = _simulate_window(fps=30, duration_sec=10.0, base_pitch_deg=12.0, nod_intervals=[(4.0, 5.5, 18.0)])
    nod_low_cam = _simulate_window(fps=30, duration_sec=10.0, base_pitch_deg=-15.0, nod_intervals=[(4.0, 5.5, 18.0)])
    no_nod_tilt_up = _simulate_window(fps=30, duration_sec=10.0, base_pitch_deg=0.0, nod_intervals=None)
    for f in no_nod_tilt_up:
        if 4.0 <= f.timestamp_sec < 5.5:
            f.pitch = 12.0

    # Chèn 2 frame nhiễu tụt sâu -45° vào cửa sổ 300 frames -> P5 phải miễn nhiễm (pitch_drop_max == 0)
    spike_frames = _simulate_window(fps=30, duration_sec=10.0, base_pitch_deg=-3.0, nod_intervals=None)
    spike_frames[42].pitch = -48.0
    spike_frames[187].pitch = -48.0

    w_high = aggregate_window_features(nod_high_cam, window_size_sec=10.0)
    w_low = aggregate_window_features(nod_low_cam, window_size_sec=10.0)
    w_up = aggregate_window_features(no_nod_tilt_up, window_size_sec=10.0)
    w_spike = aggregate_window_features(spike_frames, window_size_sec=10.0)

    print("\n--- TEST 4: BẤT BIẾN GÓC ĐẶT CAMERA & CHỐNG NHIỄU SPIKE CỦA pitch_drop_max ---")
    print(f"  Camera cao (+12°) -> pitch_mean_raw={w_high.pitch_mean_raw:+.2f}°, pitch_drop_max={w_high.pitch_drop_max:.2f}°")
    print(f"  Camera thấp (-15°)-> pitch_mean_raw={w_low.pitch_mean_raw:+.2f}°, pitch_drop_max={w_low.pitch_drop_max:.2f}°")
    print(f"  Ngửa đầu lên (+12°)-> pitch_drop_max={w_up.pitch_drop_max:.2f}°")
    print(f"  Nhiễu 2 frame (-45°)-> pitch_drop_max={w_spike.pitch_drop_max:.2f}°")

    assert abs(w_high.pitch_drop_max - 18.0) < 0.1
    assert abs(w_low.pitch_drop_max - 18.0) < 0.1
    assert abs(w_high.pitch_drop_max - w_low.pitch_drop_max) < 1e-6
    assert abs(w_up.pitch_drop_max) < 1e-6
    assert abs(w_spike.pitch_drop_max) < 1e-6

    # ------------------------------------------------------------------
    # TEST 5: avg_closure_duration_sec với cơn nhắm mắt > 0.4s và chặn trần 3.0s
    # ------------------------------------------------------------------
    prolonged_only = _simulate_window(fps=30, duration_sec=10.0, closed_intervals=[(2.0, 3.6)])  # 1.6s
    w_prolonged = aggregate_window_features(prolonged_only, window_size_sec=10.0)
    assert w_prolonged.blink_rate == 0.0, "Nhắm 1.6s > 0.40s không được tính vào blink_rate"
    assert 1.50 <= w_prolonged.avg_closure_duration_sec <= 1.70, (
        f"avg_closure_duration_sec phải ~1.60s thay vì 0.0, thực tế={w_prolonged.avg_closure_duration_sec}"
    )

    microsleep_capped = _simulate_window(
        fps=30,
        duration_sec=10.0,
        closed_intervals=[(0.5, 5.5), (7.0, 10.0)],  # 5.0s (bị cap 3.0s) và 3.0s kéo dài tới hết cửa sổ
    )
    w_capped = aggregate_window_features(microsleep_capped, window_size_sec=10.0)
    print("\n--- TEST 5: avg_closure_duration_sec (>0.4s & trần 3.0s) ---")
    print(f"  Nhắm 1.6s -> blink_rate={w_prolonged.blink_rate:.2f}, avg_closure_duration_sec={w_prolonged.avg_closure_duration_sec:.3f}s")
    print(f"  Nhắm 5.0s + 3.0s cuối cửa sổ -> avg_closure_duration_sec={w_capped.avg_closure_duration_sec:.3f}s")
    assert 2.90 <= w_capped.avg_closure_duration_sec <= 3.00

    # ------------------------------------------------------------------
    # TEST 6: Ma trận xoay 4x4 (khóa dấu pitch OpenGL) & Ánh xạ 3 lớp thuần UTA-RLDD
    # ------------------------------------------------------------------
    p0, y0, r0 = compute_euler_angles_from_matrix(np.eye(4, dtype=np.float64))
    assert abs(p0) < 1e-5 and abs(y0) < 1e-5 and abs(r0) < 1e-5

    # Xoay thật R_x(+20°) trong hệ tọa độ OpenGL của MediaPipe (cúi đầu xuống) -> phải trả pitch = -20.0°
    rad_down = math.radians(20.0)
    rx_nod_down = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, math.cos(rad_down), -math.sin(rad_down), 0.0],
            [0.0, math.sin(rad_down), math.cos(rad_down), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    p_down, y_down, r_down = compute_euler_angles_from_matrix(rx_nod_down)
    assert math.isclose(p_down, -20.0, abs_tol=1e-4), f"Cúi đầu R_x(+20°) phải ra pitch=-20.0°, thực tế={p_down}"
    assert abs(y_down) < 1e-4 and abs(r_down) < 1e-4

    # Xoay R_x(-15°) (ngửa đầu lên) -> phải trả pitch = +15.0°
    rad_up = math.radians(-15.0)
    rx_tilt_up = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, math.cos(rad_up), -math.sin(rad_up), 0.0],
            [0.0, math.sin(rad_up), math.cos(rad_up), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    p_up, y_up, r_up = compute_euler_angles_from_matrix(rx_tilt_up)
    assert math.isclose(p_up, 15.0, abs_tol=1e-4), f"Ngửa đầu R_x(-15°) phải ra pitch=+15.0°, thực tế={p_up}"
    assert abs(y_up) < 1e-4 and abs(r_up) < 1e-4

    print("\n--- TEST 6: KHÓA QUY ƯỚC DẤU PITCH OPENGL MEDIAPIPE ---")
    print(f"  R_x(+20° cúi đầu)  -> pitch={p_down:+.2f}° | R_x(-15° ngửa đầu) -> pitch={p_up:+.2f}°")

    assert map_target_label("0") == 0
    assert map_target_label(0) == 0
    assert map_target_label("Alert") == 0
    assert map_target_label("5") == 1
    assert map_target_label(5) == 1
    assert map_target_label("Low Vigilant") == 1
    assert map_target_label("low_vigilant") == 1
    assert map_target_label("10") == 2
    assert map_target_label(10) == 2
    assert map_target_label("Drowsy") == 2
    assert map_target_label("unknown") is None
    assert map_target_label(None) is None

    print("\n[THÀNH CÔNG] Toàn bộ 6 nhóm kiểm thử Phase 1 (Schema v2) đều vượt qua 100%!")


def _ensure_mediapipe_model(model_path: Path) -> Path:
    """Kiểm tra file face_landmarker.task, nếu chưa có thì tự tải về models/."""
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải model MediaPipe về: {model_path} ...")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    print("Tải xong face_landmarker.task!")
    return model_path


def run_media_test(mode: str, video_path: Optional[str], model_path: Path, seconds: float) -> None:
    """Chạy kiểm thử thực tế trên Video hoặc Webcam bằng OpenCV + MediaPipe."""
    try:
        import cv2
        import mediapipe as mp  # type: ignore[import-not-found]
        from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
        from mediapipe.tasks.python import vision as mp_vision  # type: ignore[import-not-found]
    except ImportError as exc:
        print(f"[LỖI THIẾU THƯ VIỆN] Không thể chạy chế độ {mode}: {exc}")
        print(
            "Hãy cài đặt đầy đủ thư viện vào đúng Python/venv đang dùng:\n"
            "  pip install opencv-python \"mediapipe>=0.10.14\""
        )
        sys.exit(1)

    _ensure_mediapipe_model(model_path)

    base_options = mp_python.BaseOptions(
        model_asset_path=str(model_path),
        delegate=mp_python.BaseOptions.Delegate.CPU,
    )
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )

    cap = cv2.VideoCapture(0 if mode == "webcam" else str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở nguồn video: {mode} ({video_path})")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0 or np.isnan(fps):
        fps = 30.0

    collected_frames: List[FrameFeatures] = []
    process_times_ms: List[float] = []
    start_wall = time.perf_counter()
    last_ts_ms = -1
    frame_idx = 0

    print(f"\nĐang chạy kiểm thử {mode.upper()} trong tối đa {seconds:.1f} giây (Nhấn 'q' để dừng sớm)...")
    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame_bgr = cap.read()
            if not ret:
                break

            now_sec = time.perf_counter() - start_wall
            if mode == "webcam" and now_sec > seconds:
                break

            if mode == "video":
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                if pos_msec and pos_msec > 0:
                    ts_ms = int(round(pos_msec))
                else:
                    ts_ms = int(round((frame_idx / fps) * 1000.0))
            else:
                ts_ms = int(round(now_sec * 1000.0))

            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            frame_idx += 1

            h, w = frame_bgr.shape[:2]
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            t0 = time.perf_counter()
            result = landmarker.detect_for_video(mp_image, ts_ms)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            process_times_ms.append(dt_ms)

            feat = extract_frame_features(result, w, h, timestamp_sec=ts_ms / 1000.0)
            collected_frames.append(feat)

            if mode == "webcam":
                if feat.valid:
                    status_text = (
                        f"EAR:{feat.ear:.2f} MAR:{feat.mar:.2f} "
                        f"Pitch:{feat.pitch:+.1f} Yaw:{feat.yaw:+.1f}"
                    )
                    color = (0, 255, 0)
                else:
                    status_text = "NO FACE DETECTED"
                    color = (0, 0, 255)
                cv2.putText(frame_bgr, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.imshow("Phase 1 Extractor V2 Test (Nhan Q de thoat)", frame_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    if mode == "webcam":
        cv2.destroyAllWindows()

    if not collected_frames:
        print("Không đọc được khung hình nào.")
        return

    latest_t = collected_frames[-1].timestamp_sec
    window_slice = [f for f in collected_frames if f.timestamp_sec >= latest_t - DEFAULT_WINDOW_SIZE_SEC]
    win_feat = aggregate_window_features(window_slice, window_size_sec=DEFAULT_WINDOW_SIZE_SEC)
    _print_window_table(f"KẾT QUẢ TỔNG HỢP {DEFAULT_WINDOW_SIZE_SEC:.0f} GIÂY ({mode.upper()})", win_feat)

    avg_ms = float(np.mean(process_times_ms)) if process_times_ms else 0.0
    print(f"\nTốc độ xử lý trung bình: {avg_ms:.2f} ms/frame (~{1000.0 / max(avg_ms, 1e-3):.1f} FPS)")


def main() -> None:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Kiểm thử Phase 1 (Schema v2) - Core Feature Extractor")
    parser.add_argument("--mode", choices=["synthetic", "video", "webcam"], default="synthetic")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn file video khi dùng --mode video")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Đường dẫn face_landmarker.task")
    parser.add_argument("--seconds", type=float, default=12.0, help="Thời gian chạy test webcam (giây)")
    args = parser.parse_args()

    if args.mode == "synthetic":
        run_synthetic_tests()
    else:
        if args.mode == "video" and not args.video:
            parser.error("Cần truyền --video <đường_dẫn> khi chọn --mode video")
        run_media_test(args.mode, args.video, Path(args.model), args.seconds)


if __name__ == "__main__":
    main()
