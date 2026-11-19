"""
Script kiểm thử Phase 1 cho module lõi src/core/feature_extractor.py.

Hỗ trợ 3 chế độ:
1. --mode synthetic (Mặc định): Không cần webcam hay mediapipe, tạo dữ liệu giả lập
   để kiểm chứng logic toán học, tính độc lập FPS (15 FPS vs 30 FPS) và Calibration.
2. --mode video --video <path>: Chạy MediaPipe Face Landmarker trên 1 video mẫu.
3. --mode webcam: Chạy trực tiếp trên Webcam 10 giây để đo 18 đặc trưng & tốc độ xử lý.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path
from typing import List

import numpy as np

# Thêm thư mục gốc dự án vào sys.path để import được src.core.feature_extractor
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.feature_extractor import (
    DEFAULT_FOCUSED_MEDIANS,
    FEATURE_COLUMNS,
    FrameFeatures,
    UserBaseline,
    WindowFeatures,
    aggregate_window_features,
    apply_frame_calibration,
    compute_euler_angles_from_matrix,
    extract_frame_features,
    map_target_label,
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"


def _simulate_window(
    fps: int,
    duration_sec: float,
    base_ear: float,
    closed_intervals: List[tuple[float, float]],
    yawn_intervals: List[tuple[float, float]] | None = None,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    gaze_off_ratio: float = 0.0,
    brow_down: float = 0.05,
    mouth_frown: float = 0.05,
) -> List[FrameFeatures]:
    """Tạo chuỗi FrameFeatures giả lập theo thời gian thực để test các kịch bản."""
    n_frames = int(round(fps * duration_sec))
    timestamps = np.linspace(0.0, duration_sec, num=n_frames, endpoint=False)
    yawn_intervals = yawn_intervals or []
    frames: List[FrameFeatures] = []

    for i, t in enumerate(timestamps):
        is_closed = any(start <= t < end for start, end in closed_intervals)
        is_yawn = any(start <= t < end for start, end in yawn_intervals)
        is_gaze_off = (i / max(n_frames, 1)) < gaze_off_ratio

        ear = 0.14 if is_closed else base_ear
        eye_blink = 0.80 if is_closed else 0.05
        mar = 0.72 if is_yawn else 0.04

        frames.append(
            FrameFeatures(
                timestamp_sec=float(t),
                valid=True,
                ear=ear,
                mar=mar,
                pitch=pitch_deg,
                yaw=yaw_deg,
                roll=1.5,
                gaze_x_dev=0.22 if is_gaze_off else 0.03,
                gaze_y_dev=0.04,
                is_gaze_off=is_gaze_off and (ear >= 0.21),
                eye_blink_score=eye_blink,
                brow_down=brow_down,
                brow_inner_up=0.04,
                mouth_frown=mouth_frown,
            )
        )
    return frames


def _print_window_table(title: str, win: WindowFeatures) -> None:
    """In bảng 18 đặc trưng rõ ràng ra màn hình."""
    print(f"\n--- {title} (valid_frame_ratio = {win.valid_frame_ratio:.2f}) ---")
    data = win.to_dict()
    for col in FEATURE_COLUMNS:
        print(f"  {col:<24}: {data[col]:.4f}")


def run_synthetic_tests() -> None:
    """Chạy bộ kiểm thử toán học hoàn chỉnh không cần webcam."""
    print("=" * 70)
    print("KIỂM THỬ PHASE 1: CORE FEATURE EXTRACTOR (SYNTHETIC SUITE)")
    print("=" * 70)

    # ------------------------------------------------------------------
    # TEST 1: Mô phỏng 3 trạng thái học tập (Focused / Bored / Drowsy)
    # ------------------------------------------------------------------
    focused_frames = _simulate_window(
        fps=30,
        duration_sec=5.0,
        base_ear=0.29,
        closed_intervals=[(1.0, 1.18)],  # 1 lần chớp mắt bình thường 0.18s
        yaw_deg=1.0,
        pitch_deg=-2.0,
    )
    bored_frames = _simulate_window(
        fps=30,
        duration_sec=5.0,
        base_ear=0.26,
        closed_intervals=[(0.8, 0.96), (3.1, 3.26)],  # 2 lần chớp mắt
        yaw_deg=24.0,       # Quay đầu nhìn đi chỗ khác
        gaze_off_ratio=0.6, # Liếc mắt 60% thời gian
        mouth_frown=0.38,   # Xị khóe miệng chán nản
    )
    drowsy_frames = _simulate_window(
        fps=30,
        duration_sec=5.0,
        base_ear=0.25,
        closed_intervals=[(0.5, 2.2), (3.0, 4.3)],  # Nhắm mắt kéo dài tổng 3.0s / 5s
        yawn_intervals=[(2.3, 3.0)],                # Ngáp 0.7s
        pitch_deg=-25.0,                            # Gục đầu xuống
    )

    w_focused = aggregate_window_features(focused_frames, window_size_sec=5.0)
    w_bored = aggregate_window_features(bored_frames, window_size_sec=5.0)
    w_drowsy = aggregate_window_features(drowsy_frames, window_size_sec=5.0)

    _print_window_table("Trạng thái 0 - Focused", w_focused)
    _print_window_table("Trạng thái 1 - Bored_Distracted", w_bored)
    _print_window_table("Trạng thái 2 - Drowsy_Disengaged", w_drowsy)

    # Kiểm tra thứ tự vector và không có NaN/Inf
    for name, w in [("Focused", w_focused), ("Bored", w_bored), ("Drowsy", w_drowsy)]:
        vec = w.to_vector()
        assert vec.shape == (18,), f"{name}: vector phải có đúng 18 chiều!"
        assert np.all(np.isfinite(vec)), f"{name}: phát hiện NaN hoặc Inf!"

    assert w_drowsy.perclos > 0.50, f"Kỳ vọng PERCLOS cao khi buồn ngủ, thực tế: {w_drowsy.perclos}"
    assert w_drowsy.yawn_ratio > 0.10, f"Kỳ vọng yawn_ratio > 0.10, thực tế: {w_drowsy.yawn_ratio}"
    assert w_bored.gaze_off_center_ratio > 0.45, "Kỳ vọng gaze_off_center_ratio cao khi lơ đãng"

    # ------------------------------------------------------------------
    # TEST 2: Chứng minh tính độc lập tốc độ khung hình (15 FPS vs 30 FPS)
    # ------------------------------------------------------------------
    # Cùng 1 hành động: nhắm mắt kéo dài 1.5s (từ 0.5 -> 2.0s) + chớp mắt 2 lần (0.15s mỗi lần)
    actions = [(0.5, 2.0), (2.8, 2.95), (3.8, 3.95)]
    frames_15fps = _simulate_window(fps=15, duration_sec=5.0, base_ear=0.28, closed_intervals=actions)
    frames_30fps = _simulate_window(fps=30, duration_sec=5.0, base_ear=0.28, closed_intervals=actions)

    w_15 = aggregate_window_features(frames_15fps, window_size_sec=5.0)
    w_30 = aggregate_window_features(frames_30fps, window_size_sec=5.0)

    print("\n--- TEST 2: CHỨNG MINH FPS-AGNOSTIC (15 FPS vs 30 FPS) ---")
    print(f"  15 FPS -> PERCLOS: {w_15.perclos:.4f}, blink_rate: {w_15.blink_rate:.2f}")
    print(f"  30 FPS -> PERCLOS: {w_30.perclos:.4f}, blink_rate: {w_30.blink_rate:.2f}")

    assert abs(w_15.perclos - w_30.perclos) < 0.05, "PERCLOS lệch quá nhiều giữa 15 FPS và 30 FPS!"
    assert abs(w_15.blink_rate - w_30.blink_rate) < 0.25, "blink_rate lệch quá nhiều giữa 15 FPS và 30 FPS!"

    # ------------------------------------------------------------------
    # TEST 3: Chứng minh Frame-level Calibration cho người mắt nhỏ bẩm sinh
    # ------------------------------------------------------------------
    small_eye_calib_frames = _simulate_window(
        fps=30, duration_sec=3.0, base_ear=0.19, closed_intervals=[], pitch_deg=5.0, yaw_deg=-4.0
    )
    user_base = UserBaseline.from_frames(small_eye_calib_frames)
    assert user_base is not None

    small_eye_live = _simulate_window(
        fps=30, duration_sec=5.0, base_ear=0.19, closed_intervals=[(2.0, 2.15)], pitch_deg=5.0, yaw_deg=-4.0
    )
    # Nếu KHÔNG hiệu chuẩn -> toàn bộ frame mở mắt EAR=0.19 < 0.21 bị tưởng nhầm là nhắm mắt!
    w_uncalibrated = aggregate_window_features(small_eye_live, window_size_sec=5.0)
    # Sau KHI hiệu chuẩn từng frame -> EAR mở mắt được đưa về ~0.284
    calibrated_live = [
        apply_frame_calibration(f, user_base, DEFAULT_FOCUSED_MEDIANS) for f in small_eye_live
    ]
    w_calibrated = aggregate_window_features(calibrated_live, window_size_sec=5.0)

    print("\n--- TEST 3: CHỨNG MINH FRAME-LEVEL CALIBRATION (NGƯỜI MẮT NHỎ EAR=0.19) ---")
    print(f"  Chưa Calibration -> ear_mean: {w_uncalibrated.ear_mean:.4f}, PERCLOS (báo nhầm): {w_uncalibrated.perclos:.4f}")
    print(f"  Đã Calibration   -> ear_mean: {w_calibrated.ear_mean:.4f}, PERCLOS (chuẩn xác): {w_calibrated.perclos:.4f}")

    assert w_uncalibrated.perclos > 0.90, "Kỳ vọng chưa calibration sẽ báo nhầm nhắm mắt."
    assert w_calibrated.perclos < 0.10, "Kỳ vọng sau calibration PERCLOS trở về bình thường (< 0.10)."

    # ------------------------------------------------------------------
    # TEST 4: Kiểm tra Ma trận xoay 4x4 -> góc Euler & Ánh xạ nhãn
    # ------------------------------------------------------------------
    identity_4x4 = np.eye(4, dtype=np.float64)
    p, y, r = compute_euler_angles_from_matrix(identity_4x4)
    assert abs(p) < 1e-5 and abs(y) < 1e-5 and abs(r) < 1e-5

    assert map_target_label("DAISEE", engagement=0, boredom=0) == 2
    assert map_target_label("DAISEE", engagement=2, boredom=2) == 1
    assert map_target_label("DAISEE", engagement=3, boredom=0) == 0
    assert map_target_label("EXTERNAL_ALERT") == 0
    assert map_target_label("EXTERNAL_DROWSY") == 2
    assert map_target_label("EXTERNAL_LOW_VIGILANT") is None

    print("\n[THÀNH CÔNG] Toàn bộ bài kiểm thử Phase 1 đều vượt qua 100%!")


def _ensure_mediapipe_model(model_path: Path) -> Path:
    """Kiểm tra file face_landmarker.task, nếu chưa có thì tự tải về models/."""
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải model MediaPipe về: {model_path} ...")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    print("Tải xong face_landmarker.task!")
    return model_path


def run_media_test(mode: str, video_path: str | None, model_path: Path, seconds: float) -> None:
    """Chạy kiểm thử thực tế trên Video hoặc Webcam bằng OpenCV + MediaPipe."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        print(f"[LỖI THIẾU THƯ VIỆN] Không thể chạy chế độ {mode}: {exc}")
        print("Hãy cài đặt thư viện trước: pip install opencv-python mediapipe")
        sys.exit(1)

    _ensure_mediapipe_model(model_path)

    base_options = mp.tasks.BaseOptions(
        model_asset_path=str(model_path),
        delegate=mp.tasks.BaseOptions.Delegate.CPU,
    )
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )

    cap = cv2.VideoCapture(0 if mode == "webcam" else str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở nguồn video: {mode} ({video_path})")

    collected_frames: List[FrameFeatures] = []
    process_times_ms: List[float] = []
    start_wall = time.perf_counter()
    last_ts_ms = -1

    print(f"\nĐang chạy kiểm thử {mode.upper()} trong tối đa {seconds:.1f} giây (Nhấn 'q' để dừng sớm)...")
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame_bgr = cap.read()
            if not ret:
                break

            now_sec = time.perf_counter() - start_wall
            if mode == "webcam" and now_sec > seconds:
                break

            if mode == "video":
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                ts_ms = int(round(pos_msec))
            else:
                ts_ms = int(round(now_sec * 1000.0))

            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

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
                status_text = f"EAR:{feat.ear:.2f} MAR:{feat.mar:.2f} Pitch:{feat.pitch:.1f} Yaw:{feat.yaw:.1f}"
                cv2.putText(frame_bgr, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Phase 1 Extractor Test (Nhan Q de thoat)", frame_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    if mode == "webcam":
        cv2.destroyAllWindows()

    if not collected_frames:
        print("Không đọc được khung hình nào.")
        return

    # Lấy 5 giây cuối cùng để tổng hợp thử 1 cửa sổ
    latest_t = collected_frames[-1].timestamp_sec
    window_slice = [f for f in collected_frames if f.timestamp_sec >= latest_t - 5.0]
    win_feat = aggregate_window_features(window_slice, window_size_sec=5.0)
    _print_window_table(f"KẾT QUẢ TỔNG HỢP 5 GIÂY ({mode.upper()})", win_feat)

    avg_ms = float(np.mean(process_times_ms)) if process_times_ms else 0.0
    print(f"\nTốc độ xử lý trung bình: {avg_ms:.2f} ms/frame (~{1000.0 / max(avg_ms, 1e-3):.1f} FPS)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm thử Phase 1 - Core Feature Extractor")
    parser.add_argument("--mode", choices=["synthetic", "video", "webcam"], default="synthetic")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn file video khi dùng --mode video")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Đường dẫn face_landmarker.task")
    parser.add_argument("--seconds", type=float, default=10.0, help="Thời gian chạy test webcam (giây)")
    args = parser.parse_args()

    if args.mode == "synthetic":
        run_synthetic_tests()
    else:
        if args.mode == "video" and not args.video:
            parser.error("Cần truyền --video <đường_dẫn> khi chọn --mode video")
        run_media_test(args.mode, args.video, Path(args.model), args.seconds)


if __name__ == "__main__":
    main()

