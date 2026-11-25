"""
Module lõi trích xuất 20 đặc trưng hành vi học tập (Schema v2) từ MediaPipe Face Landmarker.

Đặc điểm thiết kế (Self-Contained - V2 Pure UTA-RLDD):
- Không import bất kỳ file nào khác trong dự án, chỉ dùng thư viện chuẩn + numpy.
- Có thể copy nguyên văn lên Kaggle/Colab (%%writefile feature_extractor.py) để đảm bảo
  logic trích xuất lúc huấn luyện (Cloud) và lúc chạy thật (Local) giống nhau 100%,
  triệt tiêu lỗi Train-Serve Skew.
- Bất biến phiên quay (Session-Invariant): loại bỏ góc đầu tĩnh (pitch_mean, yaw_mean, roll_mean)
  khỏi vector đặc trưng ML; chỉ hiệu chuẩn nhân tỷ lệ cho EAR về hằng số cố định REF_EAR = 0.280.
- Mọi chỉ số thời gian đều chuẩn hóa theo giây thực tế (FPS-agnostic) trên cửa sổ 10.0 giây.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Phiên bản Schema hợp đồng giữa Kaggle Extraction, Cloud Training và Local Inference
SCHEMA_VERSION: str = "2.0.0"

# Hằng số rất nhỏ để chống lỗi chia cho 0 (ZeroDivisionError)
EPSILON: float = 1e-6

# Khoảng thời gian tối đa tính cho 1 frame liên tiếp (0.25 giây).
# Chặn việc cộng dồn thời gian mất dấu khuôn mặt kéo dài vào thời gian nhắm mắt/ngáp.
MAX_FRAME_DT_SEC: float = 0.25

# Độ dài cửa sổ mặc định (10.0 giây để bắt đủ nhịp chớp mắt chậm & sụp mí của Low Vigilant)
DEFAULT_WINDOW_SIZE_SEC: float = 10.0

# Hằng số sinh lý tham chiếu cố định dùng cho hiệu chuẩn nhân tỷ lệ EAR (độc lập tập dữ liệu)
REF_EAR: float = 0.280
EAR_BASE_CLIP_MIN: float = 0.12
EAR_BASE_CLIP_MAX: float = 0.45
BASELINE_MAX_BLINK_SCORE: float = 0.30

# ==============================================================================
# 1. HỢP ĐỒNG CỘT DỮ LIỆU & NGƯỠNG MẶC ĐỊNH (INTERFACE CONTRACT - SCHEMA V2)
# ==============================================================================

# 12 cột Metadata & Đối chứng Ablation (KHÔNG đưa vào mô hình ML)
METADATA_COLUMNS: List[str] = [
    "clip_id",
    "subject_id",
    "fold_id",
    "source_dataset",
    "window_index",
    "valid_frame_ratio",
    "ear_base",
    "ear_mean_raw",
    "perclos_raw",
    "pitch_mean_raw",
    "yaw_mean_raw",
    "roll_mean_raw",
]

# Thứ tự 20 đặc trưng ML bất biến phiên quay (Schema v2) dùng chung giữa Train và Inference
FEATURE_COLUMNS: List[str] = [
    # Nhóm Mắt & Chớp/Nhắm mắt (8)
    "ear_mean",
    "ear_std",
    "ear_min",
    "ear_p10",
    "perclos",
    "blink_rate",
    "avg_closure_duration_sec",
    "eye_blink_mean",
    # Nhóm Miệng & Ngáp (4)
    "mar_mean",
    "mar_max",
    "mar_p90",
    "yawn_ratio",
    # Nhóm Động lực học Tư thế đầu & Ánh nhìn - Bất biến góc máy (5)
    "pitch_std",
    "yaw_std",
    "roll_std",
    "pitch_drop_max",
    "gaze_off_center_ratio",
    # Nhóm Biểu cảm Cơ mặt Blendshapes (3)
    "brow_down_mean",
    "brow_inner_up_mean",
    "mouth_frown_mean",
]

TARGET_COLUMN: str = "label"

# Tổng cộng 33 cột trong dataset_features.csv (12 Metadata + 20 Features + 1 Label)
CSV_COLUMNS: List[str] = METADATA_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "ear_closed_threshold": 0.21,           # EAR (sau hiệu chuẩn) dưới mức này coi như mắt đang nhắm
    "ear_open_hysteresis": 0.23,            # EAR phải vượt mức này mới tính là đã mở mắt lại
    "eye_blink_blendshape_threshold": 0.55, # Ngưỡng blendshape eyeBlink báo hiệu nhắm mắt
    "eye_open_blendshape_hysteresis": 0.45, # Ngưỡng blendshape xác nhận đã mở mắt lại
    "blink_min_duration_sec": 0.05,         # Đóng mắt quá nhanh < 50ms là nhiễu
    "blink_max_duration_sec": 0.40,         # Nhắm <= 400ms được đếm là chớp mắt nhanh (blink_rate)
    "closure_max_duration_sec": 3.00,       # Trần thời lượng nhắm mắt cho avg_closure_duration_sec
    "mar_yawn_threshold": 0.25,             # Ngưỡng MAR viền môi trong phát hiện ngáp (chốt sau Sanity Check 2.0)
    "gaze_x_dev_threshold": 0.15,           # Độ lệch đồng tử ngang cho phép
    "gaze_y_dev_threshold": 0.18,           # Độ lệch đồng tử dọc cho phép
    "baseline_max_blink_score": 0.30,       # Chỉ lấy frame mắt mở (eye_blink < 0.30) tính ear_base
}

CLASS_NAMES: Dict[int, str] = {
    0: "0 - Focused_Alert",
    1: "1 - Low_Vigilant",
    2: "2 - Drowsy_Disengaged",
}

# ==============================================================================
# 2. BẢN ĐỒ CHỈ SỐ 478 ĐIỂM MỐC MEDIAPIPE (LANDMARK INDICES)
# ==============================================================================

# 6 điểm viền mắt cho công thức Eye Aspect Ratio (EAR):
# [khóe ngoài, mí trên 1, mí trên 2, khóe trong, mí dưới 2, mí dưới 1]
LEFT_EYE_INDICES: List[int] = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES: List[int] = [362, 385, 387, 263, 373, 380]

# 8 điểm viền môi trong (Inner Lip) cho công thức Mouth Aspect Ratio (MAR):
# Chọn viền trong để không bị sai lệch giữa người môi dày và môi mỏng.
INNER_LIP_CORNERS: Tuple[int, int] = (78, 308)
INNER_LIP_VERTICAL_PAIRS: List[Tuple[int, int]] = [
    (81, 178),  # Cặp dọc bên trái
    (13, 14),   # Cặp dọc chính giữa
    (311, 402), # Cặp dọc bên phải
]

# Chỉ số tâm đồng tử (Iris landmarks - bản 478 điểm của MediaPipe Face Landmarker)
LEFT_IRIS_CENTER: int = 468
RIGHT_IRIS_CENTER: int = 473

# Điểm mốc hốc mắt để đo tỉ lệ vị trí đồng tử (trái/phải và trên/dưới)
LEFT_EYE_HORIZ: Tuple[int, int] = (33, 133)
LEFT_EYE_VERT: Tuple[int, int] = (159, 145)
RIGHT_EYE_HORIZ: Tuple[int, int] = (362, 263)
RIGHT_EYE_VERT: Tuple[int, int] = (386, 374)


# ==============================================================================
# 3. CẤU TRÚC DỮ LIỆU (DATACLASSES)
# ==============================================================================

@dataclass
class FrameFeatures:
    """Lưu toàn bộ chỉ số trích xuất được từ MỘT khung hình (frame) tại thời điểm t."""

    timestamp_sec: float
    valid: bool
    ear: float = 0.0
    ear_raw: Optional[float] = None
    mar: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    gaze_x_dev: float = 0.0
    gaze_y_dev: float = 0.0
    is_gaze_off: bool = False
    eye_blink_score: float = 0.0
    brow_down: float = 0.0
    brow_inner_up: float = 0.0
    mouth_frown: float = 0.0


@dataclass
class UserBaseline:
    """
    Mốc cơ sở cá nhân thu thập lúc tỉnh táo (đoạn 5s-35s video 0 khi extract, hoặc 3s đầu phím 'C').
    - ear: dùng để hiệu chuẩn nhân tỷ lệ xuyên phiên cho mô hình ML.
    - pitch, yaw, roll: CHỈ dùng cho tầng Rule hình học cùng phiên ngồi trên Webcam App.
    """

    ear: float
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    n_frames_used: int = 0

    @classmethod
    def from_frames(
        cls,
        frames: Sequence[FrameFeatures],
        max_blink_score: float = BASELINE_MAX_BLINK_SCORE,
    ) -> Optional["UserBaseline"]:
        """
        Tính trung vị (median) cho UserBaseline.
        Chỉ dùng open_frames (eye_blink_score < 0.30) khi đạt ít nhất max(5, 15% valid_frames);
        ngược lại fallback lấy trung vị nửa trên (top 50%) giá trị ear_raw trong valid_frames.
        """
        valid_frames = [f for f in frames if f.valid]
        if not valid_frames:
            return None

        open_frames = [f for f in valid_frames if f.eye_blink_score < max_blink_score]
        min_open = max(5, int(0.15 * len(valid_frames)))

        if len(open_frames) >= min_open:
            raw_ears = [f.ear_raw if f.ear_raw is not None else f.ear for f in open_frames]
            ear_base = float(np.median(raw_ears))
            n_used = len(open_frames)
        else:
            all_raw_ears = np.sort(
                np.array(
                    [f.ear_raw if f.ear_raw is not None else f.ear for f in valid_frames],
                    dtype=np.float64,
                )
            )
            top_half = all_raw_ears[len(all_raw_ears) // 2 :]
            ear_base = float(np.median(top_half))
            n_used = int(len(top_half))

        return cls(
            ear=ear_base,
            pitch=float(np.median([f.pitch for f in valid_frames])),
            yaw=float(np.median([f.yaw for f in valid_frames])),
            roll=float(np.median([f.roll for f in valid_frames])),
            n_frames_used=n_used,
        )


@dataclass
class WindowFeatures:
    """Kết quả tổng hợp 20 đặc trưng ML + metadata chất lượng & đối chứng thô cho 1 cửa sổ 10 giây."""

    valid_frame_ratio: float
    # 20 đặc trưng ML (FEATURE_COLUMNS)
    ear_mean: float = 0.0
    ear_std: float = 0.0
    ear_min: float = 0.0
    ear_p10: float = 0.0
    perclos: float = 0.0
    blink_rate: float = 0.0
    avg_closure_duration_sec: float = 0.0
    eye_blink_mean: float = 0.0
    mar_mean: float = 0.0
    mar_max: float = 0.0
    mar_p90: float = 0.0
    yawn_ratio: float = 0.0
    pitch_std: float = 0.0
    yaw_std: float = 0.0
    roll_std: float = 0.0
    pitch_drop_max: float = 0.0
    gaze_off_center_ratio: float = 0.0
    brow_down_mean: float = 0.0
    brow_inner_up_mean: float = 0.0
    mouth_frown_mean: float = 0.0
    # 6 cột đối chứng Ablation & Kiểm toán Session (METADATA_COLUMNS)
    ear_base: float = REF_EAR
    ear_mean_raw: float = 0.0
    perclos_raw: float = 0.0
    pitch_mean_raw: float = 0.0
    yaw_mean_raw: float = 0.0
    roll_mean_raw: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Chuyển đổi toàn bộ các trường sang dictionary."""
        return asdict(self)

    def to_vector(self) -> np.ndarray:
        """Trả về vector numpy 20 phần tử đúng thứ tự FEATURE_COLUMNS để đưa vào Model ML."""
        data = self.to_dict()
        vec = np.array([data[col] for col in FEATURE_COLUMNS], dtype=np.float32)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


# ==============================================================================
# 4. CÁC HÀM TOÁN HỌC TRÍCH XUẤT TỪNG KHUNG HÌNH (FRAME-LEVEL)
# ==============================================================================

def _euclid_2d(p1: np.ndarray, p2: np.ndarray) -> float:
    """Tính khoảng cách Euclid 2D giữa hai điểm ảnh."""
    return float(np.linalg.norm(p1[:2] - p2[:2]))


def _single_eye_ear(landmarks_xy: np.ndarray, indices: Sequence[int]) -> float:
    """Tính Eye Aspect Ratio cho 1 bên mắt từ 6 điểm mốc."""
    p1, p2, p3, p4, p5, p6 = [landmarks_xy[i] for i in indices]
    vertical_1 = _euclid_2d(p2, p6)
    vertical_2 = _euclid_2d(p3, p5)
    horizontal = _euclid_2d(p1, p4)
    return (vertical_1 + vertical_2) / (2.0 * horizontal + EPSILON)


def compute_ear(landmarks_xy: np.ndarray) -> float:
    """Tính EAR trung bình 2 mắt (mắt mở ~0.28, mắt nhắm < 0.21)."""
    left_ear = _single_eye_ear(landmarks_xy, LEFT_EYE_INDICES)
    right_ear = _single_eye_ear(landmarks_xy, RIGHT_EYE_INDICES)
    return float((left_ear + right_ear) / 2.0)


def compute_mar(landmarks_xy: np.ndarray) -> float:
    """Tính MAR (độ mở miệng) từ 8 điểm viền môi trong (ngáp > 0.25)."""
    left_corner = landmarks_xy[INNER_LIP_CORNERS[0]]
    right_corner = landmarks_xy[INNER_LIP_CORNERS[1]]
    mouth_width = _euclid_2d(left_corner, right_corner)

    vertical_sum = sum(
        _euclid_2d(landmarks_xy[top], landmarks_xy[bottom])
        for top, bottom in INNER_LIP_VERTICAL_PAIRS
    )
    return float(vertical_sum / (3.0 * mouth_width + EPSILON))


def _project_point_ratio(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Chiếu vị trí 1 điểm lên đoạn thẳng nối start -> end, trả về tỉ lệ nằm trong [0, 1]."""
    axis = end[:2] - start[:2]
    axis_len_sq = float(np.dot(axis, axis))
    if axis_len_sq < EPSILON:
        return 0.5
    ratio = float(np.dot(point[:2] - start[:2], axis) / axis_len_sq)
    return float(np.clip(ratio, 0.0, 1.0))


def compute_gaze_deviation(
    landmarks_xy: np.ndarray,
    ear_value: float,
    thresholds: Optional[Dict[str, float]] = None,
) -> Tuple[float, float, bool]:
    """
    Đo độ lệch tâm đồng tử (Iris 468, 473) so với trung tâm hốc mắt.
    Trả về: (độ lệch ngang delta_gx, độ lệch dọc delta_gy, cờ is_gaze_off).
    """
    cfg = thresholds or DEFAULT_THRESHOLDS

    if landmarks_xy.shape[0] <= RIGHT_IRIS_CENTER:
        return 0.0, 0.0, False

    iris_l = landmarks_xy[LEFT_IRIS_CENTER]
    iris_r = landmarks_xy[RIGHT_IRIS_CENTER]

    rx_l = _project_point_ratio(iris_l, landmarks_xy[LEFT_EYE_HORIZ[0]], landmarks_xy[LEFT_EYE_HORIZ[1]])
    rx_r = _project_point_ratio(iris_r, landmarks_xy[RIGHT_EYE_HORIZ[0]], landmarks_xy[RIGHT_EYE_HORIZ[1]])

    ry_l = _project_point_ratio(iris_l, landmarks_xy[LEFT_EYE_VERT[0]], landmarks_xy[LEFT_EYE_VERT[1]])
    ry_r = _project_point_ratio(iris_r, landmarks_xy[RIGHT_EYE_VERT[0]], landmarks_xy[RIGHT_EYE_VERT[1]])

    delta_gx = abs(((rx_l + rx_r) / 2.0) - 0.5)
    delta_gy = abs(((ry_l + ry_r) / 2.0) - 0.5)

    is_eye_open = ear_value >= cfg["ear_closed_threshold"]
    is_off = bool(
        is_eye_open
        and (delta_gx > cfg["gaze_x_dev_threshold"] or delta_gy > cfg["gaze_y_dev_threshold"])
    )
    return float(delta_gx), float(delta_gy), is_off


def compute_euler_angles_from_matrix(transformation_matrix: np.ndarray) -> Tuple[float, float, float]:
    """
    Chuyển đổi ma trận biến đổi 4x4 của MediaPipe sang 3 góc Euler (pitch, yaw, roll) đơn vị độ.
    Quy ước dấu đã kiểm chứng trên dữ liệu MediaPipe Face Landmarker:
    - pitch < 0: cúi / gục đầu xuống; pitch > 0: ngửa đầu lên
    - yaw: quay đầu trái/phải
    - roll: nghiêng đầu sang vai
    """
    mat = np.asarray(transformation_matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        return 0.0, 0.0, 0.0

    rot = mat[:3, :3].copy()
    for col in range(3):
        norm = np.linalg.norm(rot[:, col])
        if norm > EPSILON:
            rot[:, col] /= norm

    pitch_rad = math.atan2(rot[2, 1], rot[2, 2])
    yaw_rad = math.atan2(-rot[2, 0], math.sqrt(rot[2, 1] ** 2 + rot[2, 2] ** 2))
    roll_rad = math.atan2(rot[1, 0], rot[0, 0])

    pitch_deg = math.degrees(pitch_rad)
    yaw_deg = math.degrees(yaw_rad)
    roll_deg = math.degrees(roll_rad)

    if pitch_deg > 90.0:
        pitch_deg -= 180.0
    elif pitch_deg < -90.0:
        pitch_deg += 180.0

    # Đảo dấu theo hệ trục camera OpenGL của MediaPipe (+X phải, +Y lên, +Z ra ngoài):
    # Xoay thuận chiều quanh +X (atan2 > 0) là cúi đầu xuống -> đảo dấu để pitch < 0 = cúi/gục đầu, pitch > 0 = ngửa đầu.
    pitch_deg = -pitch_deg

    if roll_deg > 90.0:
        roll_deg -= 180.0
    elif roll_deg < -90.0:
        roll_deg += 180.0

    return float(pitch_deg), float(yaw_deg), float(roll_deg)


def extract_blendshapes(blendshapes_list: Optional[Sequence[Any]]) -> Tuple[float, float, float, float]:
    """
    Trích xuất 4 chỉ số biểu cảm từ danh sách Blendshapes của MediaPipe:
    (eye_blink_score, brow_down, brow_inner_up, mouth_frown).
    """
    if not blendshapes_list:
        return 0.0, 0.0, 0.0, 0.0

    scores: Dict[str, float] = {}
    for category in blendshapes_list:
        name = getattr(category, "category_name", None)
        score = getattr(category, "score", 0.0)
        if name is not None:
            scores[name] = float(score)

    eye_blink = (scores.get("eyeBlinkLeft", 0.0) + scores.get("eyeBlinkRight", 0.0)) / 2.0
    brow_down = (scores.get("browDownLeft", 0.0) + scores.get("browDownRight", 0.0)) / 2.0
    brow_inner_up = scores.get("browInnerUp", 0.0)
    mouth_frown = (scores.get("mouthFrownLeft", 0.0) + scores.get("mouthFrownRight", 0.0)) / 2.0

    return float(eye_blink), float(brow_down), float(brow_inner_up), float(mouth_frown)


def extract_frame_features(
    detection_result: Any,
    frame_width: int,
    frame_height: int,
    timestamp_sec: float,
    thresholds: Optional[Dict[str, float]] = None,
) -> FrameFeatures:
    """
    Nhận kết quả từ MediaPipe FaceLandmarker.detect_for_video() và rút trích FrameFeatures.
    Nếu khung hình không thấy khuôn mặt nào, trả về FrameFeatures(valid=False).
    """
    face_landmarks_list = getattr(detection_result, "face_landmarks", None)
    if not face_landmarks_list:
        return FrameFeatures(timestamp_sec=float(timestamp_sec), valid=False)

    face_lms = face_landmarks_list[0]
    landmarks_xy = np.array(
        [[lm.x * frame_width, lm.y * frame_height] for lm in face_lms],
        dtype=np.float64,
    )

    ear = compute_ear(landmarks_xy)
    mar = compute_mar(landmarks_xy)
    gaze_x_dev, gaze_y_dev, is_gaze_off = compute_gaze_deviation(landmarks_xy, ear, thresholds)

    pitch, yaw, roll = 0.0, 0.0, 0.0
    matrices = getattr(detection_result, "facial_transformation_matrixes", None)
    if matrices:
        pitch, yaw, roll = compute_euler_angles_from_matrix(matrices[0])

    eye_blink, brow_down, brow_inner_up, mouth_frown = 0.0, 0.0, 0.0, 0.0
    blendshapes = getattr(detection_result, "face_blendshapes", None)
    if blendshapes:
        eye_blink, brow_down, brow_inner_up, mouth_frown = extract_blendshapes(blendshapes[0])

    return FrameFeatures(
        timestamp_sec=float(timestamp_sec),
        valid=True,
        ear=ear,
        ear_raw=ear,
        mar=mar,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        gaze_x_dev=gaze_x_dev,
        gaze_y_dev=gaze_y_dev,
        is_gaze_off=is_gaze_off,
        eye_blink_score=eye_blink,
        brow_down=brow_down,
        brow_inner_up=brow_inner_up,
        mouth_frown=mouth_frown,
    )


# ==============================================================================
# 5. HIỆU CHUẨN CÁ NHÂN HÓA Ở TẦNG KHUNG HÌNH (ANATOMICAL vs SESSION POSE)
# ==============================================================================

def compute_ear_scale(ear_base: float, ref_ear: float = REF_EAR) -> float:
    """Tính hệ số nhân chuẩn hóa EAR: ref_ear / clip(ear_base, 0.12, 0.45)."""
    clipped_base = float(np.clip(ear_base, EAR_BASE_CLIP_MIN, EAR_BASE_CLIP_MAX))
    return float(ref_ear / clipped_base)


def apply_ear_calibration(
    frame: FrameFeatures,
    user_baseline: Optional[Union[UserBaseline, float]],
    ref_ear: float = REF_EAR,
    thresholds: Optional[Dict[str, float]] = None,
) -> FrameFeatures:
    """
    Hiệu chuẩn nhân tỷ lệ CHỈ CHO EAR (bất biến phiên quay, giữ nguyên góc đầu thô):
        ear_cal = ear_raw * (ref_ear / clip(ear_base, 0.12, 0.45))

    Đồng thời lưu giữ ear_raw để aggregate_window_features tính song song cột đối chứng thô.
    """
    if not frame.valid or user_baseline is None:
        return replace(frame)

    ear_base = user_baseline.ear if isinstance(user_baseline, UserBaseline) else float(user_baseline)
    cfg = thresholds or DEFAULT_THRESHOLDS

    raw_ear = frame.ear_raw if frame.ear_raw is not None else frame.ear
    scale = compute_ear_scale(ear_base, ref_ear=ref_ear)
    cal_ear = max(0.0, float(raw_ear) * scale)

    is_eye_open = cal_ear >= cfg["ear_closed_threshold"]
    cal_gaze_off = bool(
        is_eye_open
        and (
            frame.gaze_x_dev > cfg["gaze_x_dev_threshold"]
            or frame.gaze_y_dev > cfg["gaze_y_dev_threshold"]
        )
    )

    return replace(
        frame,
        ear=float(cal_ear),
        ear_raw=float(raw_ear),
        is_gaze_off=cal_gaze_off,
    )


def apply_session_pose_calibration(
    frame: FrameFeatures,
    user_baseline: Optional[UserBaseline],
) -> FrameFeatures:
    """
    Hiệu chuẩn góc đầu (pitch, yaw, roll) CHỈ DÀNH CHO TẦNG RULE HÌNH HỌC TRÊN WEBCAM APP
    (nơi bước Calibration phím 'C' và lúc học diễn ra trong cùng một phiên ngồi).
    TUYỆT ĐỐI KHÔNG dùng hàm này khi trích xuất dữ liệu ML xuyên video của UTA-RLDD.
    """
    if not frame.valid or user_baseline is None:
        return replace(frame)

    return replace(
        frame,
        pitch=float(frame.pitch - user_baseline.pitch),
        yaw=float(frame.yaw - user_baseline.yaw),
        roll=float(frame.roll - user_baseline.roll),
    )


# ==============================================================================
# 6. TỔNG HỢP CỬA SỔ TRƯỢT 10 GIÂY (FPS-AGNOSTIC WINDOW AGGREGATION)
# ==============================================================================

def _compute_time_weights(timestamps: np.ndarray) -> np.ndarray:
    """
    Tính khoảng thời gian đại diện (delta_t) cho mỗi frame hợp lệ.
    Chặn tối đa MAX_FRAME_DT_SEC (0.25s) để tránh cộng dồn thời gian mất dấu khuôn mặt.
    """
    n = len(timestamps)
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.array([1.0 / 30.0], dtype=np.float64)

    diffs = np.diff(timestamps)
    diffs = np.clip(diffs, 1e-4, MAX_FRAME_DT_SEC)
    first_dt = float(np.median(diffs))

    weights = np.empty(n, dtype=np.float64)
    weights[0] = first_dt
    weights[1:] = diffs
    return weights


def _analyze_eye_closures(
    valid_frames: Sequence[FrameFeatures],
    thresholds: Dict[str, float],
) -> Tuple[int, float]:
    """
    Phân tích chuỗi sự kiện đóng/mở mắt bằng máy trạng thái có trễ (Hysteresis):
    - Chớp mắt nhanh (blink_rate): chỉ đếm sự kiện đóng-mở hoàn chỉnh trong [0.05s, 0.40s].
    - Thời lượng nhắm mắt trung bình (avg_closure_duration_sec): tính trên mọi cơn nhắm >= 0.05s,
      kể cả nhắm kéo dài (> 0.40s) hoặc đang nhắm tới cuối cửa sổ, chặn trần tại 3.00s.
    """
    ear_close = thresholds["ear_closed_threshold"]
    ear_open = thresholds["ear_open_hysteresis"]
    blink_close = thresholds["eye_blink_blendshape_threshold"]
    blink_open = thresholds.get("eye_open_blendshape_hysteresis", 0.45)
    min_dur = thresholds["blink_min_duration_sec"]
    blink_max_dur = thresholds["blink_max_duration_sec"]
    closure_max_dur = thresholds.get("closure_max_duration_sec", 3.00)

    is_closed_state = False
    close_start_ts: Optional[float] = None
    blink_count = 0
    closure_durations: List[float] = []

    for idx, frame in enumerate(valid_frames):
        # Nếu có khoảng hở thời gian lớn (mất dấu mặt), chốt cơn nhắm trước đó (nếu hợp lệ) rồi reset
        if idx > 0 and (frame.timestamp_sec - valid_frames[idx - 1].timestamp_sec) > MAX_FRAME_DT_SEC:
            if is_closed_state and close_start_ts is not None:
                prev_dur = valid_frames[idx - 1].timestamp_sec - close_start_ts
                if prev_dur >= min_dur:
                    closure_durations.append(float(min(prev_dur, closure_max_dur)))
            is_closed_state = False
            close_start_ts = None

        cond_close = (frame.ear < ear_close) or (frame.eye_blink_score > blink_close)
        cond_open = (frame.ear >= ear_open) and (frame.eye_blink_score <= blink_open)

        if not is_closed_state:
            if cond_close:
                is_closed_state = True
                close_start_ts = frame.timestamp_sec
        else:
            if cond_open and close_start_ts is not None:
                duration = frame.timestamp_sec - close_start_ts
                if min_dur <= duration <= blink_max_dur:
                    blink_count += 1
                if duration >= min_dur:
                    closure_durations.append(float(min(duration, closure_max_dur)))
                is_closed_state = False
                close_start_ts = None

    # Nếu kết thúc cửa sổ mà mắt vẫn đang nhắm (microsleep / ngủ gục kéo dài)
    if is_closed_state and close_start_ts is not None and valid_frames:
        end_dur = valid_frames[-1].timestamp_sec - close_start_ts
        if end_dur >= min_dur:
            closure_durations.append(float(min(end_dur, closure_max_dur)))

    avg_closure_dur = float(np.mean(closure_durations)) if closure_durations else 0.0
    return blink_count, avg_closure_dur


def aggregate_window_features(
    frames: Sequence[FrameFeatures],
    window_size_sec: float = DEFAULT_WINDOW_SIZE_SEC,
    thresholds: Optional[Dict[str, float]] = None,
    expected_total_frames: Optional[int] = None,
    ear_base: Optional[float] = None,
) -> WindowFeatures:
    """
    Tổng hợp chuỗi FrameFeatures trong cửa sổ 10.0s thành 20 đặc trưng ML chuẩn
    cùng các cột đối chứng thô (ear_mean_raw, perclos_raw, pitch_mean_raw...).
    """
    cfg = thresholds or DEFAULT_THRESHOLDS
    total_count = expected_total_frames if expected_total_frames is not None else len(frames)
    resolved_ear_base = float(ear_base) if ear_base is not None else REF_EAR

    valid_frames = sorted(
        [f for f in frames if f.valid],
        key=lambda f: f.timestamp_sec,
    )

    if total_count <= 0 or not valid_frames:
        return WindowFeatures(valid_frame_ratio=0.0, ear_base=resolved_ear_base)

    valid_ratio = float(np.clip(len(valid_frames) / float(total_count), 0.0, 1.0))

    timestamps = np.array([f.timestamp_sec for f in valid_frames], dtype=np.float64)
    dt_weights = _compute_time_weights(timestamps)
    total_valid_time = float(np.sum(dt_weights))

    ears = np.array([f.ear for f in valid_frames], dtype=np.float64)
    ears_raw = np.array(
        [f.ear_raw if f.ear_raw is not None else f.ear for f in valid_frames],
        dtype=np.float64,
    )
    mars = np.array([f.mar for f in valid_frames], dtype=np.float64)
    pitches = np.array([f.pitch for f in valid_frames], dtype=np.float64)
    yaws = np.array([f.yaw for f in valid_frames], dtype=np.float64)
    rolls = np.array([f.roll for f in valid_frames], dtype=np.float64)
    blink_scores = np.array([f.eye_blink_score for f in valid_frames], dtype=np.float64)
    gaze_offs = np.array([1.0 if f.is_gaze_off else 0.0 for f in valid_frames], dtype=np.float64)
    brow_downs = np.array([f.brow_down for f in valid_frames], dtype=np.float64)
    brow_ups = np.array([f.brow_inner_up for f in valid_frames], dtype=np.float64)
    mouth_frowns = np.array([f.mouth_frown for f in valid_frames], dtype=np.float64)

    # PERCLOS (calibrated) & PERCLOS_raw (uncalibrated ablation) theo trọng số thời gian thực
    is_eye_closed = (ears < cfg["ear_closed_threshold"]) | (blink_scores > cfg["eye_blink_blendshape_threshold"])
    perclos = float(np.sum(dt_weights * is_eye_closed.astype(np.float64)) / (total_valid_time + EPSILON))

    is_eye_closed_raw = (ears_raw < cfg["ear_closed_threshold"]) | (blink_scores > cfg["eye_blink_blendshape_threshold"])
    perclos_raw = float(np.sum(dt_weights * is_eye_closed_raw.astype(np.float64)) / (total_valid_time + EPSILON))

    is_yawning = mars > cfg["mar_yawn_threshold"]
    yawn_ratio = float(np.sum(dt_weights * is_yawning.astype(np.float64)) / (total_valid_time + EPSILON))

    gaze_off_center_ratio = float(np.sum(dt_weights * gaze_offs) / (total_valid_time + EPSILON))

    n_blinks, avg_closure_dur = _analyze_eye_closures(valid_frames, cfg)
    blink_rate = float(n_blinks * (window_size_sec / (total_valid_time + EPSILON)))

    # Biên độ gục đầu nội tại cửa sổ: pitch âm khi cúi gục đầu -> dùng P5 thay cho min
    # để chống nhiễu 1-3 frame MediaPipe mà vẫn bắt trọn cú gục đầu thật (>= 0.5s)
    pitch_drop_max = float(max(0.0, np.median(pitches) - np.percentile(pitches, 5)))

    return WindowFeatures(
        valid_frame_ratio=valid_ratio,
        ear_mean=float(np.mean(ears)),
        ear_std=float(np.std(ears)),
        ear_min=float(np.min(ears)),
        ear_p10=float(np.percentile(ears, 10)),
        perclos=float(np.clip(perclos, 0.0, 1.0)),
        blink_rate=blink_rate,
        avg_closure_duration_sec=avg_closure_dur,
        eye_blink_mean=float(np.mean(blink_scores)),
        mar_mean=float(np.mean(mars)),
        mar_max=float(np.max(mars)),
        mar_p90=float(np.percentile(mars, 90)),
        yawn_ratio=float(np.clip(yawn_ratio, 0.0, 1.0)),
        pitch_std=float(np.std(pitches)),
        yaw_std=float(np.std(yaws)),
        roll_std=float(np.std(rolls)),
        pitch_drop_max=pitch_drop_max,
        gaze_off_center_ratio=float(np.clip(gaze_off_center_ratio, 0.0, 1.0)),
        brow_down_mean=float(np.mean(brow_downs)),
        brow_inner_up_mean=float(np.mean(brow_ups)),
        mouth_frown_mean=float(np.mean(mouth_frowns)),
        ear_base=resolved_ear_base,
        ear_mean_raw=float(np.mean(ears_raw)),
        perclos_raw=float(np.clip(perclos_raw, 0.0, 1.0)),
        pitch_mean_raw=float(np.mean(pitches)),
        yaw_mean_raw=float(np.mean(yaws)),
        roll_mean_raw=float(np.mean(rolls)),
    )


# ==============================================================================
# 7. QUY TẮC ÁNH XẠ 3 NHÃN MỤC TIÊU UTA-RLDD (V2 PURE 3-CLASS)
# ==============================================================================

def map_target_label(raw_label: Union[str, int, None]) -> Optional[int]:
    """
    Ánh xạ nhãn gốc từ UTA-RLDD sang đúng 3 lớp mục tiêu:
    - 0 (Focused_Alert):     "0", 0, "alert", "external_alert"
    - 1 (Low_Vigilant):      "5", 5, "low_vigilant", "low vigilant", "external_low_vigilant"
    - 2 (Drowsy_Disengaged): "10", 10, "drowsy", "external_drowsy"
    Trả về None nếu là nhãn lạ/không hợp lệ.
    """
    if raw_label is None:
        return None

    token = str(raw_label).strip().lower().replace("-", "_").replace(" ", "_")
    if token in {"0", "alert", "external_alert", "focused"}:
        return 0
    if token in {"5", "low_vigilant", "lowvigilant", "external_low_vigilant"}:
        return 1
    if token in {"10", "drowsy", "external_drowsy"}:
        return 2
    return None
