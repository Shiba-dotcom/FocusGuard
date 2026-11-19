"""
Module lõi trích xuất 18 đặc trưng hành vi học tập từ MediaPipe Face Landmarker.

Đặc điểm thiết kế (Self-Contained):
- Không import bất kỳ file nào khác trong dự án, chỉ dùng thư viện chuẩn + numpy/scipy/cv2/mediapipe.
- Có thể copy nguyên văn lên Kaggle/Colab (%%writefile feature_extractor.py) để đảm bảo
  logic trích xuất lúc huấn luyện (Cloud) và lúc chạy thật (Local) giống nhau 100%,
  triệt tiêu lỗi Train-Serve Skew.
- Mọi chỉ số thời gian đều chuẩn hóa theo giây thực tế (FPS-agnostic).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Hằng số rất nhỏ để chống lỗi chia cho 0 (ZeroDivisionError)
EPSILON: float = 1e-6

# Khoảng thời gian tối đa tính cho 1 frame liên tiếp (0.25 giây).
# Nếu camera mất dấu khuôn mặt quá lâu rồi thấy lại, ta chặn ngưỡng này
# để không cộng nhầm khoảng thời gian mất dấu đó vào thời gian nhắm mắt/ngáp.
MAX_FRAME_DT_SEC: float = 0.25

# ==============================================================================
# 1. HỢP ĐỒNG CỘT DỮ LIỆU & NGƯỠNG MẶC ĐỊNH (INTERFACE CONTRACT)
# ==============================================================================

METADATA_COLUMNS: List[str] = [
    "clip_id",
    "subject_id",
    "source_dataset",
    "window_index",
    "valid_frame_ratio",
]

# Thứ tự 18 đặc trưng CỐ ĐỊNH dùng chung giữa dataset_features.csv và Model Inference
FEATURE_COLUMNS: List[str] = [
    # Nhóm Mắt (5)
    "ear_mean",
    "ear_std",
    "ear_min",
    "perclos",
    "blink_rate",
    # Nhóm Miệng (3)
    "mar_mean",
    "mar_max",
    "yawn_ratio",
    # Nhóm Tư thế đầu & Ánh nhìn (7)
    "pitch_mean",
    "pitch_std",
    "yaw_mean",
    "yaw_std",
    "roll_mean",
    "roll_std",
    "gaze_off_center_ratio",
    # Nhóm Biểu cảm Blendshapes (3)
    "brow_down_mean",
    "brow_inner_up_mean",
    "mouth_frown_mean",
]

# Tổng cộng 24 cột trong dataset_features.csv
CSV_COLUMNS: List[str] = METADATA_COLUMNS + FEATURE_COLUMNS + ["label"]

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "ear_closed_threshold": 0.21,           # EAR dưới mức này coi như mắt đang nhắm
    "ear_open_hysteresis": 0.23,            # EAR phải vượt mức này mới tính là đã mở mắt lại
    "eye_blink_blendshape_threshold": 0.55, # Ngưỡng blendshape eyeBlink báo hiệu nhắm mắt
    "eye_open_blendshape_hysteresis": 0.45, # Ngưỡng blendshape để xác nhận mở mắt lại
    "blink_min_duration_sec": 0.05,         # Chớp mắt quá nhanh < 50ms là nhiễu
    "blink_max_duration_sec": 0.40,         # Nhắm lâu > 400ms là ngủ gật (không tính chớp mắt)
    "mar_yawn_threshold": 0.60,             # MAR trên mức này là đang há miệng ngáp
    "gaze_x_dev_threshold": 0.15,           # Độ lệch đồng tử ngang cho phép
    "gaze_y_dev_threshold": 0.18,           # Độ lệch đồng tử dọc cho phép
}

# Giá trị trung vị tham chiếu mặc định của người dùng tập trung (lớp 0 - Focused).
# Khi huấn luyện xong Phase 3, giá trị thực từ tập Train sẽ được lưu vào feature_metadata.json.
DEFAULT_FOCUSED_MEDIANS: Dict[str, float] = {
    "ear": 0.284,
    "pitch": 0.0,
    "yaw": 0.0,
    "roll": 0.0,
    "mar": 0.042,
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

# Chỉ số tâm đồng tử (Iris landmarks - chỉ có ở bản 478 điểm của MediaPipe Face Landmarker)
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
    """Lưu mốc cơ sở cá nhân (EAR, góc cúi/ngửa, góc xoay) thu thập lúc Calibration 3 giây."""

    ear: float
    pitch: float
    yaw: float

    @classmethod
    def from_frames(cls, frames: Sequence[FrameFeatures]) -> Optional["UserBaseline"]:
        """Tính trung vị (median) từ các frame hợp lệ để chống nhiễu chớp mắt thoáng qua."""
        valid_frames = [f for f in frames if f.valid]
        if not valid_frames:
            return None

        return cls(
            ear=float(np.median([f.ear for f in valid_frames])),
            pitch=float(np.median([f.pitch for f in valid_frames])),
            yaw=float(np.median([f.yaw for f in valid_frames])),
        )


@dataclass
class WindowFeatures:
    """Kết quả tổng hợp 18 đặc trưng + tỉ lệ khung hình hợp lệ cho 1 cửa sổ 5 giây."""

    valid_frame_ratio: float
    ear_mean: float = 0.0
    ear_std: float = 0.0
    ear_min: float = 0.0
    perclos: float = 0.0
    blink_rate: float = 0.0
    mar_mean: float = 0.0
    mar_max: float = 0.0
    yawn_ratio: float = 0.0
    pitch_mean: float = 0.0
    pitch_std: float = 0.0
    yaw_mean: float = 0.0
    yaw_std: float = 0.0
    roll_mean: float = 0.0
    roll_std: float = 0.0
    gaze_off_center_ratio: float = 0.0
    brow_down_mean: float = 0.0
    brow_inner_up_mean: float = 0.0
    mouth_frown_mean: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Chuyển đổi sang dictionary theo đúng tên chuẩn."""
        return asdict(self)

    def to_vector(self) -> np.ndarray:
        """Trả về vector numpy 18 phần tử đúng thứ tự FEATURE_COLUMNS để đưa vào Model."""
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
    """Tính MAR (độ mở miệng) từ 8 điểm viền môi trong."""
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

    # Nếu không có đủ 478 điểm (một số model cũ chỉ có 468 điểm) thì trả về mặc định nhìn thẳng
    if landmarks_xy.shape[0] <= RIGHT_IRIS_CENTER:
        return 0.0, 0.0, False

    iris_l = landmarks_xy[LEFT_IRIS_CENTER]
    iris_r = landmarks_xy[RIGHT_IRIS_CENTER]

    # Tỉ lệ theo trục ngang (0 = khóe ngoài, 0.5 = chính giữa, 1 = khóe trong)
    rx_l = _project_point_ratio(iris_l, landmarks_xy[LEFT_EYE_HORIZ[0]], landmarks_xy[LEFT_EYE_HORIZ[1]])
    rx_r = _project_point_ratio(iris_r, landmarks_xy[RIGHT_EYE_HORIZ[0]], landmarks_xy[RIGHT_EYE_HORIZ[1]])

    # Tỉ lệ theo trục dọc (0 = mí trên, 0.5 = chính giữa, 1 = mí dưới)
    ry_l = _project_point_ratio(iris_l, landmarks_xy[LEFT_EYE_VERT[0]], landmarks_xy[LEFT_EYE_VERT[1]])
    ry_r = _project_point_ratio(iris_r, landmarks_xy[RIGHT_EYE_VERT[0]], landmarks_xy[RIGHT_EYE_VERT[1]])

    delta_gx = abs(((rx_l + rx_r) / 2.0) - 0.5)
    delta_gy = abs(((ry_l + ry_r) / 2.0) - 0.5)

    # Chỉ bắt lỗi liếc mắt khi mắt đang mở (khi nhắm mắt vị trí đồng tử bị nhiễu)
    is_eye_open = ear_value >= cfg["ear_closed_threshold"]
    is_off = bool(
        is_eye_open
        and (delta_gx > cfg["gaze_x_dev_threshold"] or delta_gy > cfg["gaze_y_dev_threshold"])
    )
    return float(delta_gx), float(delta_gy), is_off


def compute_euler_angles_from_matrix(transformation_matrix: np.ndarray) -> Tuple[float, float, float]:
    """
    Chuyển đổi ma trận biến đổi 4x4 của MediaPipe sang 3 góc Euler (pitch, yaw, roll) đơn vị độ.
    - pitch: gập/ngửa đầu (cúi xuống bàn hay ngửa ra sau)
    - yaw: quay đầu trái/phải
    - roll: nghiêng đầu sang vai (chống cằm)
    """
    mat = np.asarray(transformation_matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        return 0.0, 0.0, 0.0

    # Lấy khối xoay 3x3 và chuẩn hóa từng cột để loại bỏ hệ số tỉ lệ (scale)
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

    # Chuẩn hóa điểm nhảy +-180 độ về quanh 0 độ cho tư thế nhìn thẳng tự nhiên
    if pitch_deg > 90.0:
        pitch_deg -= 180.0
    elif pitch_deg < -90.0:
        pitch_deg += 180.0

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

    # Lấy khuôn mặt chính đầu tiên (num_faces=1)
    face_lms = face_landmarks_list[0]
    landmarks_xy = np.array(
        [[lm.x * frame_width, lm.y * frame_height] for lm in face_lms],
        dtype=np.float64,
    )

    ear = compute_ear(landmarks_xy)
    mar = compute_mar(landmarks_xy)
    gaze_x_dev, gaze_y_dev, is_gaze_off = compute_gaze_deviation(landmarks_xy, ear, thresholds)

    # Góc tư thế đầu từ ma trận xoay 4x4
    pitch, yaw, roll = 0.0, 0.0, 0.0
    matrices = getattr(detection_result, "facial_transformation_matrixes", None)
    if matrices:
        pitch, yaw, roll = compute_euler_angles_from_matrix(matrices[0])

    # Biểu cảm khuôn mặt từ Blendshapes
    eye_blink, brow_down, brow_inner_up, mouth_frown = 0.0, 0.0, 0.0, 0.0
    blendshapes = getattr(detection_result, "face_blendshapes", None)
    if blendshapes:
        eye_blink, brow_down, brow_inner_up, mouth_frown = extract_blendshapes(blendshapes[0])

    return FrameFeatures(
        timestamp_sec=float(timestamp_sec),
        valid=True,
        ear=ear,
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
# 5. HIỆU CHUẨN CÁ NHÂN HÓA Ở TẦNG KHUNG HÌNH (FRAME-LEVEL CALIBRATION)
# ==============================================================================

def apply_frame_calibration(
    frame: FrameFeatures,
    user_baseline: Optional[UserBaseline],
    train_reference: Optional[Dict[str, float]] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> FrameFeatures:
    """
    Dịch chuyển phân phối của từng người dùng về cùng mặt bằng chuẩn với tập Train.
    Công thức: calibrated = raw - user_baseline + train_focused_median.

    Thực hiện ở tầng từng khung hình (trước khi gộp cửa sổ 5 giây) giúp các ngưỡng
    cố định như PERCLOS (EAR < 0.21) hoạt động chính xác với cả người mắt to lẫn mắt nhỏ.
    """
    if not frame.valid or user_baseline is None:
        return replace(frame)

    ref = train_reference or DEFAULT_FOCUSED_MEDIANS
    cfg = thresholds or DEFAULT_THRESHOLDS

    cal_ear = max(0.0, frame.ear - user_baseline.ear + float(ref.get("ear", DEFAULT_FOCUSED_MEDIANS["ear"])))
    cal_pitch = frame.pitch - user_baseline.pitch + float(ref.get("pitch", DEFAULT_FOCUSED_MEDIANS["pitch"]))
    cal_yaw = frame.yaw - user_baseline.yaw + float(ref.get("yaw", DEFAULT_FOCUSED_MEDIANS["yaw"]))

    # Cập nhật lại cờ lệch ánh nhìn dựa trên EAR đã hiệu chuẩn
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
        pitch=float(cal_pitch),
        yaw=float(cal_yaw),
        is_gaze_off=cal_gaze_off,
    )


# ==============================================================================
# 6. TỔNG HỢP CỬA SỔ TRƯỢT 5 GIÂY (FPS-AGNOSTIC WINDOW AGGREGATION)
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
    # Bảo đảm không âm và chặn ngưỡng trên MAX_FRAME_DT_SEC
    diffs = np.clip(diffs, 1e-4, MAX_FRAME_DT_SEC)
    first_dt = float(np.median(diffs))

    weights = np.empty(n, dtype=np.float64)
    weights[0] = first_dt
    weights[1:] = diffs
    return weights


def _count_blinks_hysteresis(
    valid_frames: Sequence[FrameFeatures],
    thresholds: Dict[str, float],
) -> int:
    """
    Đếm số lần chớp mắt hợp lệ bằng máy trạng thái có trễ (Hysteresis).
    - Đóng mắt: EAR < 0.21 hoặc eye_blink_score > 0.55
    - Mở lại:   EAR >= 0.23 và eye_blink_score <= 0.45
    Chỉ tính là 1 lần chớp mắt nếu thời gian đóng nằm trong [0.05s, 0.40s].
    """
    ear_close = thresholds["ear_closed_threshold"]
    ear_open = thresholds["ear_open_hysteresis"]
    blink_close = thresholds["eye_blink_blendshape_threshold"]
    blink_open = thresholds.get("eye_open_blendshape_hysteresis", 0.45)
    min_dur = thresholds["blink_min_duration_sec"]
    max_dur = thresholds["blink_max_duration_sec"]

    is_closed_state = False
    close_start_ts: Optional[float] = None
    blink_count = 0

    for idx, frame in enumerate(valid_frames):
        # Nếu có khoảng hở thời gian lớn (mất dấu mặt), reset máy trạng thái để tránh đếm nhầm
        if idx > 0 and (frame.timestamp_sec - valid_frames[idx - 1].timestamp_sec) > MAX_FRAME_DT_SEC:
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
                if min_dur <= duration <= max_dur:
                    blink_count += 1
                is_closed_state = False
                close_start_ts = None

    return blink_count


def aggregate_window_features(
    frames: Sequence[FrameFeatures],
    window_size_sec: float = 5.0,
    thresholds: Optional[Dict[str, float]] = None,
    expected_total_frames: Optional[int] = None,
) -> WindowFeatures:
    """
    Tổng hợp chuỗi FrameFeatures trong cửa sổ trượt thành đúng 18 đặc trưng chuẩn.
    Hoàn toàn độc lập với FPS nhờ dùng trọng số thời gian thực tế (timestamps).
    """
    cfg = thresholds or DEFAULT_THRESHOLDS
    total_count = expected_total_frames if expected_total_frames is not None else len(frames)

    valid_frames = sorted(
        [f for f in frames if f.valid],
        key=lambda f: f.timestamp_sec,
    )

    if total_count <= 0 or not valid_frames:
        return WindowFeatures(valid_frame_ratio=0.0)

    valid_ratio = float(np.clip(len(valid_frames) / float(total_count), 0.0, 1.0))

    timestamps = np.array([f.timestamp_sec for f in valid_frames], dtype=np.float64)
    dt_weights = _compute_time_weights(timestamps)
    total_valid_time = float(np.sum(dt_weights))

    ears = np.array([f.ear for f in valid_frames], dtype=np.float64)
    mars = np.array([f.mar for f in valid_frames], dtype=np.float64)
    pitches = np.array([f.pitch for f in valid_frames], dtype=np.float64)
    yaws = np.array([f.yaw for f in valid_frames], dtype=np.float64)
    rolls = np.array([f.roll for f in valid_frames], dtype=np.float64)
    blink_scores = np.array([f.eye_blink_score for f in valid_frames], dtype=np.float64)
    gaze_offs = np.array([1.0 if f.is_gaze_off else 0.0 for f in valid_frames], dtype=np.float64)
    brow_downs = np.array([f.brow_down for f in valid_frames], dtype=np.float64)
    brow_ups = np.array([f.brow_inner_up for f in valid_frames], dtype=np.float64)
    mouth_frowns = np.array([f.mouth_frown for f in valid_frames], dtype=np.float64)

    # Tính các tỉ lệ theo trọng số thời gian thực (FPS-agnostic)
    is_eye_closed = (ears < cfg["ear_closed_threshold"]) | (blink_scores > cfg["eye_blink_blendshape_threshold"])
    perclos = float(np.sum(dt_weights * is_eye_closed.astype(np.float64)) / (total_valid_time + EPSILON))

    is_yawning = mars > cfg["mar_yawn_threshold"]
    yawn_ratio = float(np.sum(dt_weights * is_yawning.astype(np.float64)) / (total_valid_time + EPSILON))

    gaze_off_center_ratio = float(np.sum(dt_weights * gaze_offs) / (total_valid_time + EPSILON))

    # Tần suất chớp mắt chuẩn hóa về thang đo window_size_sec (5.0 giây)
    n_blinks = _count_blinks_hysteresis(valid_frames, cfg)
    blink_rate = float(n_blinks * (window_size_sec / (total_valid_time + EPSILON)))

    result = WindowFeatures(
        valid_frame_ratio=valid_ratio,
        ear_mean=float(np.mean(ears)),
        ear_std=float(np.std(ears)),
        ear_min=float(np.min(ears)),
        perclos=float(np.clip(perclos, 0.0, 1.0)),
        blink_rate=blink_rate,
        mar_mean=float(np.mean(mars)),
        mar_max=float(np.max(mars)),
        yawn_ratio=float(np.clip(yawn_ratio, 0.0, 1.0)),
        pitch_mean=float(np.mean(pitches)),
        pitch_std=float(np.std(pitches)),
        yaw_mean=float(np.mean(yaws)),
        yaw_std=float(np.std(yaws)),
        roll_mean=float(np.mean(rolls)),
        roll_std=float(np.std(rolls)),
        gaze_off_center_ratio=float(np.clip(gaze_off_center_ratio, 0.0, 1.0)),
        brow_down_mean=float(np.mean(brow_downs)),
        brow_inner_up_mean=float(np.mean(brow_ups)),
        mouth_frown_mean=float(np.mean(mouth_frowns)),
    )
    return result


# ==============================================================================
# 7. QUY TẮC ÁNH XẠ 3 NHÃN MỤC TIÊU (DÙNG CHUNG CHO PHASE 2)
# ==============================================================================

def map_target_label(
    source_type: str,
    engagement: Optional[int] = None,
    boredom: Optional[int] = None,
) -> Optional[int]:
    """
    Ánh xạ nhãn gốc từ DAiSEE hoặc tập Drowsiness ngoài về đúng 3 lớp theo thứ tự ưu tiên:
    - 2 (Drowsy_Disengaged): EXTERNAL_DROWSY hoặc DAiSEE Engagement == 0
    - 1 (Bored_Distracted):  DAiSEE Boredom >= 2 hoặc Engagement == 1
    - 0 (Focused):           EXTERNAL_ALERT hoặc DAiSEE (Engagement >= 2 và Boredom <= 1)
    Trả về None nếu là mẫu ngoại lệ cần loại bỏ.
    """
    if source_type == "EXTERNAL_DROWSY" or (
        source_type == "DAISEE" and engagement is not None and engagement == 0
    ):
        return 2
    elif (
        source_type == "DAISEE"
        and ((boredom is not None and boredom >= 2) or (engagement is not None and engagement == 1))
    ):
        return 1
    elif source_type == "EXTERNAL_ALERT" or (
        source_type == "DAISEE"
        and engagement is not None
        and boredom is not None
        and engagement >= 2
        and boredom <= 1
    ):
        return 0
    else:
        return None

