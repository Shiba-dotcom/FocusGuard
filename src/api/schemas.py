"""
Hop dong du lieu Pydantic v2 (Request / Response Schemas) cho FocusGuard V2 REST API.

Tat ca model deu dinh kem vi du thuc te tu tap UTA-RLDD de hien thi truc quan tren Swagger UI (/docs).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field

LABEL_MAP_EN: Dict[int, str] = {
    0: "Focused / Alert",
    1: "Low Vigilant",
    2: "Drowsy",
}

LABEL_MAP_VI: Dict[int, str] = {
    0: "Tập trung – Tỉnh táo",
    1: "Thiếu tập trung / Mệt mỏi sớm",
    2: "Buồn ngủ",
}

EXAMPLE_ALERT_FS08: Dict[str, float] = {
    "ear_mean": 0.2641,
    "ear_std": 0.0324,
    "ear_min": 0.1083,
    "ear_p10": 0.2222,
    "perclos": 0.0736,
    "blink_rate": 4.995,
    "avg_closure_duration_sec": 0.227,
    "eye_blink_mean": 0.1501,
}


class FS08Sample(BaseModel):
    """8 dac trung mat co so (FS-08) cua 1 cua so 10.0 giay (da hieu chuan ve REF_EAR=0.280)."""

    ear_mean: float = Field(..., ge=0.0, le=2.0, description="EAR trung bình sau hiệu chuẩn (REF_EAR=0.280)")
    ear_std: float = Field(..., ge=0.0, le=2.0, description="Độ lệch chuẩn EAR trong cửa sổ 10s")
    ear_min: float = Field(..., ge=0.0, le=2.0, description="Giá trị EAR nhỏ nhất trong cửa sổ 10s")
    ear_p10: float = Field(..., ge=0.0, le=2.0, description="Phân vị thứ 10 của EAR trong cửa sổ 10s")
    perclos: float = Field(..., ge=0.0, le=1.0, description="Tỷ lệ thời gian nhắm mắt (EAR < 0.21 hoặc blink > 0.55)")
    blink_rate: float = Field(..., ge=0.0, le=100.0, description="Tần suất chớp mắt nhanh [0.05s, 0.40s] trên mỗi 10s")
    avg_closure_duration_sec: float = Field(..., ge=0.0, le=10.0, description="Thời lượng nhắm mắt trung bình [0.05s, 3.00s] (giây)")
    eye_blink_mean: float = Field(..., ge=0.0, le=1.0, description="Điểm blendshape eyeBlink trung bình [0, 1]")

    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE_ALERT_FS08]})


class PredictSampleRequest(BaseModel):
    """Yeu cau du doan 1 mau FS-08 kem lich su nhan qua tuy chon (toi da 11 cua so qua khu)."""

    sample: FS08Sample = Field(..., description="Mẫu đặc trưng cửa sổ 10s hiện tại")
    history: List[FS08Sample] = Field(
        default_factory=list,
        max_length=11,
        description="Tối đa 11 cửa sổ quá khứ theo thứ tự cũ -> mới (cách nhau ~20s)",
    )
    model_version: Literal["v2b", "v2c"] = Field(
        default="v2b",
        description="Phiên bản model: 'v2b' (CatBoost 5-fold, mặc định) hoặc 'v2c' (Heterogeneous Blend + 1D-CNN NumPy)",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "sample": EXAMPLE_ALERT_FS08,
                    "history": [],
                    "model_version": "v2b",
                }
            ]
        }
    )


class ProbabilitiesOut(BaseModel):
    """Phan bo xac suat 3 trang thai sinh ly (tong xap xi 1.0)."""

    focused_alert: float = Field(..., ge=0.0, le=1.0)
    low_vigilant: float = Field(..., ge=0.0, le=1.0)
    drowsy: float = Field(..., ge=0.0, le=1.0)


class PredictSampleResponse(BaseModel):
    """Ket qua JSON tra ve tu POST /predict/sample."""

    predicted_class: int = Field(..., ge=0, le=2)
    label_name: str
    label_vi: str
    risk_score: float = Field(..., ge=0.0, le=2.0)
    probabilities: ProbabilitiesOut
    raw_probabilities: List[float]
    raw_risk_score: float
    thresholds: List[float]
    history_len: int
    is_warmed_up: bool
    latency_ms: float
    model_version: Literal["v2b", "v2c"]
    model_name: str


class PomodoroRequest(BaseModel):
    """Yeu cau khuyen nghi Pomodoro thich ung theo trang thai tinh tao hien tai."""

    risk_score: float = Field(..., ge=0.0, le=2.0, description="Điểm rủi ro buồn ngủ liên tục S trong [0.0, 2.0]")
    predicted_class: int = Field(..., ge=0, le=2, description="Nhãn phân lớp hiện tại (0: Focused, 1: Low Vigilant, 2: Drowsy)")
    elapsed_study_min: float = Field(..., ge=0.0, description="Số phút đã học trong phiên hiện tại")
    planned_work_min: float = Field(default=25.0, gt=0.0, le=180.0, description="Thời lượng phiên học dự kiến (phút)")
    rule_alert: bool = Field(default=False, description="Cờ cảnh báo cấp tính từ tầng Rule hình học (nhắm mắt lâu / gục đầu)")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "risk_score": 1.54,
                    "predicted_class": 2,
                    "elapsed_study_min": 14.0,
                    "planned_work_min": 25.0,
                    "rule_alert": True,
                }
            ]
        }
    )


class PomodoroResponse(BaseModel):
    """Khuyen nghi hanh dong Pomodoro thich ung tra ve cho Frontend."""

    action: Literal["CONTINUE", "MICRO_BREAK", "EARLY_BREAK"]
    recommended_break_min: float
    next_work_min: float
    remaining_work_min: float
    focus_state: Literal["FOCUSED", "LOW_VIGILANT", "DROWSY"]
    message: str


class PomodoroChimeRequest(BaseModel):
    """Yeu cau phat chuong bao hieu nghi ngoi / phien hoc moi."""

    kind: Literal["break_start", "work_start", "urgent_break"] = Field(
        default="break_start",
        description="Loại chuông: break_start (đến giờ nghỉ), work_start (phiên học mới), urgent_break (AI cảnh báo buồn ngủ)",
    )
    dry_run: bool = Field(default=False, description="True để kiểm thử API mà không phát âm thanh ra loa")


class PomodoroChimeResponse(BaseModel):
    """Ket qua kich hoat chuong bao Pomodoro."""

    played: bool
    kind: str


class FrameFlags(BaseModel):
    """Co canh bao hinh hoc tuc thoi tren 1 khung hinh tinh."""

    eyes_closed: bool
    yawning: bool
    head_down: bool
    looking_away: bool


class FrameAnalysisResponse(BaseModel):
    """Ket qua kiem tra hinh hoc tuc thoi 1 anh tinh tu POST /analyze/frame."""

    face_detected: bool
    ear_raw: float
    mar: float
    pitch: float
    yaw: float
    roll: float
    eye_blink_score: float
    gaze_x_dev: float
    gaze_y_dev: float
    flags: FrameFlags
    geometric_level: int = Field(..., ge=0, le=2)
    label_name: str
    label_vi: str
    image_size: List[int]
    latency_ms: float
    note: str


class VideoAnalysisResponse(BaseModel):
    """Bao cao phan tich chuoi thoi gian day du cho 1 video buoi hoc tu POST /predict/video."""

    model_version: Literal["v2b", "v2c"]
    model_name: str
    thresholds: List[float]
    video: Dict[str, Any]
    face_detected_ratio: float
    calibration: Dict[str, Any]
    summary: Dict[str, Any]
    timeline: List[Dict[str, Any]]
    rule_alerts: List[Dict[str, Any]]
    recommendation: PomodoroResponse
    latency_ms: float


class HealthResponse(BaseModel):
    """Trang thai suc khoe cua FastAPI Backend."""

    status: str
    models_loaded: List[str]
    face_landmarker_ready: bool
    schema_version: str
    uptime_sec: float


class WebcamStartRequest(BaseModel):
    """Yeu cau khoi dong luong Live Webcam MJPEG."""

    source: str = Field(default="0", description="Chỉ số webcam ('0', '1') hoặc đường dẫn video mô phỏng")
    model_version: Literal["v2b", "v2c"] = Field(default="v2b", description="Phiên bản model khởi chạy")
    mirror: bool | None = Field(default=None, description="Lật gương khung hình (None = tự bật cho webcam)")
    show_landmarks: bool = Field(default=True, description="Vẽ điểm mốc mắt, đồng tử và viền môi MediaPipe")
    muted: bool = Field(default=False, description="Tắt cảnh báo âm thanh khi khởi động")


class WebcamControlRequest(BaseModel):
    """Lenh dieu khien truc tiep phien Live Webcam dang chay."""

    action: Literal[
        "calibrate",
        "swap_model",
        "toggle_landmarks",
        "toggle_mute",
        "toggle_hud",
        "reset",
        "pomodoro_toggle",
        "pomodoro_reset",
    ]


class WebcamStatusResponse(BaseModel):
    """Trang thai thoi gian thuc cua phien Live Webcam."""

    running: bool
    source: str
    error: str | None = None
    fps: float
    frames_processed: int
    face_detected: bool
    model_version: Literal["v2b", "v2c"]
    model_name: str
    latency_ms: float
    calibration_state: str
    calibration_progress: float
    calibration_message: str = "DEFAULT"
    is_calibrated: bool
    ear_base: float
    show_landmarks: bool
    show_hud_overlay: bool = False
    muted: bool
    history_len: int
    history_maxlen: int
    next_anchor_sec: float = 0.0
    is_warmed_up: bool = False
    gatekeeper_passed: bool = False
    predicted_class: int
    ml_level: int
    rule_level: int
    label_name: str
    label_vi: str
    reason: str
    risk_score: float
    thresholds: List[float] = Field(default_factory=lambda: [0.67, 1.33])
    probabilities: ProbabilitiesOut
    ear: float
    ear_raw: float = 0.0
    mar: float
    pitch: float
    yaw: float
    roll: float
    eye_closed_sec: float = 0.0
    nod_sec: float = 0.0
    yawn_sec: float = 0.0
    away_sec: float = 0.0
    face_lost_sec: float = 0.0
    rule_alert: bool
