"""
Ung dung FastAPI chinh cho Project 1 — FocusGuard V2 REST API.

Khoi chay:
    uvicorn src.api.main:app --host 127.0.0.1 --port 8000
Tai lieu Swagger UI tu dong:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os

# Khoa don luong OpenMP/BLAS truoc moi import thu vien tinh toan de suy luan don luong cuc nhanh.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from contextlib import asynccontextmanager
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict, Literal
import uuid

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from src.api.live_webcam import LiveWebcamManager
from src.api.model_registry import build_models_catalog, build_samples, predict_seq
from src.api.schemas import (
    FrameAnalysisResponse,
    FrameFlags,
    HealthResponse,
    LABEL_MAP_EN,
    LABEL_MAP_VI,
    PomodoroChimeRequest,
    PomodoroChimeResponse,
    PomodoroRequest,
    PomodoroResponse,
    PredictSampleRequest,
    PredictSampleResponse,
    VideoAnalysisResponse,
    WebcamControlRequest,
    WebcamStartRequest,
    WebcamStatusResponse,
)
from src.api.video_pipeline import analyze_video
from src.app.audio_alert import play_pomodoro_chime_async
from src.app.model_loader import CausalTemporalModelEngine
from src.app.pomodoro import recommend_break
from src.app.webcam_app import ensure_face_landmarker_model, resize_max_side
from src.core.feature_extractor import DEFAULT_THRESHOLDS, SCHEMA_VERSION, extract_frame_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
V2B_DIR = MODELS_DIR / "models_v2b"
V2C_DIR = MODELS_DIR / "models_v2c"
FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
CLEAN_CSV_PATH = PROJECT_ROOT / "data" / "dataset_features_cleaned.csv"
HUD_VIDEOS_DIR = Path(tempfile.gettempdir()) / "focusguard_hud_videos"

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_VIDEO_BYTES = 100 * 1024 * 1024  # 100 MB
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
HUD_FILENAME_RE = re.compile(r"^[a-f0-9]{12}\.webm$")


def _prune_old_hud_videos(keep_latest: int = 5) -> None:
    if not HUD_VIDEOS_DIR.exists():
        return
    files = sorted(
        HUD_VIDEOS_DIR.glob("*.webm"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_p in files[keep_latest:]:
        try:
            old_p.unlink()
        except OSError:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Nap san models_v2b, models_v2c, face_landmarker.task, bo mau thuc te & LiveWebcamManager."""
    HUD_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    face_path = ensure_face_landmarker_model(FACE_MODEL_PATH)
    engines: Dict[str, CausalTemporalModelEngine] = {
        "v2b": CausalTemporalModelEngine(V2B_DIR),
        "v2c": CausalTemporalModelEngine(V2C_DIR),
    }
    app.state.engines = engines
    app.state.face_model_path = face_path
    app.state.models_catalog = build_models_catalog(engines)
    app.state.samples_payload = build_samples(engines["v2b"], CLEAN_CSV_PATH)
    app.state.live_webcam = LiveWebcamManager(engines=engines, face_model_path=face_path)
    app.state.start_time = time.perf_counter()
    yield
    app.state.live_webcam.stop()
    app.state.engines = {}


app = FastAPI(
    title="FocusGuard V2 API",
    description=(
        "REST API triển khai mô hình phát hiện mệt mỏi sớm & buồn ngủ thời gian thực "
        "(Clean-Slate Schema v2.0.0 — CatBoost `v2b` & Heterogeneous Ensemble `v2c`, 0 PyTorch) "
        "kèm **Live Webcam MJPEG Stream**, **Video HUD Renderer** và **Adaptive Pomodoro**."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["System"], summary="Chuyển hướng sang Swagger UI (/docs)")
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["System"], summary="Kiểm tra trạng thái hoạt động của API")
def get_health(request: Request) -> HealthResponse:
    engines: Dict[str, CausalTemporalModelEngine] = getattr(request.app.state, "engines", {})
    face_path: Path = getattr(request.app.state, "face_model_path", FACE_MODEL_PATH)
    t0: float = getattr(request.app.state, "start_time", time.perf_counter())
    return HealthResponse(
        status="ok",
        models_loaded=list(engines.keys()),
        face_landmarker_ready=bool(face_path.exists() and face_path.stat().st_size > 1_000_000),
        schema_version=SCHEMA_VERSION,
        uptime_sec=round(max(0.0, time.perf_counter() - t0), 2),
    )


@app.get("/models", tags=["System"], summary="Thông tin kiến trúc, siêu tham số và kết quả CV của v2b & v2c")
def get_models(request: Request) -> Dict[str, Any]:
    return request.app.state.models_catalog


@app.get("/samples", tags=["System"], summary="Lấy 3 mẫu thực tế từ UTA-RLDD kèm lịch sử 11 cửa sổ để demo")
def get_samples(request: Request) -> Dict[str, Any]:
    return request.app.state.samples_payload


@app.post(
    "/predict/sample",
    response_model=PredictSampleResponse,
    tags=["Prediction"],
    summary="Dự đoán trạng thái tỉnh táo từ mẫu đặc trưng FS-08 (Input: sample -> Output: JSON)",
)
def predict_sample(payload: PredictSampleRequest, request: Request) -> Dict[str, Any]:
    engines: Dict[str, CausalTemporalModelEngine] = request.app.state.engines
    engine = engines.get(payload.model_version)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy model_version={payload.model_version}")

    base_cols = engine.temporal_config["base_features"]
    all_windows = list(payload.history) + [payload.sample]
    seq_2d = np.array(
        [[float(getattr(win, col)) for col in base_cols] for win in all_windows],
        dtype=np.float64,
    )
    return predict_seq(engine, seq_2d)


@app.post(
    "/analyze/frame",
    response_model=FrameAnalysisResponse,
    tags=["Prediction"],
    summary="Kiểm tra hình học tức thời trên 1 ảnh tĩnh (Camera Snapshot / Upload ảnh)",
)
def analyze_frame(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw_bytes = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Dung lượng ảnh vượt quá giới hạn an toàn 10 MB.")
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File ảnh tải lên rỗng.")

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Dữ liệu tải lên không phải định dạng ảnh hợp lệ.")

    proc_bgr = resize_max_side(img_bgr, max_side=640)
    h, w = proc_bgr.shape[:2]
    img_rgb = np.ascontiguousarray(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    face_path: Path = request.app.state.face_model_path
    base_opts = mp_python.BaseOptions(
        model_asset_path=str(face_path),
        delegate=mp_python.BaseOptions.Delegate.CPU,
    )
    landmarker_opts = mp_vision.FaceLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    with mp_vision.FaceLandmarker.create_from_options(landmarker_opts) as landmarker:
        det = landmarker.detect(mp_img)

    feat = extract_frame_features(det, w, h, timestamp_sec=0.0)
    ear_val = float(feat.ear_raw if feat.ear_raw is not None else feat.ear)

    if feat.valid:
        eyes_closed = bool(
            ear_val < DEFAULT_THRESHOLDS["ear_closed_threshold"]
            or feat.eye_blink_score > DEFAULT_THRESHOLDS["eye_blink_blendshape_threshold"]
        )
        yawning = bool(feat.mar > DEFAULT_THRESHOLDS["mar_yawn_threshold"])
        head_down = bool(feat.pitch < -20.0)
        looking_away = bool(abs(feat.yaw) > 25.0 or feat.pitch > 20.0)
        if eyes_closed or head_down:
            geo_lvl = 2
        elif yawning or looking_away:
            geo_lvl = 1
        else:
            geo_lvl = 0
    else:
        eyes_closed = yawning = head_down = looking_away = False
        geo_lvl = 0

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "face_detected": bool(feat.valid),
        "ear_raw": round(ear_val, 4),
        "mar": round(float(feat.mar), 4),
        "pitch": round(float(feat.pitch), 2),
        "yaw": round(float(feat.yaw), 2),
        "roll": round(float(feat.roll), 2),
        "eye_blink_score": round(float(feat.eye_blink_score), 4),
        "gaze_x_dev": round(float(feat.gaze_x_dev), 4),
        "gaze_y_dev": round(float(feat.gaze_y_dev), 4),
        "flags": FrameFlags(
            eyes_closed=eyes_closed,
            yawning=yawning,
            head_down=head_down,
            looking_away=looking_away,
        ),
        "geometric_level": geo_lvl,
        "label_name": LABEL_MAP_EN[geo_lvl],
        "label_vi": LABEL_MAP_VI[geo_lvl],
        "image_size": [int(w), int(h)],
        "latency_ms": latency_ms,
        "note": "Kiểm tra hình học 1 khung hình – KHÔNG chạy model chuỗi 10s; góc đầu chưa hiệu chuẩn.",
    }


@app.post(
    "/predict/video",
    response_model=VideoAnalysisResponse,
    tags=["Prediction"],
    summary="Phân tích chuỗi thời gian cho file video buổi học (.mp4/.avi/...)",
)
def predict_video(
    request: Request,
    file: UploadFile = File(...),
    model_version: Literal["v2b", "v2c"] = Form("v2b"),
    max_seconds: float = Form(120.0, ge=5.0, le=300.0),
    target_fps: float = Form(15.0, ge=5.0, le=30.0),
    auto_calibrate: bool = Form(True),
    planned_work_min: float = Form(25.0, gt=0.0, le=180.0),
    render_hud_video: bool = Form(False),
) -> Dict[str, Any]:
    orig_name = file.filename or "uploaded_video.mp4"
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng file '{ext}' không được hỗ trợ. Chỉ chấp nhận: {sorted(ALLOWED_VIDEO_EXTS)}",
        )

    engines: Dict[str, CausalTemporalModelEngine] = request.app.state.engines
    engine = engines.get(model_version)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy model_version={model_version}")

    tmp_path: Path | None = None
    hud_out_path: Path | None = None
    video_id = uuid.uuid4().hex[:12]
    if render_hud_video:
        HUD_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        hud_out_path = HUD_VIDEOS_DIR / f"{video_id}.webm"

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_f:
            tmp_path = Path(tmp_f.name)
            total_written = 0
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > MAX_VIDEO_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Dung lượng video vượt quá giới hạn an toàn 100 MB.",
                    )
                tmp_f.write(chunk)

        if total_written == 0:
            raise HTTPException(status_code=400, detail="File video tải lên rỗng.")

        try:
            res = analyze_video(
                video_path=tmp_path,
                filename=orig_name,
                engine=engine,
                face_model_path=request.app.state.face_model_path,
                max_seconds=max_seconds,
                target_fps=target_fps,
                auto_calibrate=auto_calibrate,
                planned_work_min=planned_work_min,
                hud_output_path=hud_out_path,
            )
            if hud_out_path is not None and hud_out_path.exists() and hud_out_path.stat().st_size > 400:
                res["video"]["hud_video_url"] = f"/videos/hud/{video_id}.webm"
                _prune_old_hud_videos(keep_latest=5)
            else:
                res["video"]["hud_video_url"] = None
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@app.get(
    "/videos/hud/{video_name}",
    tags=["Prediction"],
    summary="Tải/phát trực tiếp file video đã phủ lớp HUD AI (WebM VP8)",
)
def get_rendered_hud_video(video_name: str) -> FileResponse:
    if not HUD_FILENAME_RE.match(video_name):
        raise HTTPException(status_code=400, detail="Tên file video HUD không hợp lệ.")
    target = HUD_VIDEOS_DIR / video_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file video HUD (hoặc đã hết hạn bộ nhớ đệm).")
    return FileResponse(path=str(target), media_type="video/webm", filename=video_name)


@app.post(
    "/pomodoro/recommend",
    response_model=PomodoroResponse,
    tags=["Pomodoro"],
    summary="Đề xuất lịch nghỉ Adaptive Pomodoro dựa trên mức độ tỉnh táo AI",
)
def pomodoro_recommend(payload: PomodoroRequest) -> Dict[str, Any]:
    return recommend_break(
        risk_score=payload.risk_score,
        predicted_class=payload.predicted_class,
        elapsed_study_min=payload.elapsed_study_min,
        planned_work_min=payload.planned_work_min,
        rule_alert=payload.rule_alert,
    )


@app.post(
    "/pomodoro/chime",
    response_model=PomodoroChimeResponse,
    tags=["Pomodoro"],
    summary="Phát chuông báo âm lượng lớn ra loa khi đến giờ nghỉ / bắt đầu phiên học mới",
)
def pomodoro_chime(payload: PomodoroChimeRequest) -> Dict[str, Any]:
    played = play_pomodoro_chime_async(kind=payload.kind, dry_run=payload.dry_run)
    return {"played": played, "kind": payload.kind}


# ==============================================================================
# LIVE WEBCAM STREAMING ENDPOINTS (PHUC VU TRUC TIEP TRINH DUYET WEB)
# ==============================================================================

@app.get(
    "/webcam/status",
    response_model=WebcamStatusResponse,
    tags=["Live Webcam"],
    summary="Trạng thái và kết quả dự đoán thời gian thực của phiên Live Webcam",
)
def webcam_status(request: Request) -> Dict[str, Any]:
    mgr: LiveWebcamManager = request.app.state.live_webcam
    return mgr.get_status()


@app.post(
    "/webcam/start",
    response_model=WebcamStatusResponse,
    tags=["Live Webcam"],
    summary="Bật luồng Live Webcam thời gian thực (30 FPS + HUD + Hybrid Engine)",
)
def webcam_start(payload: WebcamStartRequest, request: Request) -> Dict[str, Any]:
    mgr: LiveWebcamManager = request.app.state.live_webcam
    return mgr.start(
        source=payload.source,
        model_version=payload.model_version,
        mirror=payload.mirror,
        show_landmarks=payload.show_landmarks,
        muted=payload.muted,
    )


@app.post(
    "/webcam/stop",
    response_model=WebcamStatusResponse,
    tags=["Live Webcam"],
    summary="Tắt luồng Live Webcam và giải phóng thiết bị camera",
)
def webcam_stop(request: Request) -> Dict[str, Any]:
    mgr: LiveWebcamManager = request.app.state.live_webcam
    return mgr.stop()


@app.post(
    "/webcam/control",
    response_model=WebcamStatusResponse,
    tags=["Live Webcam"],
    summary="Điều khiển trực tiếp phiên Live Webcam (Hiệu chuẩn 3s, Đổi v2b/v2c, Landmarks, Chuông, Reset)",
)
def webcam_control(payload: WebcamControlRequest, request: Request) -> Dict[str, Any]:
    mgr: LiveWebcamManager = request.app.state.live_webcam
    return mgr.control(payload.action)


@app.get(
    "/webcam/stream",
    tags=["Live Webcam"],
    summary="Luồng hình ảnh MJPEG Live Webcam 30 FPS có vẽ sẵn HUD 4 vùng",
)
def webcam_stream(request: Request) -> StreamingResponse:
    mgr: LiveWebcamManager = request.app.state.live_webcam
    return StreamingResponse(
        mgr.mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )
