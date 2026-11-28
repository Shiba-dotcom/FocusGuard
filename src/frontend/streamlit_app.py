"""
Project 2 — FocusGuard Study Companion (Streamlit Frontend + Live Webcam + Adaptive Pomodoro).

Giao dien toi gian (Minimalist SaaS / Hugging Face Space), giao tiep 100% qua HTTP REST API
toi Project 1 (FastAPI):
- Sidebar: Dong ho Adaptive Pomodoro (@st.fragment(run_every="1s")) + trang thai ket noi API,
  chon mo hinh mac dinh, lien ket Swagger UI (/docs) va bang thong so mo hinh.
- Tab 1 (Giam sat truc tiep): Live Webcam 30 FPS + bang dieu khien card ben phai & chi so Risk.
- Tab 2 (Phan tich video): Xem video goc + video phu lop HUD AI + bieu do Risk Score & canh bao Rule.
- Tab 3 (Kiem thu API): Sample Playground (Input mau FS-08 -> Output trang thai, xac suat & Raw JSON).
"""

from __future__ import annotations

import base64
import html
import io
import math
import os
import struct
import time
from typing import Any, Dict, List, Optional, Tuple
import wave

import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="FocusGuard",
    layout="wide",
    initial_sidebar_state="expanded",
)

MINIMAL_CSS = """
<style>
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 1.5rem !important;
}
header[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stDeployButton"],
[data-testid="stToolbarActions"],
#MainMenu,
footer {
    display: none !important;
}
[data-testid="stSidebarUserContent"] {
    padding-top: 1.0rem !important;
}
.fg-hr-compact {
    border: none;
    border-top: 1px solid #E2E8F0;
    margin: 0.55rem 0;
}
.fg-stat-strip {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 0.4rem 0 0.2rem 0;
}
.fg-stat-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 8px 10px;
    text-align: center;
}
.fg-stat-label {
    font-size: 0.74rem;
    color: #64748B;
    line-height: 1.25;
}
.fg-stat-val {
    font-size: 1.2rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.3;
    font-variant-numeric: tabular-nums;
}
.fg-clock-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px 12px 10px 12px;
    text-align: center;
    margin: 0.35rem 0 0.5rem 0;
}
.fg-clock-card-break {
    background: linear-gradient(135deg, #F0FDFA 0%, #EFF6FF 100%);
    border-color: #99F6E4;
}
.fg-phase-row {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 8px;
    margin-bottom: 2px;
}
.fg-phase-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}
.fg-state-pill {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
}
.fg-pomo-clock {
    font-size: 2.75rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-align: center;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: #0F172A;
    line-height: 1.15;
    margin: 2px 0 4px 0;
}
@keyframes fgPulse {
    0% { transform: scale(0.95); opacity: 0.95; }
    50% { transform: scale(1.22); opacity: 0.55; }
    100% { transform: scale(0.95); opacity: 0.95; }
}
.fg-break-banner {
    width: 100%;
    box-sizing: border-box;
    border-radius: 10px;
    padding: 10px 12px;
    border: 1px solid #E2E8F0;
    border-left-width: 4px;
    margin: 0.45rem 0 0.2rem 0;
}
.fg-break-head {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 3px;
}
.fg-pulse-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
    animation: fgPulse 1.6s ease-in-out infinite;
}
.fg-break-title {
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0.03em;
}
.fg-break-sub {
    font-size: 0.8rem;
    line-height: 1.4;
    color: #334155;
    margin: 0;
}
.fg-ai-card {
    width: 100%;
    box-sizing: border-box;
    border-radius: 10px;
    padding: 11px 13px;
    border: 1px solid transparent;
    margin-bottom: 0.45rem;
}
.fg-ai-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 6px;
}
.fg-ai-badge {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    padding: 2px 7px;
    border-radius: 999px;
}
.fg-ai-source {
    font-size: 0.72rem;
    color: #475569;
    text-align: right;
}
.fg-ai-msg {
    font-size: 0.85rem;
    line-height: 1.45;
    color: #0F172A;
    margin: 0;
}
.fg-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.2;
}
.fg-subtitle {
    font-size: 0.92rem;
    color: #475569;
    margin: 0.25rem 0 0.75rem 0;
}
.fg-video-frame {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
    background: #0F172A;
}
.fg-video-frame img {
    width: 100%;
    display: block;
}
.fg-video-placeholder {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 5.5rem 1.5rem;
    text-align: center;
    color: #475569;
    font-size: 0.95rem;
}
.fg-status-card {
    padding: 14px 16px;
    border-radius: 10px;
    margin-bottom: 10px;
}
.fg-dot-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.9rem;
    font-weight: 600;
    color: #0F172A;
    margin-bottom: 0.4rem;
}
.fg-dot-online {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background-color: #16A34A;
    display: inline-block;
}
.fg-dot-offline {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background-color: #DC2626;
    display: inline-block;
}
</style>
"""
st.markdown(MINIMAL_CSS, unsafe_allow_html=True)

DEFAULT_API_URL = os.environ.get("FOCUSGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")

FALLBACK_BASE_FEATURES: List[str] = [
    "ear_mean",
    "ear_std",
    "ear_min",
    "ear_p10",
    "perclos",
    "blink_rate",
    "avg_closure_duration_sec",
    "eye_blink_mean",
]

FEATURE_LABELS: Dict[str, str] = {
    "ear_mean": "ear_mean — Độ mở mắt trung bình (đã hiệu chuẩn)",
    "ear_std": "ear_std — Độ lệch chuẩn EAR (10s)",
    "ear_min": "ear_min — Độ mở mắt cực tiểu (10s)",
    "ear_p10": "ear_p10 — Phân vị 10% của EAR (10s)",
    "perclos": "perclos — Tỷ lệ thời gian mắt nhắm [0..1]",
    "blink_rate": "blink_rate — Tần suất chớp mắt nhanh (/10s)",
    "avg_closure_duration_sec": "avg_closure_duration_sec — Thời lượng nhắm mắt TB (giây)",
    "eye_blink_mean": "eye_blink_mean — Blendshape eyeBlink TB [0..1]",
}

FALLBACK_RANGES: Dict[str, Dict[str, float]] = {
    "ear_mean": {"min": 0.05, "max": 0.50, "median": 0.2641},
    "ear_std": {"min": 0.00, "max": 0.20, "median": 0.0324},
    "ear_min": {"min": 0.00, "max": 0.45, "median": 0.1083},
    "ear_p10": {"min": 0.02, "max": 0.45, "median": 0.2222},
    "perclos": {"min": 0.00, "max": 1.00, "median": 0.0736},
    "blink_rate": {"min": 0.00, "max": 25.0, "median": 4.9950},
    "avg_closure_duration_sec": {"min": 0.00, "max": 3.00, "median": 0.2270},
    "eye_blink_mean": {"min": 0.00, "max": 1.00, "median": 0.1501},
}

POMODORO_PRESETS: Dict[str, Tuple[float, float]] = {
    "Demo nhanh (2p học / 30s nghỉ)": (120.0, 30.0),
    "Chuẩn (25p học / 5p nghỉ)": (1500.0, 300.0),
    "Học sâu (50p học / 10p nghỉ)": (3000.0, 600.0),
}

CLASS_COLORS: Dict[int, str] = {
    0: "#15803D",
    1: "#D97706",
    2: "#DC2626",
}

CLASS_TEXT_COLORS: Dict[int, str] = {
    0: "#FFFFFF",
    1: "#FFFFFF",
    2: "#FFFFFF",
}


# ==============================================================================
# 1. TIEN ICH GOI HTTP REST API AN TOAN (KHONG CRASH KHI SERVER TAT)
# ==============================================================================

def api_get(base_url: str, path: str, timeout: Tuple[float, float] = (1.5, 8.0)) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            return None, f"API trả về mã lỗi HTTP {resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, (
            f"Không kết nối được FastAPI Backend tại `{base_url}` ({exc.__class__.__name__}). "
            "Hãy chạy lệnh: `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`"
        )


def api_get_bytes(base_url: str, path: str, timeout: Tuple[float, float] = (2.0, 30.0)) -> Optional[bytes]:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200 and resp.content:
            return resp.content
    except requests.RequestException:
        pass
    return None


def api_post_json(
    base_url: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: Tuple[float, float] = (2.0, 10.0),
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        resp = requests.post(url, json=payload if payload is not None else {}, timeout=timeout)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            return None, f"API trả về mã lỗi HTTP {resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, (
            f"Không kết nối được FastAPI Backend tại `{base_url}` ({exc.__class__.__name__}). "
            "Hãy kiểm tra server `uvicorn` đã bật chưa."
        )


def api_post_multipart(
    base_url: str,
    path: str,
    files: Dict[str, Any],
    data: Optional[Dict[str, Any]] = None,
    timeout: Tuple[float, float] = (5.0, 600.0),
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        resp = requests.post(url, files=files, data=data or {}, timeout=timeout)
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            return None, f"API trả về mã lỗi HTTP {resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, (
            f"Không gửi được dữ liệu tới `{base_url}` ({exc.__class__.__name__}). "
            "Hãy kiểm tra server `uvicorn` đã bật chưa."
        )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_samples(base_url: str) -> Dict[str, Any]:
    data, err = api_get(base_url, "/samples", timeout=(1.5, 8.0))
    if err or data is None:
        raise RuntimeError(err or "Empty /samples")
    return data


@st.cache_data(ttl=300, show_spinner=False)
def _cached_models(base_url: str) -> Dict[str, Any]:
    data, err = api_get(base_url, "/models", timeout=(1.5, 8.0))
    if err or data is None:
        raise RuntimeError(err or "Empty /models")
    return data


def load_samples_safe(base_url: str) -> Optional[Dict[str, Any]]:
    try:
        return _cached_samples(base_url)
    except Exception:
        return None


def load_models_safe(base_url: str) -> Optional[Dict[str, Any]]:
    try:
        return _cached_models(base_url)
    except Exception:
        return None


# ==============================================================================
# 2. QUAN LY SESSION STATE & CALLBACK DIEU KHIEN
# ==============================================================================

def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "api_base_url": DEFAULT_API_URL,
        "default_model_ver": "v2b",
        "pred_seq_id": 0,
        "last_prediction": None,
        "selected_sample_key": None,
        "selected_sample_note": "",
        "selected_sample_history": [],
        "tab_api_result": None,
        "tab_video_result": None,
        "tab_video_orig_bytes": None,
        "tab_video_hud_bytes": None,
        # Trang thai Live Webcam MJPEG
        "webcam_live_active": False,
        "webcam_stream_nonce": 1,
        "webcam_status_snap": None,
        "webcam_last_sig": None,
        "live_cam_idx": "0",
        "live_cam_model": "v2b",
        "live_toggle_landmarks": True,
        "live_toggle_sound": True,
        "live_toggle_hud": False,
        # Trang thai dong ho Pomodoro
        "pomo_preset": "Chuẩn (25p học / 5p nghỉ)",
        "pomo_preset_prev": "Chuẩn (25p học / 5p nghỉ)",
        "pomo_phase": "work",
        "pomo_running": False,
        "pomo_acc_sec": 0.0,
        "pomo_start_ts": None,
        "pomo_completed": 0,
        "pomo_breaks": 0,
        "pomo_ai_breaks": 0,
        "pomo_break_source": "timer",
        "pomo_work_resumed_ts": 0.0,
        "pomo_break_override_sec": None,
        "pomo_rec_cache_key": None,
        "pomo_rec_cached": None,
        "pomo_chime_nonce": 0,
        "pending_chime": None,
        "last_chime_rec_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def record_last_prediction(
    source: str,
    predicted_class: int,
    risk_score: float,
    rule_alert: bool,
    label: str,
    reason: str = "",
) -> None:
    st.session_state["pred_seq_id"] = int(st.session_state.get("pred_seq_id", 0)) + 1
    st.session_state["last_prediction"] = {
        "id": st.session_state["pred_seq_id"],
        "source": source,
        "predicted_class": int(predicted_class),
        "risk_score": float(risk_score),
        "rule_alert": bool(rule_alert),
        "label": str(label),
        "reason": str(reason),
    }


def apply_sample_callback(
    sample_key: str,
    samples_map: Dict[str, Any],
    ranges_map: Dict[str, Dict[str, float]],
) -> None:
    """Callback gan gia tri 8 dac trung vao session_state TRUOC khi slider duoc render."""
    entry = samples_map.get(sample_key)
    if not entry:
        return
    sample_vals = entry.get("sample", {})
    for col, val in sample_vals.items():
        r_info = ranges_map.get(col, FALLBACK_RANGES.get(col, {"min": 0.0, "max": 10.0}))
        clamped = min(float(r_info["max"]), max(float(r_info["min"]), float(val)))
        st.session_state[f"feat_{col}"] = round(clamped, 4)
    st.session_state["selected_sample_key"] = sample_key
    st.session_state["selected_sample_note"] = str(entry.get("selection_note", ""))
    st.session_state["selected_sample_history"] = list(entry.get("history", []))


def on_default_model_change() -> None:
    sel = str(st.session_state.get("default_model_ver", "v2b"))
    st.session_state["live_cam_model"] = sel
    st.session_state["model_ver_tab_video"] = sel
    st.session_state["model_ver_tab_api"] = sel


def _send_live_control(action: str) -> None:
    if not st.session_state.get("webcam_live_active"):
        return
    api_base = str(st.session_state["api_base_url"])
    res_c, _ = api_post_json(api_base, "/webcam/control", {"action": action}, timeout=(1.5, 4.0))
    if res_c is not None:
        st.session_state["webcam_status_snap"] = res_c


def on_live_model_change() -> None:
    if not st.session_state.get("webcam_live_active"):
        return
    snap = st.session_state.get("webcam_status_snap") or {}
    target_ver = str(st.session_state.get("live_cam_model", "v2b"))
    if snap.get("model_version") != target_ver:
        _send_live_control("swap_model")


def on_toggle_landmarks_change() -> None:
    _send_live_control("toggle_landmarks")


def on_toggle_sound_change() -> None:
    _send_live_control("toggle_mute")


def on_toggle_hud_change() -> None:
    _send_live_control("toggle_hud")


# ==============================================================================
# 3. SIDEBAR — ADAPTIVE POMODORO & CAU HINH HE THONG
# ==============================================================================

@st.cache_data(show_spinner=False)
def _build_chime_wav_b64(kind: str) -> str:
    """Tao am thanh chuong bao da hai am luong lon (~92% full-scale) du phong cho trinh duyet."""
    sample_rate = 22050
    patterns: Dict[str, List[Tuple[float, float]]] = {
        "break_start": [
            (523.25, 0.32), (659.25, 0.32), (783.99, 0.35), (1046.50, 0.56),
            (0.0, 0.15),
            (783.99, 0.32), (659.25, 0.32), (1046.50, 0.96),
        ],
        "work_start": [
            (587.33, 0.30), (783.99, 0.30), (987.77, 0.32), (1174.66, 0.53),
            (0.0, 0.15),
            (783.99, 0.30), (987.77, 0.35), (1318.51, 1.00),
        ],
        "urgent_break": [
            (880.0, 0.28), (1174.66, 0.30), (0.0, 0.10), (880.0, 0.28), (1174.66, 0.54),
        ],
    }
    notes = patterns.get(kind, patterns["break_start"])
    pcm_samples: List[int] = []
    peak_scale = 30000.0 / 1.85
    for freq, dur in notes:
        n_samp = int(round(sample_rate * dur))
        if freq <= 0.0:
            pcm_samples.extend([0] * n_samp)
            continue
        attack = max(1, int(0.012 * sample_rate))
        for i in range(n_samp):
            t = i / sample_rate
            env = min(1.0, i / attack) * math.exp(-2.4 * (i / max(n_samp, 1)))
            tone = (
                math.sin(2.0 * math.pi * freq * t)
                + 0.55 * math.sin(2.0 * math.pi * (2.0 * freq) * t)
                + 0.30 * math.sin(2.0 * math.pi * (3.0 * freq) * t)
            )
            val = int(max(-32767.0, min(32767.0, tone * env * peak_scale)))
            pcm_samples.append(val)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm_samples)}h", *pcm_samples))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _trigger_chime(kind: str) -> None:
    st.session_state["pomo_chime_nonce"] = int(st.session_state.get("pomo_chime_nonce", 0)) + 1
    st.session_state["pending_chime"] = (kind, st.session_state["pomo_chime_nonce"])


def _reset_pomodoro_timer() -> None:
    st.session_state["pomo_phase"] = "work"
    st.session_state["pomo_running"] = False
    st.session_state["pomo_acc_sec"] = 0.0
    st.session_state["pomo_start_ts"] = None
    st.session_state["pomo_break_override_sec"] = None


@st.fragment(run_every="1s")
def pomodoro_panel() -> None:
    """Bang dieu khien Pomodoro thich ung tu cap nhat moi 1 giay (goi ben trong `with st.sidebar:`)."""
    st.subheader("Adaptive Pomodoro")

    preset_label = st.selectbox(
        "Chế độ thời lượng",
        options=list(POMODORO_PRESETS.keys()),
        key="pomo_preset",
    )
    if preset_label != st.session_state.get("pomo_preset_prev"):
        st.session_state["pomo_preset_prev"] = preset_label
        _reset_pomodoro_timer()

    work_sec, break_sec = POMODORO_PRESETS[preset_label]
    now = time.time()

    running = bool(st.session_state["pomo_running"])
    start_ts = st.session_state["pomo_start_ts"]
    acc_sec = float(st.session_state["pomo_acc_sec"])
    elapsed = acc_sec + (max(0.0, now - float(start_ts)) if (running and start_ts is not None) else 0.0)

    phase = str(st.session_state["pomo_phase"])
    target_sec = (
        work_sec
        if phase == "work"
        else float(st.session_state["pomo_break_override_sec"] or break_sec)
    )

    if running and elapsed >= target_sec:
        if phase == "work":
            st.session_state["pomo_completed"] = int(st.session_state["pomo_completed"]) + 1
            st.session_state["pomo_breaks"] = int(st.session_state.get("pomo_breaks", 0)) + 1
            st.session_state["pomo_break_source"] = "timer"
            st.session_state["pomo_phase"] = "break"
            st.session_state["pomo_break_override_sec"] = None
            _trigger_chime("break_start")
            st.toast("Hoàn thành 1 phiên học. Đã đến giờ nghỉ giải lao.")
        else:
            st.session_state["pomo_phase"] = "work"
            st.session_state["pomo_work_resumed_ts"] = now
            st.session_state["pomo_break_override_sec"] = None
            _trigger_chime("work_start")
            st.toast("Hết giờ nghỉ. Bắt đầu phiên học tiếp theo.")
        st.session_state["pomo_acc_sec"] = 0.0
        st.session_state["pomo_start_ts"] = now
        phase = str(st.session_state["pomo_phase"])
        elapsed = 0.0
        target_sec = work_sec if phase == "work" else break_sec

    rem_sec = max(0, int(round(target_sec - elapsed)))
    mm, ss = divmod(rem_sec, 60)
    is_break = phase == "break"
    phase_badge = "PHIÊN NGHỈ" if is_break else "PHIÊN HỌC"
    state_tag = "Đang chạy" if running else "Tạm dừng"
    card_cls = "fg-clock-card fg-clock-card-break" if is_break else "fg-clock-card"
    phase_col = "#0F766E" if is_break else "#1E40AF"
    clock_col = "#0F766E" if is_break else "#0F172A"
    pill_bg = "#CCFBF1" if is_break else ("#DBEAFE" if running else "#E2E8F0")
    pill_fg = "#0F766E" if is_break else ("#1D4ED8" if running else "#475569")

    st.markdown(
        f"<div class='{card_cls}'>"
        f"<div class='fg-phase-row'>"
        f"<span class='fg-phase-title' style='color:{phase_col};'>{phase_badge}</span>"
        f"<span class='fg-state-pill' style='background:{pill_bg};color:{pill_fg};'>{state_tag}</span>"
        f"</div>"
        f"<div class='fg-pomo-clock' style='color:{clock_col};'>{mm:02d}:{ss:02d}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.progress(min(1.0, max(0.0, elapsed / max(target_sec, 1.0))))

    primary_lbl = "Tạm dừng" if running else ("Tiếp tục" if acc_sec > 0.0 else "Bắt đầu")
    if st.button(primary_lbl, type="primary", use_container_width=True, key="btn_pomo_toggle"):
        if running:
            st.session_state["pomo_acc_sec"] = elapsed
            st.session_state["pomo_start_ts"] = None
            st.session_state["pomo_running"] = False
        else:
            st.session_state["pomo_start_ts"] = now
            st.session_state["pomo_running"] = True
        st.rerun()

    c_reset, c_skip = st.columns(2)
    if c_reset.button("Đặt lại", use_container_width=True, key="btn_pomo_reset"):
        _reset_pomodoro_timer()
        st.rerun()

    if c_skip.button("Đổi phiên", use_container_width=True, key="btn_pomo_skip"):
        if phase == "work":
            st.session_state["pomo_phase"] = "break"
            st.session_state["pomo_breaks"] = int(st.session_state.get("pomo_breaks", 0)) + 1
            st.session_state["pomo_break_source"] = "manual"
            _trigger_chime("break_start")
        else:
            st.session_state["pomo_phase"] = "work"
            st.session_state["pomo_work_resumed_ts"] = now
            _trigger_chime("work_start")
        st.session_state["pomo_break_override_sec"] = None
        st.session_state["pomo_acc_sec"] = 0.0
        st.session_state["pomo_start_ts"] = now if running else None
        st.rerun()

    st.markdown(
        f"<div class='fg-stat-strip'>"
        f"<div class='fg-stat-box'><div class='fg-stat-label'>Phiên xong</div>"
        f"<div class='fg-stat-val'>{int(st.session_state['pomo_completed'])}</div></div>"
        f"<div class='fg-stat-box'><div class='fg-stat-label'>Phiên nghỉ</div>"
        f"<div class='fg-stat-val'>{int(st.session_state.get('pomo_breaks', 0))}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Banner thong bao den gio nghi ngoi hoac canh bao mat tap trung (R4)
    rec_cached = st.session_state.get("pomo_rec_cached") or {}
    cached_act = str(rec_cached.get("action", ""))
    last_pred_b = st.session_state.get("last_prediction") or {}
    lp_cls_b = int(last_pred_b.get("predicted_class", 0))
    lp_reason_b = str(last_pred_b.get("reason", ""))
    banner_cfg = None
    if is_break:
        b_src = str(st.session_state.get("pomo_break_source", "timer"))
        b_title = "ĐANG NGHỈ PHỤC HỒI THEO AI" if b_src == "ai" else "ĐẾN GIỜ NGHỈ GIẢI LAO"
        banner_cfg = (
            "linear-gradient(135deg, #F0FDFA 0%, #EFF6FF 100%)",
            "#99F6E4",
            "#0D9488",
            "#0F766E",
            b_title,
            "Rời mắt khỏi màn hình, thả lỏng vai và hít thở sâu trong vài phút.",
        )
    elif lp_cls_b == 1 and "FACE LOST" in lp_reason_b:
        banner_cfg = (
            "#FFFBEB",
            "#FDE68A",
            "#D97706",
            "#B45309",
            "CẢNH BÁO RỜI KHỎI BÀN HỌC",
            "Không phát hiện khuôn mặt trong khung hình. Hãy quay lại vị trí học tập.",
        )
    elif lp_cls_b == 1 and "LOOKING AWAY" in lp_reason_b:
        banner_cfg = (
            "#FFFBEB",
            "#FDE68A",
            "#D97706",
            "#B45309",
            "CẢNH BÁO MẤT TẬP TRUNG",
            "Bạn đang quay mặt khỏi màn hình. Hãy hướng mắt trở lại bài học.",
        )
    elif cached_act == "EARLY_BREAK":
        banner_cfg = (
            "#FEF2F2",
            "#FECACA",
            "#DC2626",
            "#B91C1C",
            "CẦN NGHỈ PHỤC HỒI NGAY",
            "Phát hiện buồn ngủ rõ — hãy tạm dừng để nghỉ 5–10 phút.",
        )
    elif cached_act == "MICRO_BREAK":
        banner_cfg = (
            "#FFFBEB",
            "#FDE68A",
            "#D97706",
            "#B45309",
            "NGHỈ THƯ GIÃN MẮT 20 GIÂY",
            "Nhìn xa 6 m và chớp mắt chậm theo quy tắc 20-20-20.",
        )
    elif (now - float(st.session_state.get("pomo_work_resumed_ts", 0.0))) < 10.0:
        banner_cfg = (
            "#F0FDF4",
            "#BBF7D0",
            "#16A34A",
            "#15803D",
            "BẮT ĐẦU PHIÊN HỌC MỚI",
            "Hết giờ nghỉ, hãy quay lại tập trung cho phiên tiếp theo.",
        )

    if banner_cfg is not None:
        b_bg, b_bd, b_dot, b_fg, b_ttl, b_sub = banner_cfg
        st.markdown(
            f"<div class='fg-break-banner' style='background:{b_bg};border-color:{b_bd};border-left-color:{b_dot};'>"
            f"<div class='fg-break-head'>"
            f"<span class='fg-pulse-dot' style='background:{b_dot};'></span>"
            f"<span class='fg-break-title' style='color:{b_fg};'>{b_ttl}</span>"
            f"</div>"
            f"<p class='fg-break-sub'>{b_sub}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<hr class='fg-hr-compact' />", unsafe_allow_html=True)

    # Tu dong dong bo trang thai tu Live Webcam neu dang mo camera
    api_base = str(st.session_state["api_base_url"])
    if st.session_state.get("webcam_live_active"):
        w_stat, w_err = api_get(api_base, "/webcam/status", timeout=(0.8, 1.5))
        if w_stat is not None and w_err is None:
            st.session_state["webcam_status_snap"] = w_stat
            if not w_stat.get("running"):
                st.session_state["webcam_live_active"] = False
            elif int(w_stat.get("frames_processed", 0)) >= 5:
                reason_s = str(w_stat.get("reason", ""))
                dist_tag = (
                    "face_lost"
                    if "FACE LOST" in reason_s
                    else ("looking_away" if "LOOKING AWAY" in reason_s else "")
                )
                sig = (
                    int(w_stat["predicted_class"]),
                    round(float(w_stat["risk_score"]), 1),
                    bool(w_stat["rule_alert"]),
                    dist_tag,
                )
                if sig != st.session_state.get("webcam_last_sig"):
                    st.session_state["webcam_last_sig"] = sig
                    record_last_prediction(
                        source="Giám sát trực tiếp",
                        predicted_class=int(w_stat["predicted_class"]),
                        risk_score=float(w_stat["risk_score"]),
                        rule_alert=bool(w_stat["rule_alert"]),
                        label=str(w_stat["label_vi"]),
                        reason=reason_s,
                    )

    st.caption("**Đề xuất thích ứng từ AI**")
    last_pred = st.session_state.get("last_prediction")
    if last_pred is None:
        st.markdown(
            "<div class='fg-ai-card' style='background:#F8FAFC;border-color:#E2E8F0;'>"
            "<p class='fg-ai-msg' style='color:#475569;'>"
            "Chạy dự đoán ở một trong các tab để nhận khuyến nghị nghỉ ngơi."
            "</p></div>",
            unsafe_allow_html=True,
        )
    else:
        lp_cls_now = int(last_pred.get("predicted_class", 0))
        lp_reason_now = str(last_pred.get("reason", ""))
        is_r4_distraction = (lp_cls_now == 1) and (
            "FACE LOST" in lp_reason_now or "LOOKING AWAY" in lp_reason_now
        )
        if is_r4_distraction:
            src_safe = html.escape(str(last_pred["source"]))
            is_left = "FACE LOST" in lp_reason_now
            dist_key = "FACE_LOST" if is_left else "LOOKING_AWAY"
            chime_sig = (int(last_pred["id"]), dist_key)
            if st.session_state.get("last_chime_rec_sig") != chime_sig:
                st.session_state["last_chime_rec_sig"] = chime_sig
                if is_left:
                    st.toast("Cảnh báo rời khỏi bàn học: không phát hiện khuôn mặt trong khung hình.")
                else:
                    st.toast("Cảnh báo mất tập trung: bạn đang quay mặt khỏi màn hình.")

            msg_dist = (
                "Không phát hiện khuôn mặt trong khung hình. Hãy quay lại vị trí học tập."
                if is_left
                else "Bạn đang quay mặt khỏi màn hình. Hãy hướng mắt trở lại bài học."
            )
            st.markdown(
                f"<div class='fg-ai-card' style='background:#FFFBEB;border-color:#FDE68A;'>"
                f"<div class='fg-ai-head'>"
                f"<span class='fg-ai-badge' style='background:#FEF3C7;color:#B45309;'>MẤT TẬP TRUNG</span>"
                f"<span class='fg-ai-source'>{src_safe}</span>"
                f"</div>"
                f"<p class='fg-ai-msg'>{html.escape(msg_dist)}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            elapsed_work_min = (elapsed / 60.0) if phase == "work" else 0.0
            planned_work_min = max(0.25, round(work_sec / 60.0, 2))
            cache_key = (
                int(last_pred["id"]),
                int(elapsed // 15),
                planned_work_min,
                api_base,
            )

            if st.session_state.get("pomo_rec_cache_key") != cache_key:
                rec_resp, rec_err = api_post_json(
                    api_base,
                    "/pomodoro/recommend",
                    payload={
                        "risk_score": float(last_pred["risk_score"]),
                        "predicted_class": int(last_pred["predicted_class"]),
                        "elapsed_study_min": round(float(elapsed_work_min), 2),
                        "planned_work_min": float(planned_work_min),
                        "rule_alert": bool(last_pred["rule_alert"]),
                    },
                    timeout=(1.5, 4.0),
                )
                if rec_resp is not None and rec_err is None:
                    st.session_state["pomo_rec_cache_key"] = cache_key
                    st.session_state["pomo_rec_cached"] = rec_resp

            rec = st.session_state.get("pomo_rec_cached")
            if rec is None:
                st.warning("Chưa nhận được phản hồi từ /pomodoro/recommend.")
            else:
                action = str(rec.get("action", "CONTINUE"))
                msg_safe = html.escape(str(rec.get("message", "")))
                src_safe = html.escape(str(last_pred["source"]))

                if action in ("EARLY_BREAK", "MICRO_BREAK"):
                    chime_sig = (int(last_pred["id"]), action)
                    if st.session_state.get("last_chime_rec_sig") != chime_sig:
                        st.session_state["last_chime_rec_sig"] = chime_sig
                        # Neu dang Giam sat truc tiep, AsyncAudioAlerter da phat canh bao -> khong phat chong chuong thu 2
                        if last_pred.get("source") != "Giám sát trực tiếp" and action == "EARLY_BREAK":
                            _trigger_chime("urgent_break")
                        if action == "EARLY_BREAK":
                            st.toast("Cảnh báo buồn ngủ: AI đề xuất ngắt phiên nghỉ sớm.")
                        else:
                            st.toast("Thiếu tập trung / mệt mỏi sớm: hãy nhìn xa 20 giây thư giãn mắt.")

                card_styles = {
                    "CONTINUE": ("#F0FDF4", "#BBF7D0", "#DCFCE7", "#15803D", "TIẾP TỤC"),
                    "MICRO_BREAK": ("#FFFBEB", "#FDE68A", "#FEF3C7", "#B45309", "NGHỈ MẮT 20S"),
                    "EARLY_BREAK": ("#FEF2F2", "#FECACA", "#FEE2E2", "#B91C1C", "NGHỈ PHỤC HỒI"),
                }
                bg_c, bd_c, pill_bg, pill_fg, badge_txt = card_styles.get(
                    action, card_styles["CONTINUE"]
                )
                st.markdown(
                    f"<div class='fg-ai-card' style='background:{bg_c};border-color:{bd_c};'>"
                    f"<div class='fg-ai-head'>"
                    f"<span class='fg-ai-badge' style='background:{pill_bg};color:{pill_fg};'>{badge_txt}</span>"
                    f"<span class='fg-ai-source'>{src_safe}</span>"
                    f"</div>"
                    f"<p class='fg-ai-msg'>{msg_safe}</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                if action == "EARLY_BREAK":
                    rec_break_min = float(rec.get("recommended_break_min", 5.0))
                    if st.button(
                        f"Nghỉ ngay theo đề xuất AI ({int(round(rec_break_min))} phút)",
                        type="primary",
                        use_container_width=True,
                        key="btn_ai_early_break",
                    ):
                        _trigger_chime("break_start")
                        st.session_state["pomo_phase"] = "break"
                        st.session_state["pomo_break_source"] = "ai"
                        st.session_state["pomo_break_override_sec"] = max(30.0, rec_break_min * 60.0)
                        st.session_state["pomo_acc_sec"] = 0.0
                        st.session_state["pomo_start_ts"] = time.time()
                        st.session_state["pomo_running"] = True
                        st.session_state["pomo_breaks"] = int(st.session_state.get("pomo_breaks", 0)) + 1
                        st.session_state["pomo_ai_breaks"] = int(st.session_state["pomo_ai_breaks"]) + 1
                        st.rerun()

    pending_chime = st.session_state.get("pending_chime")
    if pending_chime is not None:
        chime_kind, chime_nonce = pending_chime
        chime_resp, chime_err = api_post_json(
            api_base,
            "/pomodoro/chime",
            payload={"kind": str(chime_kind), "dry_run": False},
            timeout=(0.8, 2.0),
        )
        played_sys = bool(chime_resp and chime_resp.get("played") and chime_err is None)
        if not played_sys:
            wav_b64 = _build_chime_wav_b64(str(chime_kind))
            st.markdown(
                f"<audio autoplay src='data:audio/wav;base64,{wav_b64}' data-nonce='{chime_nonce}' style='display:none;'></audio>",
                unsafe_allow_html=True,
            )
        st.session_state["pending_chime"] = None


def render_sidebar_system_panel(
    api_url: str,
    is_online: bool,
    health_data: Optional[Dict[str, Any]],
    models_info: Optional[Dict[str, Any]],
) -> None:
    st.markdown("<hr class='fg-hr-compact' />", unsafe_allow_html=True)
    if is_online and health_data is not None:
        models_str = ", ".join(health_data.get("models_loaded", []))
        st.markdown(
            "<div class='fg-dot-row'><span class='fg-dot-online'></span>"
            f"<span>API trực tuyến ({models_str})</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='fg-dot-row'><span class='fg-dot-offline'></span>"
            "<span>API ngoại tuyến</span></div>",
            unsafe_allow_html=True,
        )
        st.caption("Chạy `python -m uvicorn src.api.main:app --port 8000` để kết nối.")

    st.selectbox(
        "Mô hình mặc định",
        options=["v2b", "v2c"],
        format_func=lambda v: "v2b — CatBoost 5-Fold (~1.5ms)" if v == "v2b" else "v2c — Ensemble + CNN (~9.3ms)",
        key="default_model_ver",
        on_change=on_default_model_change,
    )

    st.markdown(f"[Mở Swagger UI]({api_url}/docs)")

    with st.expander("Cài đặt API & Thông số mô hình", expanded=False):
        api_input = st.text_input(
            "Địa chỉ API",
            value=api_url,
            help="URL của FastAPI Backend (Project 1)",
        ).rstrip("/")
        if api_input and api_input != st.session_state["api_base_url"]:
            st.session_state["api_base_url"] = api_input

        if models_info and "models" in models_info:
            rows_m = []
            for ver, m in models_info["models"].items():
                c_ema = m.get("metrics", {}).get("causal_ema", {})
                clip_m = m.get("metrics", {}).get("clip", {})
                lat = m.get("cpu_latency_ms", {})
                rows_m.append(
                    {
                        "Model": ver,
                        "EMA": m.get("ema_alpha"),
                        "Clip Acc": clip_m.get("Acc"),
                        "0v2 AUC": clip_m.get("0v2_ROC_AUC"),
                        "Severe Err": c_ema.get("Severe_Err"),
                        "p50 (ms)": round(float(lat.get("p50_ms", 0.0)), 2),
                    }
                )
            st.dataframe(pd.DataFrame(rows_m), use_container_width=True, hide_index=True)
        else:
            st.caption("Kết nối API để tải thông số benchmark CV.")


# ==============================================================================
# 4. FRAGMENT CHI SO LIVE WEBCAM (BEN DUOI KHUNG HINH, KHONG CHE MAT)
# ==============================================================================

@st.fragment(run_every="1s")
def live_webcam_telemetry_panel() -> None:
    """Hien thi thanh Risk Score & chi so sinh trac hoc ben duoi khung video."""
    api_base = str(st.session_state["api_base_url"])
    if st.session_state.get("webcam_live_active"):
        w_stat, w_err = api_get(api_base, "/webcam/status", timeout=(0.8, 1.5))
        if w_stat is not None and w_err is None:
            st.session_state["webcam_status_snap"] = w_stat
            if not w_stat.get("running"):
                st.session_state["webcam_live_active"] = False

    snap = st.session_state.get("webcam_status_snap")
    if not snap or (not snap.get("running") and not snap.get("error")):
        st.markdown("**Risk Score:** `0.00 / 2.00` — Chưa kích hoạt luồng giám sát")
        st.progress(0.0)
        return

    if snap.get("error"):
        st.error(
            f"Không thể mở thiết bị Camera (source={snap.get('source')}): {snap['error']}. "
            "Hãy kiểm tra kết nối webcam hoặc đóng ứng dụng đang dùng camera."
        )
        return

    reason_str = str(snap.get("reason", ""))
    cls_id = int(snap.get("predicted_class", 0))
    if "FACE LOST" in reason_str:
        st.warning(
            f"Cảnh báo rời khỏi bàn học: không phát hiện khuôn mặt ({float(snap.get('face_lost_sec', 0.0)):.1f}s)."
        )
    elif "LOOKING AWAY" in reason_str:
        away_show = max(float(snap.get("away_sec", 0.0)), float(snap.get("face_lost_sec", 0.0)))
        st.warning(
            f"Cảnh báo mất tập trung: bạn đang quay mặt khỏi màn hình ({away_show:.1f}s)."
        )
    elif not snap.get("face_detected"):
        st.info("Đang tìm khuôn mặt trong khung hình...")

    rk = float(snap.get("risk_score", 0.0))
    ths = snap.get("thresholds", [0.67, 1.33])
    probs = snap.get("probabilities", {})
    p0 = float(probs.get("focused_alert", 1.0))
    p1 = float(probs.get("low_vigilant", 0.0))
    p2 = float(probs.get("drowsy", 0.0))

    st.markdown(
        f"**Risk Score:** `{rk:.2f} / 2.00` · Ngưỡng `{ths[0]:.2f} / {ths[1]:.2f}` · "
        f"`P = [{p0:.2f}, {p1:.2f}, {p2:.2f}]`"
    )
    st.progress(min(1.0, max(0.0, rk / 2.0)))

    bg = CLASS_COLORS.get(cls_id, "#15803D")
    fg = CLASS_TEXT_COLORS.get(cls_id, "#FFFFFF")
    sound_txt = "Tắt âm" if snap.get("muted") else "Bật âm"
    label_vi_show = str(snap.get("label_vi", ""))
    if cls_id == 1:
        if "FACE LOST" in reason_str:
            label_vi_show = "Rời khỏi bàn học / Không thấy khuôn mặt"
        elif "LOOKING AWAY" in reason_str:
            label_vi_show = "Mất tập trung / Quay mặt khỏi màn hình"
    st.markdown(
        f"""
        <div class="fg-status-card" style="background:{bg};color:{fg};">
            <div style="font-size:0.84rem;opacity:0.92;">
                Model: <b>{snap['model_version']}</b> ({snap['latency_ms']:.1f} ms) · {snap['fps']:.1f} FPS · {sound_txt}
            </div>
            <div style="font-size:1.25rem;font-weight:700;margin:2px 0;">{snap['label_name']} ({label_vi_show})</div>
            <div style="font-size:0.86rem;">Lý do: <b>{html.escape(reason_str)}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    h_len = int(snap.get("history_len", 0))
    h_max = int(snap.get("history_maxlen", 12))
    warm_lbl = "Warm" if snap.get("is_warmed_up") else "Cold"
    next_s = float(snap.get("next_anchor_sec", 0.0))
    gate_lbl = "PASS" if snap.get("gatekeeper_passed") else "HOLD"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("EAR (cal / raw)", f"{snap['ear']:.3f}", f"raw {snap.get('ear_raw', snap['ear']):.3f}", delta_color="off")
    m2.metric("MAR (miệng)", f"{snap['mar']:.3f}")
    m3.metric("Góc đầu P / Y / R", f"{snap['pitch']:+.0f} / {snap['yaw']:+.0f} / {snap['roll']:+.0f}°")
    m4.metric("Lịch sử / Gate", f"{h_len}/{h_max} ({warm_lbl})", f"{gate_lbl} · next {next_s:.0f}s", delta_color="off")

    cal_state = str(snap.get("calibration_state", "DEFAULT"))
    cal_msg = str(snap.get("calibration_message", cal_state))
    st.caption(
        f"**Hiệu chuẩn:** `{cal_msg}` · "
        f"**Timers:** Nhắm mắt `{snap.get('eye_closed_sec', 0.0):.1f}s` · "
        f"Gục đầu `{snap.get('nod_sec', 0.0):.1f}s` · "
        f"Ngáp `{snap.get('yawn_sec', 0.0):.1f}s` · "
        f"Quay mặt `{snap.get('away_sec', 0.0):.1f}s` · "
        f"Mất mặt `{snap.get('face_lost_sec', 0.0):.1f}s`"
    )

    with st.expander("Raw JSON (`/webcam/status`)", expanded=False):
        st.json(snap)


# ==============================================================================
# 5. THANH PHAN HIEN THI KET QUA DU DOAN MAU (TAB KIEM THU API)
# ==============================================================================

def render_prediction_card(res: Dict[str, Any]) -> None:
    cls_id = int(res["predicted_class"])
    bg = CLASS_COLORS.get(cls_id, "#15803D")
    fg = CLASS_TEXT_COLORS.get(cls_id, "#FFFFFF")
    warm_txt = "Warm >= 3 cửa sổ" if res.get("is_warmed_up") else "Cold Start < 3 cửa sổ"

    st.markdown(
        f"""
        <div class="fg-status-card" style="background:{bg};color:{fg};padding:16px 20px;">
            <div style="font-size:0.88rem;opacity:0.9;">Model {res['model_version']} ({res['model_name']})</div>
            <div style="font-size:1.5rem;font-weight:700;margin:4px 0;">
                Lớp {cls_id}: {res['label_name']} ({res['label_vi']})
            </div>
            <div style="font-size:0.9rem;">
                Chuỗi đầu vào: <b>{res['history_len']} cửa sổ</b> ({warm_txt}) · Độ trễ CPU: <b>{res['latency_ms']:.2f} ms</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    risk = float(res["risk_score"])
    thresholds = res.get("thresholds", [0.67, 1.33])
    st.markdown(
        f"**Chỉ số rủi ro liên tục:** `Risk S = {risk:.3f} / 2.000` "
        f"*(Ngưỡng: `{thresholds[0]:.3f}` và `{thresholds[1]:.3f}`)*"
    )
    st.progress(min(1.0, max(0.0, risk / 2.0)))

    probs = res["probabilities"]
    prob_df = pd.DataFrame(
        [
            {"Trạng thái": "0 - Focused / Alert", "Xác suất": float(probs["focused_alert"]), "Màu": "#15803D"},
            {"Trạng thái": "1 - Low Vigilant", "Xác suất": float(probs["low_vigilant"]), "Màu": "#D97706"},
            {"Trạng thái": "2 - Drowsy", "Xác suất": float(probs["drowsy"]), "Màu": "#DC2626"},
        ]
    )
    chart = (
        alt.Chart(prob_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            x=alt.X("Xác suất:Q", scale=alt.Scale(domain=[0.0, 1.0]), axis=alt.Axis(format="%")),
            y=alt.Y("Trạng thái:N", sort=None, title=None),
            color=alt.Color("Màu:N", scale=None, legend=None),
            tooltip=["Trạng thái:N", alt.Tooltip("Xác suất:Q", format=".2%")],
        )
        .properties(height=150)
    )
    st.altair_chart(chart, use_container_width=True)

    with st.expander("Raw JSON Response", expanded=True):
        st.json(res)


# ==============================================================================
# 6. UNG DUNG CHINH — 3 TAB TOI GIAN
# ==============================================================================

def main() -> None:
    init_session_state()

    api_url = str(st.session_state["api_base_url"])
    health_data, health_err = api_get(api_url, "/health", timeout=(1.0, 3.0))
    is_online = health_data is not None and health_err is None
    models_info = load_models_safe(api_url) if is_online else None
    samples_payload = load_samples_safe(api_url) if is_online else None

    with st.sidebar:
        pomodoro_panel()
        render_sidebar_system_panel(api_url, is_online, health_data, models_info)

    # Header toi gian (Above-the-fold)
    st.markdown("<h1 class='fg-title'>FocusGuard</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p class='fg-subtitle'>Hệ thống giám sát tập trung &amp; Adaptive Pomodoro</p>",
        unsafe_allow_html=True,
    )

    base_features = (
        list(samples_payload["base_features"])
        if samples_payload and "base_features" in samples_payload
        else FALLBACK_BASE_FEATURES
    )
    feature_ranges = (
        dict(samples_payload["feature_ranges"])
        if samples_payload and "feature_ranges" in samples_payload
        else FALLBACK_RANGES
    )
    samples_map = (
        dict(samples_payload["samples"])
        if samples_payload and "samples" in samples_payload
        else {}
    )

    for col in base_features:
        r_cfg = feature_ranges.get(col, FALLBACK_RANGES.get(col, {"min": 0.0, "max": 1.0, "median": 0.2}))
        r_min, r_max, r_med = float(r_cfg["min"]), float(r_cfg["max"]), float(r_cfg["median"])
        key_name = f"feat_{col}"
        if key_name not in st.session_state:
            st.session_state[key_name] = round(r_med, 4)
        else:
            st.session_state[key_name] = round(min(r_max, max(r_min, float(st.session_state[key_name]))), 4)

    tab_live, tab_video, tab_api = st.tabs(
        [
            "Giám sát trực tiếp",
            "Phân tích video",
            "Kiểm thử API",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: GIAM SAT TRUC TIEP (MAC DINH DAU TIEN)
    # ------------------------------------------------------------------
    with tab_live:
        vid_col, ctrl_col = st.columns([2.3, 1.0], gap="medium")

        with vid_col:
            is_live_on = bool(st.session_state.get("webcam_live_active"))
            nonce = int(st.session_state.get("webcam_stream_nonce", 1))
            if is_live_on:
                stream_url = f"{api_url}/webcam/stream?session={nonce}"
                st.markdown(
                    f"<div class='fg-video-frame'><img src='{stream_url}' alt='Live Webcam Stream' /></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div class='fg-video-placeholder'>Camera đang tắt — nhấn Bật camera ở bảng bên phải</div>",
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            live_webcam_telemetry_panel()

        with ctrl_col:
            with st.container(border=True):
                st.markdown("**Điều khiển giám sát**")
                cam_src = st.selectbox(
                    "Thiết bị camera",
                    options=["0", "1"],
                    format_func=lambda idx: f"Camera {idx} (Mặc định)" if idx == "0" else f"Camera {idx} (Gắn ngoài)",
                    key="live_cam_idx",
                )
                cam_model = st.selectbox(
                    "Mô hình suy luận",
                    options=["v2b", "v2c"],
                    format_func=lambda v: "v2b (CatBoost ~1.5ms)" if v == "v2b" else "v2c (Ensemble ~9.3ms)",
                    key="live_cam_model",
                    on_change=on_live_model_change,
                )

                if not is_live_on:
                    if st.button("Bật camera", type="primary", use_container_width=True, key="btn_cam_start"):
                        res_start, err_start = api_post_json(
                            api_url,
                            "/webcam/start",
                            payload={
                                "source": cam_src,
                                "model_version": cam_model,
                                "show_landmarks": bool(st.session_state["live_toggle_landmarks"]),
                                "muted": not bool(st.session_state["live_toggle_sound"]),
                            },
                            timeout=(2.0, 8.0),
                        )
                        if err_start:
                            st.error(err_start)
                        elif res_start is not None:
                            st.session_state["webcam_status_snap"] = res_start
                            st.session_state["webcam_live_active"] = bool(res_start.get("running"))
                            st.session_state["webcam_stream_nonce"] = int(st.session_state["webcam_stream_nonce"]) + 1
                            if st.session_state["live_toggle_hud"] and res_start.get("running"):
                                _send_live_control("toggle_hud")
                            st.rerun()
                else:
                    if st.button("Tắt camera", type="secondary", use_container_width=True, key="btn_cam_stop"):
                        res_stop, err_stop = api_post_json(api_url, "/webcam/stop", payload={}, timeout=(2.0, 6.0))
                        if err_stop:
                            st.error(err_stop)
                        elif res_stop is not None:
                            st.session_state["webcam_status_snap"] = res_stop
                        st.session_state["webcam_live_active"] = False
                        st.session_state["webcam_stream_nonce"] = int(st.session_state["webcam_stream_nonce"]) + 1
                        st.rerun()

                act1, act2 = st.columns(2)
                if act1.button("Hiệu chuẩn 3s", disabled=not is_live_on, use_container_width=True, key="btn_live_cal"):
                    _send_live_control("calibrate")
                if act2.button("Reset", disabled=not is_live_on, use_container_width=True, key="btn_live_reset"):
                    _send_live_control("reset")

                st.divider()
                st.toggle(
                    "Hiện điểm mốc (Landmarks)",
                    key="live_toggle_landmarks",
                    disabled=not is_live_on,
                    on_change=on_toggle_landmarks_change,
                )
                st.toggle(
                    "Cảnh báo âm thanh",
                    key="live_toggle_sound",
                    disabled=not is_live_on,
                    on_change=on_toggle_sound_change,
                )
                st.toggle(
                    "Lớp phủ HUD",
                    key="live_toggle_hud",
                    disabled=not is_live_on,
                    on_change=on_toggle_hud_change,
                )

    # ------------------------------------------------------------------
    # TAB 2: PHAN TICH VIDEO
    # ------------------------------------------------------------------
    with tab_video:
        uploaded_video = st.file_uploader(
            "Tải lên video buổi học (.mp4, .avi, .mov, .mkv, .webm — tối đa 100 MB)",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            key="video_uploader",
        )

        if uploaded_video is not None and st.session_state.get("tab_video_result") is None:
            st.video(uploaded_video)

        vc1, vc2, vc3, vc4, vc5 = st.columns([1.2, 1.5, 1.3, 1.2, 1.8])
        model_ver_t2 = vc1.selectbox("Mô hình", options=["v2b", "v2c"], index=0, key="model_ver_tab_video")
        max_sec_t2 = vc2.slider("Giới hạn giây phân tích", min_value=10, max_value=300, value=120, step=10)
        planned_min_t2 = vc3.number_input("Phiên học (phút)", min_value=5.0, max_value=120.0, value=25.0, step=5.0)
        auto_cal_t2 = vc4.checkbox("Hiệu chuẩn 3s đầu", value=True)
        render_hud_t2 = vc5.checkbox("Xuất video phủ HUD", value=True)

        if st.button(
            "Phân tích video",
            type="primary",
            disabled=(uploaded_video is None),
            use_container_width=True,
            key="btn_analyze_video",
        ):
            if uploaded_video is not None:
                raw_vid_bytes = uploaded_video.getvalue()
                st.session_state["tab_video_orig_bytes"] = raw_vid_bytes
                st.session_state["tab_video_hud_bytes"] = None
                with st.spinner("Đang phân tích video và trích xuất chỉ số hành vi..."):
                    files = {
                        "file": (
                            uploaded_video.name,
                            raw_vid_bytes,
                            uploaded_video.type or "video/mp4",
                        )
                    }
                    form_data = {
                        "model_version": model_ver_t2,
                        "max_seconds": str(max_sec_t2),
                        "target_fps": "15.0",
                        "auto_calibrate": "true" if auto_cal_t2 else "false",
                        "planned_work_min": str(planned_min_t2),
                        "render_hud_video": "true" if render_hud_t2 else "false",
                    }
                    res_t2, err_t2 = api_post_multipart(api_url, "/predict/video", files=files, data=form_data)
                if err_t2:
                    st.error(err_t2)
                elif res_t2 is not None:
                    st.session_state["tab_video_result"] = res_t2
                    hud_rel_url = res_t2.get("video", {}).get("hud_video_url")
                    if hud_rel_url:
                        st.session_state["tab_video_hud_bytes"] = api_get_bytes(api_url, str(hud_rel_url))
                    summ = res_t2["summary"]
                    red_rule = any(int(a.get("level", 0)) >= 2 for a in res_t2.get("rule_alerts", []))
                    record_last_prediction(
                        source="Phân tích video",
                        predicted_class=int(summ["final_level"]),
                        risk_score=float(summ["mean_risk"]),
                        rule_alert=red_rule,
                        label=str(summ["dominant_label"]),
                    )

        res_v = st.session_state.get("tab_video_result")
        if res_v is not None:
            st.divider()
            orig_b = st.session_state.get("tab_video_orig_bytes")
            hud_b = st.session_state.get("tab_video_hud_bytes")

            if orig_b and hud_b:
                vp1, vp2 = st.columns(2)
                with vp1:
                    st.markdown("**Video gốc**")
                    st.video(orig_b)
                with vp2:
                    st.markdown("**Video phủ lớp HUD AI**")
                    st.video(hud_b, format="video/webm")
                    st.download_button(
                        "Tải video HUD (.webm)",
                        data=hud_b,
                        file_name="focusguard_hud_output.webm",
                        mime="video/webm",
                        use_container_width=True,
                    )
            elif orig_b:
                st.markdown("**Video buổi học**")
                st.video(orig_b)

            v_info = res_v["video"]
            summ = res_v["summary"]
            if v_info.get("truncated"):
                st.info(f"Video dài {v_info['duration_sec']}s — đã phân tích {v_info['analyzed_sec']}s đầu tiên.")

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Tập trung", f"{summ['focused_pct']:.1f}%")
            k2.metric("Thiếu tập trung / Mệt mỏi sớm", f"{summ['low_vigilant_pct']:.1f}%")
            k3.metric("Buồn ngủ", f"{summ['drowsy_pct']:.1f}%")
            k4.metric("Risk TB / Cực đại", f"{summ['mean_risk']:.2f} / {summ['max_risk']:.2f}")
            k5.metric("Nhận diện mặt", f"{float(res_v['face_detected_ratio']):.1%}")

            tl_list = res_v.get("timeline", [])
            if tl_list:
                tl_df = pd.DataFrame(tl_list)
                ths = res_v.get("thresholds", [0.67, 1.33])
                th_df = pd.DataFrame(
                    [
                        {"Ngưỡng": "Ngưỡng Vàng (Low Vigilant)", "y": float(ths[0])},
                        {"Ngưỡng": "Ngưỡng Đỏ (Drowsy)", "y": float(ths[1])},
                    ]
                )
                line = (
                    alt.Chart(tl_df)
                    .mark_line(color="#2563EB", strokeWidth=2.5)
                    .encode(
                        x=alt.X("t_sec:Q", title="Thời gian trong video (giây)"),
                        y=alt.Y("risk_score:Q", title="Điểm rủi ro S (0..2)", scale=alt.Scale(domain=[0.0, 2.0])),
                        tooltip=["t_sec:Q", "risk_score:Q", "ml_class:N", "final_level:N"],
                    )
                )
                rules = (
                    alt.Chart(th_df)
                    .mark_rule(strokeDash=[6, 4], color="#DC2626")
                    .encode(y="y:Q", tooltip=["Ngưỡng:N", "y:Q"])
                )
                st.altair_chart((line + rules).properties(height=270), use_container_width=True)

            st.markdown("**Sự kiện cảnh báo hình học**")
            alerts = res_v.get("rule_alerts", [])
            if alerts:
                st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)
            else:
                st.success("Không ghi nhận vi phạm quy tắc hình học cấp tính.")

            rec_v = res_v.get("recommendation", {})
            if rec_v:
                st.markdown("**Khuyến nghị Pomodoro**")
                act_v = rec_v.get("action", "CONTINUE")
                if act_v == "EARLY_BREAK":
                    st.error(rec_v.get("message", ""))
                elif act_v == "MICRO_BREAK":
                    st.warning(rec_v.get("message", ""))
                else:
                    st.success(rec_v.get("message", ""))

            with st.expander("Raw JSON Response", expanded=False):
                st.json(res_v)

    # ------------------------------------------------------------------
    # TAB 3: KIEM THU API (SAMPLE PLAYGROUND)
    # ------------------------------------------------------------------
    with tab_api:
        c_btn1, c_btn2, c_btn3 = st.columns(3)
        c_btn1.button(
            "Mẫu tỉnh táo (Alert)",
            use_container_width=True,
            disabled=("alert" not in samples_map),
            on_click=apply_sample_callback,
            args=("alert", samples_map, feature_ranges),
        )
        c_btn2.button(
            "Mẫu thiếu tập trung / mệt mỏi sớm (Low Vigilant)",
            use_container_width=True,
            disabled=("low_vigilant" not in samples_map),
            on_click=apply_sample_callback,
            args=("low_vigilant", samples_map, feature_ranges),
        )
        c_btn3.button(
            "Mẫu buồn ngủ (Drowsy)",
            use_container_width=True,
            disabled=("drowsy" not in samples_map),
            on_click=apply_sample_callback,
            args=("drowsy", samples_map, feature_ranges),
        )

        if st.session_state.get("selected_sample_note"):
            st.caption(str(st.session_state["selected_sample_note"]))

        left_col, right_col = st.columns(2)
        for idx, col in enumerate(base_features):
            r_cfg = feature_ranges.get(col, FALLBACK_RANGES[col])
            r_min = float(r_cfg["min"])
            r_max = float(r_cfg["max"])
            step_val = round(max((r_max - r_min) / 200.0, 0.0001), 4)
            target_ui = left_col if idx % 2 == 0 else right_col
            target_ui.slider(
                FEATURE_LABELS.get(col, col),
                min_value=r_min,
                max_value=r_max,
                step=step_val,
                format="%.4f",
                key=f"feat_{col}",
            )

        opt_col1, opt_col2 = st.columns([3, 2])
        use_history = opt_col1.checkbox(
            "Đính kèm 11 cửa sổ lịch sử của mẫu đang chọn (CT-08-Long)",
            value=True,
        )
        model_ver_t3 = opt_col2.radio(
            "Mô hình",
            options=["v2b", "v2c"],
            format_func=lambda v: "v2b — CatBoost 5-Fold" if v == "v2b" else "v2c — Ensemble + 1D-CNN",
            horizontal=True,
            key="model_ver_tab_api",
        )

        if st.button("Gửi yêu cầu dự đoán", type="primary", use_container_width=True, key="btn_predict_sample"):
            sample_dict = {col: float(st.session_state[f"feat_{col}"]) for col in base_features}
            hist_payload = (
                list(st.session_state.get("selected_sample_history", []))
                if use_history
                else []
            )
            res_t3, err_t3 = api_post_json(
                api_url,
                "/predict/sample",
                payload={
                    "sample": sample_dict,
                    "history": hist_payload,
                    "model_version": model_ver_t3,
                },
            )
            if err_t3:
                st.error(err_t3)
            elif res_t3 is not None:
                st.session_state["tab_api_result"] = res_t3
                record_last_prediction(
                    source="Kiểm thử API",
                    predicted_class=int(res_t3["predicted_class"]),
                    risk_score=float(res_t3["risk_score"]),
                    rule_alert=False,
                    label=str(res_t3["label_vi"]),
                )

        if st.session_state.get("tab_api_result") is not None:
            st.divider()
            render_prediction_card(st.session_state["tab_api_result"])


if __name__ == "__main__":
    main()
