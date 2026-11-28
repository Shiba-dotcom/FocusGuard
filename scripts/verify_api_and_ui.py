"""
Bo kiem thu tu dong dau-cuoi (8 hang muc) cho Project 1 (FastAPI) + Project 2 (Streamlit & Adaptive Pomodoro).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import time
from typing import Tuple

import cv2
from fastapi.testclient import TestClient
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import app


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _prepare_real_face_and_video(tmp_path: Path) -> Tuple[bytes, Path]:
    sample_face_png = PROJECT_ROOT / "data" / "sanity_check_v2" / "pitch_sign_verification.png"
    assert sample_face_png.exists(), f"Thieu anh mau kiem thu tai {sample_face_png}"
    panel_img = cv2.imread(str(sample_face_png))
    assert panel_img is not None
    face_crop = panel_img[555:1030, 120:560]
    assert face_crop.size > 0

    ok_jpg, jpg_buf = cv2.imencode(".jpg", face_crop)
    assert ok_jpg
    face_jpg_bytes = jpg_buf.tobytes()

    video_path = tmp_path / "verify_face_12s.mp4"
    fps_out = 15.0
    n_frames = int(12.0 * fps_out)
    h_f, w_f = face_crop.shape[:2]
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w_f, h_f))
    try:
        for i in range(n_frames):
            frame_i = face_crop.copy()
            if i % 2 == 1:
                frame_i[0, 0] = np.clip(frame_i[0, 0].astype(np.int32) + 1, 0, 255).astype(np.uint8)
            writer.write(frame_i)
    finally:
        writer.release()

    assert video_path.exists() and video_path.stat().st_size > 5_000
    return face_jpg_bytes, video_path


def run_api_testclient_checks(face_jpg_bytes: bytes, video_path: Path) -> None:
    print("\n--- TEST 1..6: FastAPI TestClient (Lifespan, Samples, Predict, Pomodoro, Frame, Video x2) ---")
    with TestClient(app) as client:
        # 1. /health, /models, GET /
        r_root = client.get("/", follow_redirects=False)
        assert r_root.status_code in (302, 307) and "/docs" in r_root.headers.get("location", "")
        r_docs = client.get("/docs")
        assert r_docs.status_code == 200

        r_health = client.get("/health")
        assert r_health.status_code == 200
        h_json = r_health.json()
        assert h_json["status"] == "ok"
        assert "v2b" in h_json["models_loaded"] and "v2c" in h_json["models_loaded"]
        assert h_json["face_landmarker_ready"] is True

        r_models = client.get("/models")
        assert r_models.status_code == 200
        m_json = r_models.json()["models"]
        assert "v2b" in m_json and "v2c" in m_json
        print("  [PASS] Test 1: /health, /models & Swagger redirect (/ -> /docs) OK.")

        # 2. /samples
        r_samples = client.get("/samples")
        assert r_samples.status_code == 200
        s_json = r_samples.json()
        samples_map = s_json["samples"]
        for key in ("alert", "low_vigilant", "drowsy"):
            assert key in samples_map, f"Thieu mau '{key}' trong /samples"
            assert len(samples_map[key]["history"]) == 11
            assert len(samples_map[key]["sample"]) == 8
        assert len(s_json["feature_ranges"]) == 8
        print("  [PASS] Test 2: /samples tra du 3 mau thuc te kem 11 history & feature_ranges.")

        # 3. /predict/sample (v2b & v2c, co/khong history, va kiem tra 422 validation)
        for ver in ("v2b", "v2c"):
            for key in ("alert", "low_vigilant", "drowsy"):
                item = samples_map[key]
                for hist in ([], item["history"]):
                    resp = client.post(
                        "/predict/sample",
                        json={"sample": item["sample"], "history": hist, "model_version": ver},
                    )
                    assert resp.status_code == 200, resp.text
                    out = resp.json()
                    probs_sum = sum(out["probabilities"].values())
                    assert np.isclose(probs_sum, 1.0, atol=1e-3)
                    assert 0.0 <= out["risk_score"] <= 2.0
                    assert out["model_version"] == ver

        r_alert_b = client.post(
            "/predict/sample",
            json={
                "sample": samples_map["alert"]["sample"],
                "history": samples_map["alert"]["history"],
                "model_version": "v2b",
            },
        ).json()
        r_drowsy_b = client.post(
            "/predict/sample",
            json={
                "sample": samples_map["drowsy"]["sample"],
                "history": samples_map["drowsy"]["history"],
                "model_version": "v2b",
            },
        ).json()
        assert r_alert_b["predicted_class"] == 0, f"Ky vong alert -> 0, nhan {r_alert_b}"
        assert r_drowsy_b["predicted_class"] == 2, f"Ky vong drowsy -> 2, nhan {r_drowsy_b}"

        valid_s = samples_map["alert"]["sample"]
        assert (
            client.post(
                "/predict/sample",
                json={"sample": valid_s, "history": [valid_s] * 12, "model_version": "v2b"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/predict/sample",
                json={"sample": valid_s, "history": [], "model_version": "v3"},
            ).status_code
            == 422
        )
        bad_s = dict(valid_s, perclos=1.5)
        assert (
            client.post(
                "/predict/sample",
                json={"sample": bad_s, "history": [], "model_version": "v2b"},
            ).status_code
            == 422
        )
        print("  [PASS] Test 3: /predict/sample (v2b/v2c, history, alert->0, drowsy->2, 422 validation) OK.")

        # 4. /pomodoro/recommend
        cases = [
            ({"risk_score": 0.20, "predicted_class": 0, "elapsed_study_min": 10.0, "planned_work_min": 25.0, "rule_alert": False}, "CONTINUE"),
            ({"risk_score": 0.92, "predicted_class": 1, "elapsed_study_min": 12.0, "planned_work_min": 25.0, "rule_alert": False}, "MICRO_BREAK"),
            ({"risk_score": 1.55, "predicted_class": 2, "elapsed_study_min": 15.0, "planned_work_min": 25.0, "rule_alert": False}, "EARLY_BREAK"),
            ({"risk_score": 0.25, "predicted_class": 0, "elapsed_study_min": 8.0, "planned_work_min": 25.0, "rule_alert": True}, "EARLY_BREAK"),
        ]
        for payload_p, expected_act in cases:
            rp = client.post("/pomodoro/recommend", json=payload_p)
            assert rp.status_code == 200, rp.text
            assert rp.json()["action"] == expected_act

        # Kiem tra ty le <= 20% thoi luong cho che do Demo nhanh 2 phut
        r_early_demo = client.post(
            "/pomodoro/recommend",
            json={"risk_score": 0.92, "predicted_class": 1, "elapsed_study_min": 0.2, "planned_work_min": 2.0, "rule_alert": False},
        )
        assert r_early_demo.status_code == 200 and "sắp kết thúc" not in r_early_demo.json()["message"]
        r_near_end_demo = client.post(
            "/pomodoro/recommend",
            json={"risk_score": 0.92, "predicted_class": 1, "elapsed_study_min": 1.7, "planned_work_min": 2.0, "rule_alert": False},
        )
        assert r_near_end_demo.status_code == 200 and "sắp kết thúc" in r_near_end_demo.json()["message"]

        from src.app.audio_alert import build_bell_chime_wav, build_drowsy_alarm_wav
        import io as _io, struct as _struct, wave as _wave
        for dur_key in ("break_start", "work_start"):
            wav_b = build_bell_chime_wav(dur_key)
            with _wave.open(_io.BytesIO(wav_b), "rb") as wf:
                dur_sec = wf.getnframes() / float(wf.getframerate())
            assert 3.0 <= dur_sec <= 3.5, f"Do dai chuong {dur_key}={dur_sec:.2f}s ngoai khoang [3.0, 3.5]"

        alarm_wav = build_drowsy_alarm_wav()
        with _wave.open(_io.BytesIO(alarm_wav), "rb") as wf_alarm:
            alarm_dur = wf_alarm.getnframes() / float(wf_alarm.getframerate())
            alarm_frames = wf_alarm.readframes(wf_alarm.getnframes())
            alarm_samples = _struct.unpack(f"<{wf_alarm.getnframes()}h", alarm_frames)
            alarm_peak = max(abs(x) for x in alarm_samples)
        assert 1.85 <= alarm_dur <= 2.15, f"Do dai coi ADAS={alarm_dur:.2f}s ngoai khoang [1.85, 2.15]"
        assert alarm_peak >= 30000, f"Bien do dinh coi ADAS qua nho: {alarm_peak}"

        for chime_k in ("break_start", "work_start", "urgent_break"):
            r_chime = client.post("/pomodoro/chime", json={"kind": chime_k, "dry_run": True})
            assert r_chime.status_code == 200 and r_chime.json() == {"played": True, "kind": chime_k}
        print("  [PASS] Test 4: /pomodoro/recommend (<=20% ratio) & /pomodoro/chime (3.25-3.30s) OK.")

        # 5. /analyze/frame
        rf_real = client.post(
            "/analyze/frame",
            files={"file": ("face.jpg", face_jpg_bytes, "image/jpeg")},
        )
        assert rf_real.status_code == 200, rf_real.text
        jf = rf_real.json()
        assert jf["face_detected"] is True and jf["ear_raw"] > 0.0
        assert "1 khung hình" in jf["note"]

        gray_img = np.full((360, 480, 3), 120, dtype=np.uint8)
        ok_png, png_buf = cv2.imencode(".png", gray_img)
        assert ok_png
        rf_blank = client.post(
            "/analyze/frame",
            files={"file": ("blank.png", png_buf.tobytes(), "image/png")},
        )
        assert rf_blank.status_code == 200 and rf_blank.json()["face_detected"] is False

        rf_bad = client.post(
            "/analyze/frame",
            files={"file": ("corrupt.jpg", b"not_a_valid_image_stream", "image/jpeg")},
        )
        assert rf_bad.status_code == 400
        print(f"  [PASS] Test 5: /analyze/frame (real face ear_raw={jf['ear_raw']:.3f}, blank->False, corrupt->400) OK.")

        # 6. /predict/video (goi 2 lan lien tiep v2b + 1 lan v2c + kiem tra xuat Video HUD WebM)
        video_bytes = video_path.read_bytes()
        for call_idx, (ver, render_hud) in enumerate((("v2b", False), ("v2b", True), ("v2c", False)), start=1):
            rv = client.post(
                "/predict/video",
                files={"file": ("study_12s.mp4", video_bytes, "video/mp4")},
                data={
                    "model_version": ver,
                    "max_seconds": "60",
                    "target_fps": "15",
                    "auto_calibrate": "true",
                    "render_hud_video": "true" if render_hud else "false",
                },
            )
            assert rv.status_code == 200, f"Loi /predict/video lan {call_idx} ({ver}): {rv.text}"
            jv = rv.json()
            assert jv["model_version"] == ver
            assert jv["face_detected_ratio"] >= 0.90, f"Face ratio thap: {jv['face_detected_ratio']}"
            assert len(jv["timeline"]) > 0
            summ = jv["summary"]
            pct_sum = summ["focused_pct"] + summ["low_vigilant_pct"] + summ["drowsy_pct"]
            assert abs(pct_sum - 100.0) <= 1.0, f"Tong % lech 100: {pct_sum}"
            if render_hud:
                hud_url = jv["video"].get("hud_video_url")
                assert hud_url, f"Thieu hud_video_url khi render_hud_video=true: {jv['video']}"
                r_webm = client.get(hud_url)
                assert r_webm.status_code == 200 and len(r_webm.content) > 1_000
                assert "video/webm" in r_webm.headers.get("content-type", "")

        rv_txt = client.post(
            "/predict/video",
            files={"file": ("invalid.txt", b"hello world", "text/plain")},
            data={"model_version": "v2b"},
        )
        assert rv_txt.status_code == 400
        print("  [PASS] Test 6: /predict/video (2x v2b + HUD WebM + 1x v2c khong xung dot timestamp, .txt->400) OK.")

        # 6b. Live Webcam Streaming endpoints (/webcam/start, /webcam/status, /webcam/control, /webcam/stream, /webcam/stop)
        rw_start = client.post(
            "/webcam/start",
            json={"source": str(video_path), "model_version": "v2b", "show_landmarks": True, "muted": True},
        )
        assert rw_start.status_code == 200, rw_start.text
        jw_start = rw_start.json()
        assert jw_start["running"] is True and jw_start["error"] is None
        assert jw_start["show_hud_overlay"] is False
        assert "ear_raw" in jw_start and "eye_closed_sec" in jw_start and "calibration_message" in jw_start

        rw_swap = client.post("/webcam/control", json={"action": "swap_model"})
        assert rw_swap.status_code == 200 and rw_swap.json()["model_version"] == "v2c"
        rw_hud = client.post("/webcam/control", json={"action": "toggle_hud"})
        assert rw_hud.status_code == 200 and rw_hud.json()["show_hud_overlay"] is True
        rw_hud2 = client.post("/webcam/control", json={"action": "toggle_hud"})
        assert rw_hud2.status_code == 200 and rw_hud2.json()["show_hud_overlay"] is False
        rw_cal = client.post("/webcam/control", json={"action": "calibrate"})
        assert rw_cal.status_code == 200 and rw_cal.json()["calibration_state"] in ("CALIBRATING", "CALIBRATED")

        with client.stream("GET", "/webcam/stream") as stream_resp:
            assert stream_resp.status_code == 200
            assert "multipart/x-mixed-replace" in stream_resp.headers.get("content-type", "")
            buf_mjpeg = b""
            for chunk in stream_resp.iter_bytes():
                buf_mjpeg += chunk
                if b"--frame\r\nContent-Type: image/jpeg" in buf_mjpeg and len(buf_mjpeg) > 2_000:
                    break
            assert b"--frame\r\nContent-Type: image/jpeg" in buf_mjpeg

        rw_stop = client.post("/webcam/stop")
        assert rw_stop.status_code == 200 and rw_stop.json()["running"] is False
        print("  [PASS] Test 6b: Live Webcam MJPEG (/webcam/start -> /control -> /stream -> /stop) OK.")


def _run_streamlit_apptest(api_url: str, label: str) -> None:
    os.environ["FOCUSGUARD_API_URL"] = api_url
    from streamlit.testing.v1 import AppTest

    st_file = PROJECT_ROOT / "src" / "frontend" / "streamlit_app.py"
    at = AppTest.from_file(str(st_file), default_timeout=60)
    at.run()
    assert not at.exception, f"Streamlit AppTest ({label}) phat sinh exception: {at.exception}"
    assert len(at.tabs) == 3, f"Ky vong dung 3 tab, thuc te co {len(at.tabs)}"


def _assert_no_emojis_in_streamlit(st_file: Path) -> None:
    text = st_file.read_text(encoding="utf-8")
    for idx, ch in enumerate(text):
        cp = ord(ch)
        is_emoji = (
            (0x1F300 <= cp <= 0x1FAFF)
            or (0x2600 <= cp <= 0x27BF)
            or cp in (0xFE0F, 0x200D)
        )
        assert not is_emoji, f"Phat hien emoji tai vi tri {idx} ({repr(ch)}, U+{cp:04X}) trong {st_file}"


def test_streamlit_and_live_integration(video_path: Path, tmp_path: Path) -> None:
    print("\n--- TEST 7 & 8: Streamlit Compile/AppTest (Offline & Online) + Webcam CLI --api-url ---")
    st_file = PROJECT_ROOT / "src" / "frontend" / "streamlit_app.py"
    py_compile.compile(str(st_file), doraise=True)
    _assert_no_emojis_in_streamlit(st_file)

    # Test 7: Offline resilience (API tat -> hien thong bao than thien, khong crash)
    _run_streamlit_apptest("http://127.0.0.1:9", label="offline")
    print("  [PASS] Test 7: Streamlit py_compile, 0% emoji, 3 tabs & AppTest offline OK.")

    # Test 8: Khoi chay Uvicorn that o cong 8765 -> test AppTest online + webcam_app --api-url
    live_url = "http://127.0.0.1:8765"
    uvicorn_log_path = tmp_path / "uvicorn_8765.log"
    uvicorn_log_file = uvicorn_log_path.open("w", encoding="utf-8")
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=uvicorn_log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        ready = False
        deadline = time.perf_counter() + 120.0
        while time.perf_counter() < deadline:
            if server_proc.poll() is not None:
                uvicorn_log_file.flush()
                out_log = uvicorn_log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"Uvicorn thoat som voi ma {server_proc.returncode}:\n{out_log}")
            try:
                r = requests.get(f"{live_url}/health", timeout=1.5)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    ready = True
                    break
            except requests.RequestException:
                pass
            time.sleep(0.5)

        if not ready:
            uvicorn_log_file.flush()
            out_log = uvicorn_log_path.read_text(encoding="utf-8", errors="replace")
            raise AssertionError(f"Uvicorn khong san sang sau 120s tren cong 8765:\n{out_log}")

        _run_streamlit_apptest(live_url, label="online")

        rep_json = tmp_path / "webcam_api_report.json"
        cli_cmd = [
            sys.executable,
            "-m",
            "src.app.webcam_app",
            "--source",
            str(video_path),
            "--headless",
            "--mute",
            "--auto-calibrate",
            "--pomodoro",
            "--api-url",
            live_url,
            "--export-json",
            str(rep_json),
        ]
        res_cli = subprocess.run(cli_cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        assert res_cli.returncode == 0, f"Webcam CLI --api-url loi:\nSTDOUT:{res_cli.stdout}\nSTDERR:{res_cli.stderr}"

        rep = json.loads(rep_json.read_text(encoding="utf-8"))
        assert rep["api_calls"] > 0, f"Ky vong api_calls > 0, nhan {rep}"
        assert rep["api_failures"] == 0, f"Phat sinh api_failures: {rep}"
        print(
            f"  [PASS] Test 8: Live Uvicorn + Streamlit AppTest online + Webcam --api-url "
            f"(api_calls={rep['api_calls']}, failures={rep['api_failures']}) OK."
        )
    finally:
        if server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5)
        uvicorn_log_file.close()


def main() -> None:
    _configure_utf8_stdio()
    print("=" * 78)
    print("KIEM THU TOAN DIEN PROJECT 1 (FASTAPI) & PROJECT 2 (STREAMLIT + POMODORO)")
    print("=" * 78)
    with tempfile.TemporaryDirectory(prefix="focusguard_api_ui_verify_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        face_jpg, video_path = _prepare_real_face_and_video(tmp_path)
        run_api_testclient_checks(face_jpg, video_path)
        test_streamlit_and_live_integration(video_path, tmp_path)
    print("\n[THANH CONG] Tat ca 8 hang muc kiem thu FastAPI + Streamlit + Pomodoro deu PASS 100%!")


if __name__ == "__main__":
    main()
