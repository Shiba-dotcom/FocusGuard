"""
Bo kiem thu tu dong 6 hang muc cho Phase 5 Desktop Webcam App (khong can webcam vat ly).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import warnings

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.audio_alert import AsyncAudioAlerter
from src.app.calibrator import SessionCalibrator
from src.app.hud_renderer import HUDRenderer
from src.app.model_loader import (
    CausalHistoryManager,
    CausalTemporalModelEngine,
    ModelPrediction,
    compute_causal_temporal_vector_from_seq,
)
from src.app.rule_engine import GeometricRuleEngine, HybridDecision, RuleConfig, RuleStatus
from src.app.webcam_app import ensure_face_landmarker_model, resolve_mirror_flag
from src.core.feature_extractor import REF_EAR, FrameFeatures

FACE_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
V2B_DIR = PROJECT_ROOT / "models" / "models_v2b"
V2C_DIR = PROJECT_ROOT / "models" / "models_v2c"


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def test_1_assets_clean_load_and_dual_model_parity() -> None:
    print("\n--- TEST 1: Assets offline, Warning-free Unpickle & Dual-Model Parity ---")
    ensure_face_landmarker_model(FACE_MODEL_PATH)
    assert FACE_MODEL_PATH.exists() and FACE_MODEL_PATH.stat().st_size > 1_000_000
    assert "torch" not in sys.modules, "Khong duoc phu thuoc PyTorch o Local!"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eng_b = CausalTemporalModelEngine(V2B_DIR)
        eng_c = CausalTemporalModelEngine(V2C_DIR)
        inc_warns = [w for w in caught if "InconsistentVersionWarning" in w.category.__name__]
        assert not inc_warns, f"Van con InconsistentVersionWarning: {inc_warns}"

    assert eng_b.model_tag == "v2b" and np.isclose(eng_b.ema_alpha, 0.55, atol=1e-6)
    assert eng_c.model_tag == "v2c" and np.isclose(eng_c.ema_alpha, 0.45, atol=1e-6)

    df = pd.read_csv(PROJECT_ROOT / "data" / "dataset_features_cleaned.csv")
    cid = df["clip_id"].iloc[0]
    dfc = df[df["clip_id"] == cid].reset_index(drop=True)
    base_cols = eng_b.temporal_config["base_features"]
    X_base = dfc[base_cols].to_numpy(dtype=np.float64)

    hist_b = CausalHistoryManager(eng_b.temporal_config)
    hist_c = CausalHistoryManager(eng_c.temporal_config)
    max_parity_err = 0.0
    seqs = []

    for i in range(len(dfc)):
        win_batch = X_base[max(0, i + 1 - 12) : i + 1]
        v_batch = compute_causal_temporal_vector_from_seq(win_batch, eng_b.temporal_config)
        seq_stream = hist_b.push_discrete_window(X_base[i], ts_sec=float(i * 20.0))
        hist_c.push_discrete_window(X_base[i], ts_sec=float(i * 20.0))
        v_stream = compute_causal_temporal_vector_from_seq(seq_stream, eng_b.temporal_config)
        max_parity_err = max(max_parity_err, float(np.max(np.abs(v_batch - v_stream))))
        seqs.append(seq_stream)

        pb = eng_b.predict_sequence(seq_stream)
        pc = eng_c.predict_sequence(seq_stream)
        assert pb.ml_class in (0, 1, 2) and pc.ml_class in (0, 1, 2)
        assert np.all(np.isfinite(pb.probs)) and np.all(np.isfinite(pc.probs))

    assert max_parity_err < 1e-12, f"Lech parity batch vs streaming: {max_parity_err}"

    # Kiem tra hot-swap v2b <-> v2c giu nguyen anchor_count
    eng_b.hot_swap_model(V2C_DIR)
    assert eng_b.model_tag == "v2c" and hist_b.anchor_count == 12
    p_swap = eng_b.predict_sequence(seqs[-1])
    assert 0.0 <= p_swap.risk_score <= 2.0

    # Benchmark CPU do tre noi bo
    with threadpool_limits(limits=1, user_api="openmp"):
        for label, eng in [("models_v2b", CausalTemporalModelEngine(V2B_DIR)), ("models_v2c", eng_c)]:
            for i in range(30):
                eng.predict_sequence(seqs[-1], update_ema=False)
            ts = np.empty(120, dtype=np.float64)
            for i in range(120):
                t0 = time.perf_counter()
                eng.predict_sequence(seqs[-1], update_ema=False)
                ts[i] = (time.perf_counter() - t0) * 1000.0
            p50 = float(np.percentile(ts, 50))
            assert p50 < 15.0, f"{label} vuot nguong 15ms: {p50:.2f}ms"
            print(f"  [PASS] {label}: parity={max_parity_err:.2e}, p50={p50:.2f}ms")


def test_2_cadence_20s_and_gatekeeper_freeze() -> None:
    print("\n--- TEST 2: CausalHistoryManager 20.0s Cadence & Gatekeeper Freeze ---")
    eng = CausalTemporalModelEngine(V2B_DIR)
    hist = CausalHistoryManager(eng.temporal_config, window_size_sec=10.0)
    x_dummy = np.array([0.28, 0.02, 0.21, 0.24, 0.05, 2.0, 0.14, 0.08], dtype=np.float64)

    for step in range(501):  # 0.0s -> 250.0s buoc 0.5s
        t = step * 0.5
        seq, seq_len, _ = hist.step_live(x_dummy, now_ts_sec=t, session_elapsed_sec=t, valid_window=True)
        assert 1 <= seq.shape[0] <= 12 and seq_len == seq.shape[0]
        if t < 10.0 - 1e-6:
            assert hist.anchor_count == 0
        elif t < 30.0 - 1e-6:
            assert hist.anchor_count == 1
        elif t < 50.0 - 1e-6:
            assert hist.anchor_count == 2

    assert hist.anchor_count == 12, f"Ky vong du 12 anchor sau 250s, thuc te={hist.anchor_count}"

    # Kiem tra dong bang EMA khi hold_last
    p1 = eng.predict_sequence(np.tile(x_dummy, (3, 1)), update_ema=True)
    p_hold = eng.hold_last(history_len=3, is_warmed_up=True)
    assert p_hold is not None and np.allclose(p_hold.probs, p1.probs)
    print(f"  [PASS] Sau 250s nhip 0.5s -> anchor_count={hist.anchor_count}/12, EMA hold OK")


def test_3_calibrator_rules_audio_and_cli_flags() -> None:
    print("\n--- TEST 3: SessionCalibrator ('C'), Rules R1..R4, Audio Cooldown & Mirror ---")
    assert resolve_mirror_flag(None, is_webcam=True) is True
    assert resolve_mirror_flag(None, is_webcam=False) is False
    assert resolve_mirror_flag(False, is_webcam=True) is False

    cal = SessionCalibrator(duration_sec=3.0, min_valid_frames=15, min_valid_ratio=0.70)
    cal.start(0.0)
    completed = False
    for i in range(95):
        t = i * (1.0 / 30.0)
        raw_f = FrameFeatures(
            timestamp_sec=t,
            valid=True,
            ear=0.19,
            ear_raw=0.19,
            mar=0.02,
            pitch=-12.0,
            yaw=5.0,
            roll=-2.0,
            eye_blink_score=0.05,
        )
        if cal.update(raw_f, t):
            completed = True
            break

    assert completed and cal.is_calibrated
    assert abs(cal.baseline.ear - 0.19) < 1e-6

    # Kiem tra ML frame (EAR ve ~0.280, pitch van giu -12.0) vs Rule frame (pitch_cal = 0.0)
    sample_raw = FrameFeatures(timestamp_sec=4.0, valid=True, ear=0.19, ear_raw=0.19, mar=0.02, pitch=-12.0, yaw=5.0)
    ml_f = cal.calibrate_for_ml(sample_raw)
    rule_f = cal.calibrate_for_rule(ml_f)
    assert abs(ml_f.ear - REF_EAR) < 1e-4 and abs(ml_f.pitch - (-12.0)) < 1e-4
    assert abs(rule_f.pitch) < 1e-4 and abs(rule_f.yaw) < 1e-4

    # R1: Nham mat > 1.5s -> RED + audio ngay
    re = GeometricRuleEngine(RuleConfig(eye_closed_sec=1.5, nod_pitch_deg=-20.0, nod_sec=1.5, yawn_mar=0.25, yawn_sec=1.0))
    for i in range(17):
        st = re.update_frame(FrameFeatures(timestamp_sec=i * 0.1, valid=True, ear=0.15, ear_raw=0.15, eye_blink_score=0.80), dt_sec=0.1)
    assert st.rule_level == 2 and "MICROSLEEP" in st.reason
    dec = re.decide(None, st, dt_sec=0.1, gatekeeper_passed=True)
    assert dec.final_level == 2 and dec.should_trigger_audio

    # R2: Guc dau pitch_cal < -20 deg > 1.5s -> RED
    re.reset()
    for i in range(17):
        st = re.update_frame(FrameFeatures(timestamp_sec=i * 0.1, valid=True, ear=0.28, ear_raw=0.28, pitch=-24.0), dt_sec=0.1)
    assert st.rule_level == 2 and "HEAD NOD" in st.reason

    # R3: Ngap MAR > 0.25 > 1.0s -> YELLOW, va tuy chinh --yawn-mar 0.38 khong bao gia luc noi chuyen
    re.reset()
    for i in range(12):
        st = re.update_frame(FrameFeatures(timestamp_sec=i * 0.1, valid=True, ear=0.28, mar=0.31), dt_sec=0.1)
    assert st.rule_level == 1 and "YAWNING" in st.reason

    re_custom = GeometricRuleEngine(RuleConfig(yawn_mar=0.38, yawn_sec=1.0))
    for i in range(15):
        st_c = re_custom.update_frame(FrameFeatures(timestamp_sec=i * 0.1, valid=True, ear=0.28, mar=0.31), dt_sec=0.1)
    assert st_c.rule_level == 0, "Khi nang --yawn-mar len 0.38 thi MAR=0.31 khong duoc kich hoat YAWNING"

    # R4: Mat dau khuon mat > 2.0s -> YELLOW
    re.reset()
    for i in range(22):
        st_lost = re.update_frame(FrameFeatures(timestamp_sec=i * 0.1, valid=False), dt_sec=0.1)
    assert st_lost.rule_level == 1 and "FACE LOST" in st_lost.reason

    # R4 jitter & transition: quay mat +-32 deg xen ke rot mat ngan + chuyen sang FACE LOST
    re.reset()
    for i in range(25):
        is_drop = i in (5, 12, 13, 19)
        yaw_val = 32.0 if i % 2 == 0 else -32.0
        st_away = re.update_frame(
            FrameFeatures(timestamp_sec=i * 0.1, valid=(not is_drop), ear=0.28, yaw=yaw_val),
            dt_sec=0.1,
        )
    assert st_away.rule_level == 1 and "LOOKING AWAY" in st_away.reason
    st_to_lost = re.update_frame(FrameFeatures(timestamp_sec=2.5, valid=False), dt_sec=0.1)
    assert st_to_lost.rule_level == 1 and "FACE LOST" in st_to_lost.reason

    # Audio Cooldown 5.0s, Attention Reminder (R4) & Mute
    from src.app.audio_alert import build_attention_reminder_wav
    import io as _io_aud, wave as _wave_aud
    att_wav = build_attention_reminder_wav()
    with _wave_aud.open(_io_aud.BytesIO(att_wav), "rb") as wf_att:
        att_dur = wf_att.getnframes() / float(wf_att.getframerate())
    assert 0.40 <= att_dur <= 0.60, f"Attention WAV duration unexpected: {att_dur:.2f}s"

    aud = AsyncAudioAlerter(cooldown_sec=5.0, muted=False, dry_run=True, attention_cooldown_sec=6.0)
    assert aud.trigger(now_ts=10.0) is True
    assert aud.trigger(now_ts=12.0) is False
    assert aud.trigger(now_ts=15.1) is True
    assert aud.trigger_attention(now_ts=10.0) is True
    assert aud.trigger_attention(now_ts=12.0) is False
    assert aud.trigger_attention(now_ts=16.5) is True
    assert aud.toggle_mute() is True
    assert aud.trigger(now_ts=25.0) is False
    assert aud.trigger_attention(now_ts=25.0) is False
    aud.close()
    print("  [PASS] Calibration, R1..R4, --yawn-mar override, Audio cooldown & Mirror passed.")


def test_4_hud_renderer_visual_sanity() -> None:
    print("\n--- TEST 4: HUD Renderer Visual Previews (640x480 & 1280x720) ---")
    renderer = HUDRenderer(show_landmarks=False)
    cal = SessionCalibrator()
    cal.is_calibrated = True
    cal._status_msg = "CALIBRATED (ear=0.264)"
    rf = FrameFeatures(timestamp_sec=12.0, valid=True, ear=0.275, ear_raw=0.260, mar=0.04, pitch=-3.2, yaw=1.4, roll=-0.8)

    scenarios = [
        ("hud_green.png", 640, 480, 0, "FOCUSED", "Normal Vigilance", 0.34, np.array([0.72, 0.22, 0.06]), "DEFAULT", 4, 29.5),
        ("hud_yellow.png", 640, 480, 1, "LOW VIGILANT", "Rule: YAWNING 1.2s", 0.96, np.array([0.28, 0.48, 0.24]), "CALIBRATED", 7, 28.4),
        ("hud_red.png", 1280, 720, 2, "DROWSY", "Rule: MICROSLEEP 1.8s", 1.64, np.array([0.05, 0.26, 0.69]), "CALIBRATED", 12, 29.1),
        ("hud_calibrating.png", 640, 480, 0, "FOCUSED", "Warming up 10s window", 0.25, np.array([0.80, 0.15, 0.05]), "CALIBRATING", 1, 29.8),
    ]

    with tempfile.TemporaryDirectory(prefix="focusguard_p5_hud_") as tmp_dir:
        out_dir = Path(tmp_dir)
        for fname, w, h, lvl, lbl, rsn, rk, pr, cstate, hlen, fps in scenarios:
            bg = np.full((h, w, 3), 48, dtype=np.uint8)
            cv2.circle(bg, (w // 2, h // 2), min(w, h) // 5, (72, 76, 82), -1)
            rs = RuleStatus(
                rule_level=lvl if "Rule" in rsn else 0,
                reason=rsn,
                eye_closed_sec=1.8 if "MICROSLEEP" in rsn else 0.0,
                nod_sec=0.0,
                yawn_sec=1.2 if "YAWNING" in rsn else 0.0,
                away_sec=0.0,
                face_lost_sec=0.0,
                is_eye_closed="MICROSLEEP" in rsn,
                is_nodding=False,
                is_yawning="YAWNING" in rsn,
                is_looking_away=False,
                is_face_lost=False,
            )
            dec = HybridDecision(lvl, lbl, rsn, lvl, rs.rule_level, rk, lvl == 2, True, rs)
            mpred = ModelPrediction(lvl, pr, pr, rk, rk, (0.725, 1.265) if lvl == 1 else (0.67, 1.33), 2.4, hlen, 12, hlen >= 3, "v2c" if lvl == 1 else "v2b")
            if cstate == "CALIBRATING":
                cal.start(0.0)
                cst = cal.get_status(1.8)
                cal.is_collecting = False
            else:
                cal.is_calibrated = cstate == "CALIBRATED"
                cst = cal.get_status(12.0)

            out = renderer.render(bg, dec, mpred, cst, rf, fps=fps, history_len=hlen, history_maxlen=12, next_anchor_sec=8.4, model_tag=mpred.model_tag, model_infer_ms=2.4, muted=(lvl == 1), frame_count=2)
            assert out.shape == (h, w, 3)
            img_path = out_dir / fname
            assert cv2.imwrite(str(img_path), out) and img_path.stat().st_size > 1_000
    print("  [PASS] Da render & kiem tra 4 trang thai HUD (640x480 & 1280x720) OK.")


def test_5_and_6_end_to_end_real_face_cli_and_fps() -> None:
    print("\n--- TEST 5 & 6: End-to-End Headless CLI (--source video) cho v2b & v2c ---")
    sample_face_png = PROJECT_ROOT / "data" / "sanity_check_v2" / "pitch_sign_verification.png"
    has_real_face = sample_face_png.exists()

    if has_real_face:
        panel_img = cv2.imread(str(sample_face_png))
        assert panel_img is not None
        # Cat o khuon mat ro o panel giua-trai (rldd_02 w24)
        base_frame = panel_img[555:1030, 120:560]
        assert base_frame.size > 0
    else:
        base_frame = np.full((480, 640, 3), 64, dtype=np.uint8)

    with tempfile.TemporaryDirectory(prefix="focusguard_p5_cli_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        video_path = tmp_path / "test_clip_12s.mp4"
        fps_out = 15.0
        n_frames = int(12.0 * fps_out)  # 180 frames = 12.0 giay -> du qua moc 10s
        h_f, w_f = base_frame.shape[:2]
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w_f, h_f))
        try:
            for i in range(n_frames):
                frame_i = base_frame.copy()
                if i % 2 == 1:
                    frame_i[0, 0] = np.clip(frame_i[0, 0].astype(np.int32) + 1, 0, 255).astype(np.uint8)
                writer.write(frame_i)
        finally:
            writer.release()

        for tag, mdir, extra in [
            ("v2b", V2B_DIR, ["--eye-sec", "1.5", "--nod-deg", "-20.0", "--yawn-mar", "0.25", "--yawn-sec", "1.0", "--cooldown-sec", "5.0"]),
            ("v2c", V2C_DIR, ["--no-mirror", "--yawn-mar", "0.25"]),
        ]:
            rep_path = tmp_path / f"cli_report_{tag}.json"
            cmd = [
                sys.executable,
                "-m",
                "src.app.webcam_app",
                "--source",
                str(video_path),
                "--model-dir",
                str(mdir),
                "--face-model",
                str(FACE_MODEL_PATH),
                "--headless",
                "--mute",
                "--export-json",
                str(rep_path),
                *extra,
            ]
            if has_real_face:
                cmd.append("--auto-calibrate")

            res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
            assert res.returncode == 0, f"CLI {tag} loi ({res.returncode}):\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
            assert "InconsistentVersionWarning" not in res.stderr, f"Con InconsistentVersionWarning trong stderr {tag}:\n{res.stderr}"
            assert "torch" not in res.stderr.lower()

            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            assert rep["model_tag"] == tag
            assert rep["mirror"] is False
            assert rep["frames_processed"] == n_frames
            assert rep["throughput_fps"] >= 20.0, f"Throughput CPU qua cham: {rep['throughput_fps']:.1f} FPS"
            if has_real_face:
                assert rep["valid_face_ratio"] >= 0.90, f"Ty le detect mat thap: {rep['valid_face_ratio']}"
                assert rep["is_calibrated"] is True
                assert rep["history_anchors"] >= 1, "Sau 12s phai chot it nhat 1 anchor 10s vao deque"
                assert rep["ml_infer_count"] >= 10
            print(
                f"  [PASS] CLI --headless {tag} (real_face={has_real_face}): frames={rep['frames_processed']}, "
                f"face={rep['valid_face_ratio']:.1%}, calib={rep['is_calibrated']}, "
                f"anchors={rep['history_anchors']}, throughput={rep['throughput_fps']:.1f} FPS"
            )


def run_all_verifications() -> None:
    _configure_utf8_stdio()
    print("=" * 74)
    print("KIEM THU TOAN DIEN PHASE 5 DESKTOP WEBCAM APP (6 HANG MUC)")
    print("=" * 74)
    test_1_assets_clean_load_and_dual_model_parity()
    test_2_cadence_20s_and_gatekeeper_freeze()
    test_3_calibrator_rules_audio_and_cli_flags()
    test_4_hud_renderer_visual_sanity()
    test_5_and_6_end_to_end_real_face_cli_and_fps()
    print("\n[THANH CONG 100%] Ca 6 hang muc kiem thu Phase 5 da vuot qua hoan hao!")


if __name__ == "__main__":
    run_all_verifications()
