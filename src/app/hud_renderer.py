"""
Giao dien HUD OpenCV 4 vung (100% ky tu ASCII sach chong loi font Hershey) cho Phase 5.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.app.calibrator import CalibrationStatus
from src.app.model_loader import ModelPrediction
from src.app.rule_engine import HybridDecision
from src.core.feature_extractor import (
    INNER_LIP_CORNERS,
    INNER_LIP_VERTICAL_PAIRS,
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    FrameFeatures,
)

# Bang mau BGR theo chuan OpenCV
COLOR_GREEN = (60, 185, 75)
COLOR_YELLOW = (30, 190, 245)
COLOR_RED = (50, 50, 235)
COLOR_DARK = (24, 24, 28)
COLOR_WHITE = (245, 245, 245)
COLOR_MUTED = (175, 180, 190)
COLOR_CYAN = (235, 210, 60)

LEVEL_COLORS = {
    0: COLOR_GREEN,
    1: COLOR_YELLOW,
    2: COLOR_RED,
}


def _ascii_safe(text: str) -> str:
    """Chuan hoa ky tu ve ASCII sach de cv2.putText khong bao gio ve dau '?'."""
    return (
        text.replace("→", "->")
        .replace("↔", "<->")
        .replace("°", "d")
        .encode("ascii", errors="replace")
        .decode("ascii")
    )


def _put_text(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    scale: float,
    color: Tuple[int, int, int],
    thickness: int = 1,
) -> None:
    cv2.putText(
        img,
        _ascii_safe(text),
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _blend_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float = 0.70,
) -> None:
    h, w = img.shape[:2]
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(w, pt2[0]), min(h, pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


class HUDRenderer:
    """Ve HUD 4 vung sach, tu co gian theo kich thuoc khung hinh (480p / 720p / portrait)."""

    def __init__(self, show_landmarks: bool = False) -> None:
        self.show_landmarks: bool = bool(show_landmarks)

    def toggle_landmarks(self) -> bool:
        self.show_landmarks = not self.show_landmarks
        return self.show_landmarks

    @staticmethod
    def _draw_landmarks(canvas: np.ndarray, face_landmarks: Optional[Sequence[Any]]) -> None:
        if not face_landmarks:
            return
        h, w = canvas.shape[:2]
        eye_pts = LEFT_EYE_INDICES + RIGHT_EYE_INDICES
        lip_pts = list(INNER_LIP_CORNERS) + [p for pair in INNER_LIP_VERTICAL_PAIRS for p in pair]

        for idx in eye_pts:
            if idx < len(face_landmarks):
                lm = face_landmarks[idx]
                cv2.circle(canvas, (int(lm.x * w), int(lm.y * h)), 2, (80, 255, 160), -1, cv2.LINE_AA)
        for idx in lip_pts:
            if idx < len(face_landmarks):
                lm = face_landmarks[idx]
                cv2.circle(canvas, (int(lm.x * w), int(lm.y * h)), 2, (90, 220, 255), -1, cv2.LINE_AA)
        for iris_idx in (468, 473):
            if iris_idx < len(face_landmarks):
                lm = face_landmarks[iris_idx]
                cv2.circle(canvas, (int(lm.x * w), int(lm.y * h)), 3, (0, 240, 255), -1, cv2.LINE_AA)

    def render(
        self,
        frame_bgr: np.ndarray,
        decision: HybridDecision,
        ml_pred: Optional[ModelPrediction],
        calib_status: CalibrationStatus,
        rule_frame: FrameFeatures,
        fps: float,
        history_len: int,
        history_maxlen: int,
        next_anchor_sec: float,
        model_tag: str,
        model_infer_ms: float,
        muted: bool,
        frame_count: int = 0,
        face_landmarks: Optional[Sequence[Any]] = None,
        pomodoro_lines: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Ve toan bo HUD len ban sao khung hinh va tra ve anh ket qua."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        if self.show_landmarks:
            self._draw_landmarks(canvas, face_landmarks)

        accent = LEVEL_COLORS.get(decision.final_level, COLOR_GREEN)
        compact = w < 720
        txt_lg = 0.56 if compact else 0.72
        txt_md = 0.44 if compact else 0.52
        txt_sm = 0.37 if compact else 0.43

        # 1. VUNG TREN CUNG: Banner trang thai + Thanh Risk Index 0..2
        top_h = 84 if compact else 94
        _blend_rect(canvas, (0, 0), (w, top_h), COLOR_DARK, alpha=0.78)
        cv2.rectangle(canvas, (0, 0), (8, top_h), accent, -1)

        if decision.final_level == 2 and (frame_count % 12) < 6:
            cv2.rectangle(canvas, (1, 1), (w - 2, h - 2), COLOR_RED, 3)

        status_txt = f"[{decision.state_label}]"
        _put_text(canvas, status_txt, (16, 26), txt_lg, accent, thickness=2)

        right_info = f"Model:{model_tag} ({model_infer_ms:.1f}ms) | {fps:.0f}FPS | {'MUTE' if muted else 'SND'}"
        right_x = max(16, w - (265 if compact else 340))
        _put_text(canvas, right_info, (right_x, 24), txt_sm, COLOR_WHITE, thickness=1)

        reason_max = 36 if compact else 56
        reason_txt = decision.reason[:reason_max]
        _put_text(canvas, f"Reason: {reason_txt}", (16, 48), txt_sm, COLOR_WHITE, thickness=1)

        # Thanh Risk Score S in [0.00, 2.00]
        bar_x1 = 16
        bar_y1 = 58 if compact else 64
        bar_w = min(260 if compact else 360, max(140, w - 260))
        bar_h = 16
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (55, 58, 65), -1)

        risk_val = float(np.clip(decision.risk_score, 0.0, 2.0))
        fill_w = int(round((risk_val / 2.0) * bar_w))
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y1 + bar_h), accent, -1)

        thresholds = ml_pred.thresholds if ml_pred is not None else (0.67, 1.33)
        for th in thresholds:
            tx = bar_x1 + int(round((float(np.clip(th, 0.0, 2.0)) / 2.0) * bar_w))
            cv2.line(canvas, (tx, bar_y1 - 2), (tx, bar_y1 + bar_h + 2), COLOR_WHITE, 1)
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (120, 125, 135), 1)

        if ml_pred is not None:
            p = ml_pred.probs
            prob_str = f"S={risk_val:.2f}/2.0  P=[{p[0]:.2f},{p[1]:.2f},{p[2]:.2f}]"
        else:
            prob_str = f"S={risk_val:.2f}/2.0  (Warming up)"
        _put_text(canvas, prob_str, (bar_x1 + bar_w + 10, bar_y1 + 13), txt_sm, COLOR_WHITE, thickness=1)

        # 2. VUNG TRAI: Calibration + History deque 1..12 + Chi so sinh trac hoc
        panel_w = min(285 if compact else 330, max(230, w - 32))
        panel_y1 = top_h + 8
        panel_h = 178 if compact else 196
        _blend_rect(canvas, (10, panel_y1), (10 + panel_w, panel_y1 + panel_h), COLOR_DARK, alpha=0.68)

        cal_col = COLOR_GREEN if calib_status.state == "CALIBRATED" else (COLOR_YELLOW if calib_status.state == "CALIBRATING" else COLOR_CYAN)
        _put_text(canvas, f"CALIB: {calib_status.message[:36]}", (18, panel_y1 + 22), txt_sm, cal_col, thickness=1)

        warm_lbl = "Warm" if history_len >= 3 else "Cold"
        hist_pct = int(round((history_len / max(history_maxlen, 1)) * 100))
        _put_text(
            canvas,
            f"History: {history_len}/{history_maxlen} ({warm_lbl}) | Next: {next_anchor_sec:.0f}s",
            (18, panel_y1 + 46),
            txt_sm,
            COLOR_WHITE,
            thickness=1,
        )

        # Thanh tien do History deque
        hbar_w = panel_w - 18
        cv2.rectangle(canvas, (18, panel_y1 + 54), (18 + hbar_w, panel_y1 + 62), (60, 62, 70), -1)
        hfill = int(round((hist_pct / 100.0) * hbar_w))
        if hfill > 0:
            cv2.rectangle(canvas, (18, panel_y1 + 54), (18 + hfill, panel_y1 + 62), COLOR_CYAN, -1)

        rs = decision.rule_status
        if rule_frame.valid:
            _put_text(
                canvas,
                f"EAR: {rule_frame.ear:.3f} (raw {rule_frame.ear_raw or rule_frame.ear:.3f}) | MAR: {rule_frame.mar:.3f}",
                (18, panel_y1 + 84),
                txt_sm,
                COLOR_WHITE,
                thickness=1,
            )
            _put_text(
                canvas,
                f"Pose: P={rule_frame.pitch:+.1f}d  Y={rule_frame.yaw:+.1f}d  R={rule_frame.roll:+.1f}d",
                (18, panel_y1 + 108),
                txt_sm,
                COLOR_WHITE,
                thickness=1,
            )
        else:
            _put_text(canvas, "NO FACE DETECTED IN FRAME", (18, panel_y1 + 92), txt_md, COLOR_RED, thickness=1)

        _put_text(
            canvas,
            f"Timers: Eye={rs.eye_closed_sec:.1f}s | Nod={rs.nod_sec:.1f}s | Yawn={rs.yawn_sec:.1f}s",
            (18, panel_y1 + 134),
            txt_sm,
            COLOR_YELLOW if (rs.eye_closed_sec > 0.3 or rs.nod_sec > 0.3 or rs.yawn_sec > 0.3) else COLOR_MUTED,
            thickness=1,
        )
        gate_str = "Gatekeeper: PASS" if decision.gatekeeper_passed else "Gatekeeper: HOLD (valid<0.5)"
        _put_text(
            canvas,
            f"{gate_str} | Away={rs.away_sec:.1f}s Lost={rs.face_lost_sec:.1f}s",
            (18, panel_y1 + 158),
            txt_sm,
            COLOR_MUTED,
            thickness=1,
        )

        # 3. HOP HIEN THI TIEN TRINH HIEU CHUAN 3S (DAT PHIA TREN CHAN TRANG DE KHONG DE PANEL TRAI VA MAT)
        foot_h = 30
        if calib_status.state == "CALIBRATING":
            box_w = min(440, w - 24)
            bx1 = (w - box_w) // 2
            by1 = max(panel_y1 + panel_h + 8, h - foot_h - 76)
            if by1 + 66 > h - foot_h - 4:
                by1 = max(top_h + 6, h - foot_h - 70)
            _blend_rect(canvas, (bx1, by1), (bx1 + box_w, by1 + 66), (30, 50, 75), alpha=0.90)
            cv2.rectangle(canvas, (bx1, by1), (bx1 + box_w, by1 + 66), COLOR_CYAN, 2)
            pct = int(round(calib_status.progress * 100))
            _put_text(
                canvas,
                f"CALIBRATING 3s: Look straight, open eyes ({pct}%)",
                (bx1 + 14, by1 + 26),
                txt_md,
                COLOR_WHITE,
                thickness=1,
            )
            pbar_w = box_w - 28
            cv2.rectangle(canvas, (bx1 + 14, by1 + 38), (bx1 + 14 + pbar_w, by1 + 52), (55, 65, 80), -1)
            pfill = int(round(calib_status.progress * pbar_w))
            if pfill > 0:
                cv2.rectangle(canvas, (bx1 + 14, by1 + 38), (bx1 + 14 + pfill, by1 + 52), COLOR_CYAN, -1)

        # 3b. HOP POMODORO THICH UNG (GOC TREN PHAI, CHI HIEN KHI DA BAT PHIM 'P')
        if pomodoro_lines:
            pomo_w = min(220 if compact else 255, max(175, w - 24))
            px1 = max(10, w - pomo_w - 10)
            py1 = top_h + 8
            ph = 12 + 20 * len(pomodoro_lines)
            _blend_rect(canvas, (px1, py1), (px1 + pomo_w, py1 + ph), COLOR_DARK, alpha=0.74)
            if any("EARLY_BREAK" in ln for ln in pomodoro_lines):
                cv2.rectangle(canvas, (px1, py1), (px1 + pomo_w, py1 + ph), COLOR_YELLOW, 2)
            for idx_ln, ln in enumerate(pomodoro_lines):
                ln_col = COLOR_YELLOW if "EARLY_BREAK" in ln else COLOR_CYAN if idx_ln == 0 else COLOR_WHITE
                _put_text(canvas, ln, (px1 + 10, py1 + 20 + idx_ln * 20), txt_sm, ln_col, thickness=1)

        # 4. CHAN TRANG: Phim tat Demo
        _blend_rect(canvas, (0, h - foot_h), (w, h), COLOR_DARK, alpha=0.80)
        hotkey_txt = "[C]Calib [P]Pomodoro [M]Mute [V]Model [L]Lmk [R]Reset [Q]Quit"
        _put_text(canvas, hotkey_txt, (12, h - 9), 0.36 if compact else 0.43, COLOR_MUTED, thickness=1)

        return canvas

    def render_clean(
        self,
        frame_bgr: np.ndarray,
        decision: HybridDecision,
        calib_status: CalibrationStatus,
        frame_count: int = 0,
        face_landmarks: Optional[Sequence[Any]] = None,
    ) -> np.ndarray:
        """
        Ve khung hinh sach (100% khong che mat nguoi dung cho Web Live Stream):
        - Chi ve diem moc mat/moi neu self.show_landmarks=True.
        - Vien mong sat mep ngoai cung theo mau trang thai Xanh/Vang/Do.
        - Chi hien thanh manh sat day khi dang hieu chuan 3 giay.
        """
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        if self.show_landmarks:
            self._draw_landmarks(canvas, face_landmarks)

        accent = LEVEL_COLORS.get(decision.final_level, COLOR_GREEN)
        if decision.final_level == 2:
            thickness = 4 if (frame_count % 12) < 6 else 2
        elif decision.final_level == 1:
            thickness = 3
        else:
            thickness = 2
        cv2.rectangle(canvas, (1, 1), (w - 2, h - 2), accent, thickness)

        rs = decision.rule_status
        pill_text: Optional[str] = None
        pill_accent = accent
        if decision.final_level >= 1:
            if "MICROSLEEP" in decision.reason:
                pill_text = f"ALERT: EYES CLOSED ({rs.eye_closed_sec:.1f}s)"
            elif "HEAD NOD" in decision.reason:
                pill_text = f"ALERT: HEAD NOD ({rs.nod_sec:.1f}s)"
            elif decision.final_level == 2:
                pill_text = f"ALERT: DROWSY (S={decision.risk_score:.2f})"
            elif "FACE LOST" in decision.reason:
                pill_text = f"WARNING: LEFT DESK / NO FACE ({rs.face_lost_sec:.1f}s)"
            elif "LOOKING AWAY" in decision.reason:
                pill_text = f"WARNING: LOOKING AWAY ({max(rs.away_sec, rs.face_lost_sec):.1f}s)"
            elif "YAWNING" in decision.reason:
                pill_text = f"WARNING: YAWNING ({rs.yawn_sec:.1f}s)"
            else:
                pill_text = f"WARNING: LOW VIGILANT (S={decision.risk_score:.2f})"
        elif rs.is_face_lost and rs.face_lost_sec >= 0.8:
            pill_text = f"SEARCHING FACE ({rs.face_lost_sec:.1f}s)..."
            pill_accent = COLOR_YELLOW

        if pill_text:
            font_scale = 0.44 if w < 720 else 0.50
            clean_txt = _ascii_safe(pill_text)
            (tw, th), _ = cv2.getTextSize(clean_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            px1 = max(10, (w - (tw + 24)) // 2)
            px2 = min(w - 10, px1 + tw + 24)
            py1, py2 = 8, 38
            _blend_rect(canvas, (px1, py1), (px2, py2), COLOR_DARK, alpha=0.84)
            cv2.rectangle(canvas, (px1, py1), (px2, py2), pill_accent, 1)
            _put_text(
                canvas,
                clean_txt,
                (px1 + 12, py1 + (py2 - py1 + th) // 2 - 1),
                font_scale,
                pill_accent,
                thickness=1,
            )

        if calib_status.state == "CALIBRATING":
            bx1, by1, bx2, by2 = 12, max(8, h - 42), max(40, w - 12), h - 8
            _blend_rect(canvas, (bx1, by1), (bx2, by2), (24, 38, 56), alpha=0.85)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), COLOR_CYAN, 1)
            pct = int(round(calib_status.progress * 100))
            _put_text(
                canvas,
                f"CALIBRATING 3s: Look straight & open eyes ({pct}%)",
                (bx1 + 10, by1 + 16),
                0.42 if w < 720 else 0.48,
                COLOR_WHITE,
                thickness=1,
            )
            pbar_w = max(40, (bx2 - bx1) - 20)
            cv2.rectangle(canvas, (bx1 + 10, by1 + 22), (bx1 + 10 + pbar_w, by1 + 29), (55, 65, 80), -1)
            pfill = int(round(calib_status.progress * pbar_w))
            if pfill > 0:
                cv2.rectangle(canvas, (bx1 + 10, by1 + 22), (bx1 + 10 + pfill, by1 + 29), COLOR_CYAN, -1)

        return canvas
