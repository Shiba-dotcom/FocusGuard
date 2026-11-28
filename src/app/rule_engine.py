"""
Tang Rule Hinh hoc cung phien & Hop nhat Quyet dinh Hybrid (ML + Rule) cho Phase 5.

Bo sung kha nang bat tuc thi cac tin hieu nguy hiem cap tinh ma mo hinh ML tap trung vao mat
(FS-08) khong phan ung kip trong 1.0-1.5 giay dau:
- R1 (RED): Nham mat keo dai > 1.5s (co tre Hysteresis chong nhay).
- R2 (RED): Guc dau sau pitch_cal < -20.0 deg keo dai > 1.5s.
- R3 (YELLOW): Ngap ro MAR > 0.25 keo dai > 1.0s.
- R4 (YELLOW): Quay mat hoac mat dau khuon mat > 2.0s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.app.model_loader import ModelPrediction
from src.core.feature_extractor import DEFAULT_THRESHOLDS, MAX_FRAME_DT_SEC, FrameFeatures

LEVEL_NAMES = {
    0: "FOCUSED",
    1: "LOW VIGILANT",
    2: "DROWSY",
}


@dataclass
class RuleConfig:
    """Cac nguong thoi gian & hinh hoc cho tang Rule (co the tuy chinh qua CLI)."""

    eye_closed_sec: float = 1.5
    nod_pitch_deg: float = -20.0
    nod_sec: float = 1.5
    yawn_mar: float = float(DEFAULT_THRESHOLDS["mar_yawn_threshold"])
    yawn_sec: float = 1.0
    away_yaw_deg: float = 25.0
    away_pitch_up_deg: float = 20.0
    away_sec: float = 2.0
    face_lost_sec: float = 2.0
    glitch_grace_sec: float = 0.15
    ml_red_sustain_audio_sec: float = 3.0
    ear_closed_threshold: float = float(DEFAULT_THRESHOLDS["ear_closed_threshold"])
    ear_open_hysteresis: float = float(DEFAULT_THRESHOLDS["ear_open_hysteresis"])
    eye_blink_threshold: float = float(DEFAULT_THRESHOLDS["eye_blink_blendshape_threshold"])
    eye_open_blink_hysteresis: float = float(DEFAULT_THRESHOLDS["eye_open_blendshape_hysteresis"])


@dataclass
class RuleStatus:
    """Trang thai tich luy thoi gian thuc cua tung luat hinh hoc."""

    rule_level: int
    reason: str
    eye_closed_sec: float
    nod_sec: float
    yawn_sec: float
    away_sec: float
    face_lost_sec: float
    is_eye_closed: bool
    is_nodding: bool
    is_yawning: bool
    is_looking_away: bool
    is_face_lost: bool


@dataclass
class HybridDecision:
    """Quyet dinh cuoi cung sau khi hop nhat ML + Rule Hinh hoc."""

    final_level: int
    state_label: str
    reason: str
    ml_level: int
    rule_level: int
    risk_score: float
    should_trigger_audio: bool
    gatekeeper_passed: bool
    rule_status: RuleStatus


class _GraceTimer:
    """Bo dem thoi gian duy tri kem dung sai ngan (<= 0.15s) chong nhap nhay 1-2 frame."""

    def __init__(self, grace_sec: float = 0.15) -> None:
        self.grace_sec: float = float(grace_sec)
        self.duration: float = 0.0
        self._gap: float = 0.0

    def reset(self) -> None:
        self.duration = 0.0
        self._gap = 0.0

    def update(self, active: bool, dt_sec: float) -> float:
        if active:
            self.duration += dt_sec
            self._gap = 0.0
        else:
            self._gap += dt_sec
            if self._gap > self.grace_sec:
                self.duration = 0.0
        return self.duration


class GeometricRuleEngine:
    """Bo danh gia luat hinh hoc theo thoi gian thuc & hop nhat voi Model ML."""

    def __init__(self, config: Optional[RuleConfig] = None) -> None:
        self.cfg: RuleConfig = config or RuleConfig()
        self._eye_timer = _GraceTimer(self.cfg.glitch_grace_sec)
        self._nod_timer = _GraceTimer(self.cfg.glitch_grace_sec)
        self._yawn_timer = _GraceTimer(self.cfg.glitch_grace_sec)
        self._away_timer = _GraceTimer(0.25)
        self._lost_timer = _GraceTimer(0.25)
        self._distraction_timer = _GraceTimer(0.25)
        self._is_eye_closed_hyst: bool = False
        self._ml_red_sustain_sec: float = 0.0

    def reset(self) -> None:
        """Reset toan bo bo dem luat hinh hoc."""
        self._eye_timer.reset()
        self._nod_timer.reset()
        self._yawn_timer.reset()
        self._away_timer.reset()
        self._lost_timer.reset()
        self._distraction_timer.reset()
        self._is_eye_closed_hyst = False
        self._ml_red_sustain_sec = 0.0

    def update_frame(self, rule_frame: FrameFeatures, dt_sec: float) -> RuleStatus:
        """Cap nhat cac bo dem R1..R4 theo khoang thoi gian dt_sec giua 2 khung hinh."""
        dt = float(max(0.0, min(dt_sec, MAX_FRAME_DT_SEC)))

        if not rule_frame.valid:
            lost_d = self._lost_timer.update(True, dt)
            dist_d = self._distraction_timer.update(True, dt)
            # Khi mat dau mat, giam dan cac bo dem theo dung sai grace thay vi xoa cung away_timer.
            self._eye_timer.update(False, dt)
            self._nod_timer.update(False, dt)
            self._yawn_timer.update(False, dt)
            away_d = self._away_timer.update(False, dt)
            if lost_d > self.cfg.glitch_grace_sec:
                self._is_eye_closed_hyst = False

            if lost_d > self.cfg.face_lost_sec:
                rule_lvl = 1
                reason = f"FACE LOST > {self.cfg.face_lost_sec:.1f}s"
            elif dist_d > self.cfg.away_sec:
                rule_lvl = 1
                reason = f"FACE LOST ({dist_d:.1f}s)"
            else:
                rule_lvl = 0
                reason = "SEARCHING FACE"
            return RuleStatus(
                rule_level=rule_lvl,
                reason=reason,
                eye_closed_sec=self._eye_timer.duration,
                nod_sec=self._nod_timer.duration,
                yawn_sec=self._yawn_timer.duration,
                away_sec=away_d,
                face_lost_sec=lost_d,
                is_eye_closed=False,
                is_nodding=False,
                is_yawning=False,
                is_looking_away=False,
                is_face_lost=True,
            )

        self._lost_timer.update(False, dt)

        # R1: Nham mat co tre Hysteresis (nham < 0.21 hoac blink > 0.55; mo >= 0.23 va blink <= 0.45)
        cond_close = (rule_frame.ear < self.cfg.ear_closed_threshold) or (
            rule_frame.eye_blink_score > self.cfg.eye_blink_threshold
        )
        cond_open = (rule_frame.ear >= self.cfg.ear_open_hysteresis) and (
            rule_frame.eye_blink_score <= self.cfg.eye_open_blink_hysteresis
        )
        if not self._is_eye_closed_hyst:
            if cond_close:
                self._is_eye_closed_hyst = True
        elif cond_open:
            self._is_eye_closed_hyst = False

        eye_d = self._eye_timer.update(self._is_eye_closed_hyst, dt)

        # R2: Guc dau sau (pitch < 0 la cui/guc dau)
        is_nodding = rule_frame.pitch < self.cfg.nod_pitch_deg
        nod_d = self._nod_timer.update(is_nodding, dt)

        # R3: Ngap ro
        is_yawning = rule_frame.mar > self.cfg.yawn_mar
        yawn_d = self._yawn_timer.update(is_yawning, dt)

        # R4: Quay dau ngang hoac ngua dau len qua muc
        is_away = (abs(rule_frame.yaw) > self.cfg.away_yaw_deg) or (rule_frame.pitch > self.cfg.away_pitch_up_deg)
        away_d = self._away_timer.update(is_away, dt)
        dist_d = self._distraction_timer.update(is_away, dt)

        reasons = []
        rule_lvl = 0
        if eye_d > self.cfg.eye_closed_sec:
            rule_lvl = 2
            reasons.append(f"MICROSLEEP {eye_d:.1f}s")
        if nod_d > self.cfg.nod_sec:
            rule_lvl = 2
            reasons.append(f"HEAD NOD {nod_d:.1f}s")
        if yawn_d > self.cfg.yawn_sec:
            rule_lvl = max(rule_lvl, 1)
            reasons.append(f"YAWNING {yawn_d:.1f}s")
        if away_d > self.cfg.away_sec or (is_away and dist_d > self.cfg.away_sec):
            rule_lvl = max(rule_lvl, 1)
            reasons.append(f"LOOKING AWAY {max(away_d, dist_d):.1f}s")

        reason_str = " + ".join(reasons) if reasons else "OK"
        return RuleStatus(
            rule_level=rule_lvl,
            reason=reason_str,
            eye_closed_sec=eye_d,
            nod_sec=nod_d,
            yawn_sec=yawn_d,
            away_sec=away_d,
            face_lost_sec=0.0,
            is_eye_closed=self._is_eye_closed_hyst,
            is_nodding=is_nodding,
            is_yawning=is_yawning,
            is_looking_away=is_away,
            is_face_lost=False,
        )

    def decide(
        self,
        ml_pred: Optional[ModelPrediction],
        rule_status: RuleStatus,
        dt_sec: float,
        gatekeeper_passed: bool = True,
    ) -> HybridDecision:
        """Hop nhat quyet dinh cuoi cung: max(ML, Rule) + kich hoat am thanh an toan."""
        dt = float(max(0.0, min(dt_sec, MAX_FRAME_DT_SEC)))
        ml_lvl = int(ml_pred.ml_class) if ml_pred is not None else 0
        risk_s = float(ml_pred.risk_score) if ml_pred is not None else 0.0

        if gatekeeper_passed and ml_lvl == 2:
            self._ml_red_sustain_sec += dt
        elif gatekeeper_passed:
            self._ml_red_sustain_sec = 0.0

        if not gatekeeper_passed and not rule_status.is_face_lost and rule_status.rule_level == 0:
            pass

        final_lvl = max(ml_lvl, rule_status.rule_level)

        if rule_status.rule_level == 2:
            reason = f"Rule: {rule_status.reason}"
        elif ml_lvl == 2:
            reason = f"ML ({ml_pred.model_tag if ml_pred else 'ML'}): Risk {risk_s:.2f}"
        elif rule_status.rule_level == 1:
            reason = f"Rule: {rule_status.reason}"
        elif ml_lvl == 1:
            reason = f"ML ({ml_pred.model_tag if ml_pred else 'ML'}): Early Fatigue ({risk_s:.2f})"
        elif not gatekeeper_passed and ml_pred is None:
            reason = "Warming up 10s window"
        else:
            reason = "Normal Vigilance"

        trigger_audio = bool(
            (rule_status.rule_level == 2) or (self._ml_red_sustain_sec >= self.cfg.ml_red_sustain_audio_sec)
        )

        return HybridDecision(
            final_level=final_lvl,
            state_label=LEVEL_NAMES[final_lvl],
            reason=reason,
            ml_level=ml_lvl,
            rule_level=rule_status.rule_level,
            risk_score=risk_s,
            should_trigger_audio=trigger_audio,
            gatekeeper_passed=gatekeeper_passed,
            rule_status=rule_status,
        )
