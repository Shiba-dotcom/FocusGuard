"""
Bo hieu chuan ca nhan 3 giay (Phim 'C') tach biet tuyet doi EAR cho ML vs Pose cho Rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from src.core.feature_extractor import (
    BASELINE_MAX_BLINK_SCORE,
    REF_EAR,
    FrameFeatures,
    UserBaseline,
    apply_ear_calibration,
    apply_session_pose_calibration,
)


@dataclass
class CalibrationStatus:
    """Trang thai hien tai cua bo hieu chuan ca nhan."""

    state: str  # "DEFAULT" | "CALIBRATING" | "CALIBRATED"
    progress: float
    baseline: UserBaseline
    message: str
    n_frames_collected: int
    n_valid_frames: int


class SessionCalibrator:
    """
    Quan ly chu trinh hieu chuan 3.0s khi nguoi dung bam phim 'C':
    - ear_base -> apply_ear_calibration (hieu chuan nhan ty le ve REF_EAR=0.280 cho ML).
    - pitch_base, yaw_base, roll_base -> apply_session_pose_calibration (CHI dung cho Rule cung phien).
    """

    def __init__(
        self,
        duration_sec: float = 3.0,
        min_valid_frames: int = 15,
        min_valid_ratio: float = 0.70,
        max_blink_score: float = BASELINE_MAX_BLINK_SCORE,
    ) -> None:
        self.duration_sec: float = float(duration_sec)
        self.min_valid_frames: int = int(min_valid_frames)
        self.min_valid_ratio: float = float(min_valid_ratio)
        self.max_blink_score: float = float(max_blink_score)
        self.reset()

    def reset(self) -> None:
        """Dua ve moc sinh ly mac dinh (ear_base=0.280, goc dau=0)."""
        self.baseline: UserBaseline = UserBaseline(ear=REF_EAR, pitch=0.0, yaw=0.0, roll=0.0, n_frames_used=0)
        self.is_calibrated: bool = False
        self.is_collecting: bool = False
        self._start_ts_sec: Optional[float] = None
        self._buffer: List[FrameFeatures] = []
        self._status_msg: str = "DEFAULT (Press C - 3s)"

    def start(self, now_ts_sec: float) -> None:
        """Bat dau thu thap khung hinh hieu chuan 3.0 giay."""
        self.is_collecting = True
        self._start_ts_sec = float(now_ts_sec)
        self._buffer = []
        self._status_msg = "CALIBRATING: Look straight & open eyes"

    def update(self, raw_frame: FrameFeatures, now_ts_sec: float) -> bool:
        """
        Nhan 1 frame tho khi dang trong qua trinh hieu chuan.
        Tra ve True dung tai frame hoan tat hieu chuan thanh cong (de app cap nhat lai buffer).
        """
        if not self.is_collecting or self._start_ts_sec is None:
            return False

        self._buffer.append(raw_frame)
        elapsed = now_ts_sec - self._start_ts_sec
        if elapsed < self.duration_sec:
            return False

        self.is_collecting = False
        total_cnt = len(self._buffer)
        valid_cnt = sum(1 for f in self._buffer if f.valid)
        valid_ratio = (valid_cnt / float(total_cnt)) if total_cnt > 0 else 0.0

        if valid_cnt < self.min_valid_frames or valid_ratio < self.min_valid_ratio:
            self._status_msg = (
                f"RETRY [C]: Low face quality ({valid_cnt}/{total_cnt})"
                if not self.is_calibrated
                else f"CALIBRATED (ear={self.baseline.ear:.3f}) - Retry failed"
            )
            self._buffer = []
            return False

        new_base = UserBaseline.from_frames(self._buffer, max_blink_score=self.max_blink_score)
        self._buffer = []
        if new_base is None:
            self._status_msg = "RETRY [C]: Could not compute baseline"
            return False

        self.baseline = new_base
        self.is_calibrated = True
        self._status_msg = f"CALIBRATED (ear={self.baseline.ear:.3f})"
        return True

    def get_status(self, now_ts_sec: float) -> CalibrationStatus:
        """Tra ve trang thai phuc vu hien thi HUD."""
        if self.is_collecting and self._start_ts_sec is not None:
            prog = min(1.0, max(0.0, (now_ts_sec - self._start_ts_sec) / max(self.duration_sec, 1e-6)))
            n_tot = len(self._buffer)
            n_val = sum(1 for f in self._buffer if f.valid)
            return CalibrationStatus(
                state="CALIBRATING",
                progress=float(prog),
                baseline=self.baseline,
                message=self._status_msg,
                n_frames_collected=n_tot,
                n_valid_frames=n_val,
            )
        return CalibrationStatus(
            state="CALIBRATED" if self.is_calibrated else "DEFAULT",
            progress=1.0 if self.is_calibrated else 0.0,
            baseline=self.baseline,
            message=self._status_msg,
            n_frames_collected=0,
            n_valid_frames=self.baseline.n_frames_used,
        )

    def calibrate_for_ml(self, raw_frame: FrameFeatures) -> FrameFeatures:
        """Ap dung hieu chuan nhan ty le EAR cho mo hinh ML (khong dung toi goc dau)."""
        if not self.is_calibrated:
            return apply_ear_calibration(raw_frame, REF_EAR, ref_ear=REF_EAR)
        return apply_ear_calibration(raw_frame, self.baseline, ref_ear=REF_EAR)

    def calibrate_for_rule(self, ml_frame: FrameFeatures) -> FrameFeatures:
        """Ap dung hieu chuan goc dau CHI cho tang Rule hinh hoc cung phien."""
        if not self.is_calibrated:
            return ml_frame
        return apply_session_pose_calibration(ml_frame, self.baseline)
