"""
Logic Pomodoro thich ung theo AI (Adaptive Pomodoro) dung chung giua FastAPI, Streamlit va Webcam HUD.

Chi su dung thu vien chuan Python de nhung nhe nhang vao bat ky thanh phan nao.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def recommend_break(
    risk_score: float,
    predicted_class: int,
    elapsed_study_min: float,
    planned_work_min: float,
    rule_alert: bool = False,
) -> Dict[str, Any]:
    """
    Dua ra khuyen nghi Pomodoro thich ung dua tren ket qua du doan AI & canh bao Rule hinh hoc:
    - CONTINUE: Trang thai tinh tao (Xanh), tiep tuc giu nhip hoc tap.
    - MICRO_BREAK: Chom met moi som (Vang), nhac quy tac 20-20-20 (nhin xa 6m trong 20 giay).
    - EARLY_BREAK: Buon ngu ro ret hoac Rule canh bao cap tinh (Do), de xuat ngat phien som nghi 5-10 phut.
    """
    risk = max(0.0, min(2.0, float(risk_score)))
    cls = int(predicted_class)
    elapsed = max(0.0, float(elapsed_study_min))
    planned = max(0.25, float(planned_work_min))
    remaining = max(0.0, round(planned - elapsed, 2))
    remaining_ratio = (planned - elapsed) / max(planned, 1e-6)
    is_near_end = (elapsed < planned) and (remaining_ratio <= 0.20)

    if cls == 2 or rule_alert or risk >= 1.33:
        action = "EARLY_BREAK"
        focus_state = "DROWSY"
        severe = bool(risk >= 1.60 or (cls == 2 and rule_alert))
        rec_break = 10.0 if severe else 5.0
        next_work = float(max(10, round(planned * 0.6)))
        rule_txt = " kèm cảnh báo nhắm mắt/gục đầu" if rule_alert else ""
        message = (
            f"Phát hiện buồn ngủ rõ{rule_txt} (S={risk:.2f}/2.0) sau {elapsed:.1f} phút. "
            f"Đề xuất ngắt phiên sớm nghỉ {int(rec_break)} phút và rút ngắn phiên sau còn {int(next_work)} phút."
        )
    elif cls == 1 or risk >= 0.67:
        action = "MICRO_BREAK"
        focus_state = "LOW_VIGILANT"
        rec_break = 0.33
        next_work = float(round(planned, 1))
        if is_near_end:
            message = (
                f"Thiếu tập trung / mệt mỏi sớm (S={risk:.2f}/2.0) khi phiên học sắp kết thúc (còn {remaining:.1f} phút). "
                "Hãy nhìn xa 20 giây thư giãn mắt rồi hoàn tất nốt phiên."
            )
        else:
            message = (
                f"Thiếu tập trung / mệt mỏi sớm (S={risk:.2f}/2.0, còn {remaining:.1f} phút). "
                "Áp dụng quy tắc 20-20-20: nhìn xa 6 m trong 20 giây và chớp mắt chậm."
            )
    else:
        action = "CONTINUE"
        focus_state = "FOCUSED"
        rec_break = 0.0
        next_work = float(round(planned, 1))
        if elapsed >= planned:
            message = (
                f"Tỉnh táo tốt (S={risk:.2f}/2.0). "
                "Đã đủ thời lượng phiên, hãy chuyển sang nghỉ giải lao."
            )
        else:
            message = (
                f"Tập trung ổn định (S={risk:.2f}/2.0). "
                f"Tiếp tục giữ nhịp học hiện tại, còn {remaining:.1f} phút."
            )

    return {
        "action": action,
        "recommended_break_min": round(float(rec_break), 2),
        "next_work_min": round(float(next_work), 1),
        "remaining_work_min": round(float(remaining), 2),
        "focus_state": focus_state,
        "message": message,
    }


class PomodoroTimer:
    """
    Bo dem Pomodoro khong dung sleep: tinh thoi gian theo moc thoi gian thuc (monotonic/wall clock).
    Dung cho Desktop Webcam HUD (phim 'P') va kiem thu don vi.
    """

    def __init__(self, work_sec: float = 1500.0, break_sec: float = 300.0) -> None:
        self.work_sec: float = max(1.0, float(work_sec))
        self.break_sec: float = max(1.0, float(break_sec))
        self.phase: str = "work"
        self.running: bool = False
        self.started: bool = False
        self.completed: int = 0
        self._acc_sec: float = 0.0
        self._resume_ts: Optional[float] = None

    def _phase_duration(self) -> float:
        return self.work_sec if self.phase == "work" else self.break_sec

    def _elapsed_in_phase(self, now: float) -> float:
        extra = (
            max(0.0, float(now) - self._resume_ts)
            if (self.running and self._resume_ts is not None)
            else 0.0
        )
        return self._acc_sec + extra

    def reset(self) -> None:
        """Dua bo dem Pomodoro ve trang thai ban dau."""
        self.phase = "work"
        self.running = False
        self.started = False
        self.completed = 0
        self._acc_sec = 0.0
        self._resume_ts = None

    def toggle(self, now: float) -> bool:
        """Bat dau hoac tam dung dong ho Pomodoro tai moc thoi gian now."""
        now_f = float(now)
        if self.running:
            self._acc_sec = self._elapsed_in_phase(now_f)
            self._resume_ts = None
            self.running = False
        else:
            self.started = True
            self._resume_ts = now_f
            self.running = True
        return self.running

    def update(self, now: float) -> Optional[str]:
        """
        Cap nhat trang thai va tu dong chuyen phien khi het gio.
        Tra ve 'work_done' hoac 'break_done' neu vua chuyen phien, nguoc lai None.
        """
        if not self.started:
            return None
        now_f = float(now)
        if self._elapsed_in_phase(now_f) >= self._phase_duration():
            if self.phase == "work":
                self.completed += 1
                self.phase = "break"
                event = "work_done"
            else:
                self.phase = "work"
                event = "break_done"
            self._acc_sec = 0.0
            self._resume_ts = now_f if self.running else None
            return event
        return None

    def remaining(self, now: float) -> float:
        """So giay con lai cua phien hien tai."""
        return max(0.0, self._phase_duration() - self._elapsed_in_phase(float(now)))

    def elapsed_work_sec(self, now: float) -> float:
        """So giay da hoc trong phien work hien tai (tra ve 0 neu dang o phien break)."""
        if self.phase != "work":
            return 0.0
        return min(self.work_sec, self._elapsed_in_phase(float(now)))
