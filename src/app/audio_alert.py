"""
Bo phat am thanh canh bao bat dong bo (khong chan vong lap FPS camera), co cooldown chong spam.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

try:
    import winsound
except ImportError:  # pragma: no cover
    winsound = None


class AsyncAudioAlerter:
    """
    Phat am thanh canh bao tren daemon thread rieng bang winsound.Beep (Windows),
    tuan thu nghiem ngat thoi gian nghi cooldown_sec va phim tat Mute ('M').
    """

    def __init__(
        self,
        cooldown_sec: float = 5.0,
        muted: bool = False,
        dry_run: bool = False,
    ) -> None:
        self.cooldown_sec: float = float(cooldown_sec)
        self.muted: bool = bool(muted)
        self.dry_run: bool = bool(dry_run)
        self.trigger_count: int = 0

        self._last_trigger_ts: Optional[float] = None
        self._stop_event = threading.Event()
        self._beep_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        if not self.dry_run:
            self._worker = threading.Thread(target=self._worker_loop, name="FocusGuardAudio", daemon=True)
            self._worker.start()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            fired = self._beep_event.wait(timeout=0.2)
            if self._stop_event.is_set():
                break
            if not fired:
                continue
            self._beep_event.clear()
            if self.muted:
                continue
            self._play_pattern()

    @staticmethod
    def _play_pattern() -> None:
        if winsound is None:
            return
        try:
            winsound.Beep(1150, 180)
            time.sleep(0.06)
            winsound.Beep(1450, 220)
        except RuntimeError:
            pass

    def toggle_mute(self) -> bool:
        """Dao trang thai tat/bat tieng (Phim 'M'), tra ve trang thai muted moi."""
        self.muted = not self.muted
        if self.muted:
            self._beep_event.clear()
        return self.muted

    def trigger(self, now_ts: Optional[float] = None) -> bool:
        """
        Kich hoat phat canh bao neu khong bi mute va da qua cooldown_sec.
        Tra ve True neu kich hoat thanh cong.
        """
        if self.muted:
            return False
        t_now = time.monotonic() if now_ts is None else float(now_ts)
        if self._last_trigger_ts is not None and (t_now - self._last_trigger_ts) < self.cooldown_sec:
            return False

        self._last_trigger_ts = t_now
        self.trigger_count += 1
        if not self.dry_run:
            self._beep_event.set()
        return True

    def reset_cooldown(self) -> None:
        """Reset moc thoi gian cooldown khi nguoi dung reset phien."""
        self._last_trigger_ts = None

    def close(self) -> None:
        """Dung luong am thanh gon gang khi thoat ung dung."""
        self._stop_event.set()
        self._beep_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=0.5)
