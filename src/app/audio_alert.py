"""
Bo phat am thanh canh bao bat dong bo (khong chan vong lap FPS camera), co cooldown chong spam.
"""

from __future__ import annotations

from functools import lru_cache
import io
import math
import struct
import threading
import time
from typing import List, Optional, Tuple
import wave

try:
    import winsound
except ImportError:  # pragma: no cover
    winsound = None

_GLOBAL_AUDIO_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def build_drowsy_alarm_wav() -> bytes:
    """
    Tong hop coi bao dong dien tu kieu ADAS / Casio (~2.00s, am luong ~96% 16-bit PCM):
    2 hoi coi cach nhau 0.24s, moi hoi gom 3 xung sac net 2400 Hz -> 2400 Hz -> 2700 Hz.
    """
    sample_rate = 44100
    pattern: List[Tuple[float, float]] = [
        (2400.0, 0.22), (0.0, 0.09), (2400.0, 0.22), (0.0, 0.09), (2700.0, 0.26),
        (0.0, 0.24),
        (2400.0, 0.22), (0.0, 0.09), (2400.0, 0.22), (0.0, 0.09), (2700.0, 0.26),
    ]
    raw_samples: List[float] = []
    attack = max(1, int(0.008 * sample_rate))
    release = max(1, int(0.012 * sample_rate))

    for freq, dur in pattern:
        n_samp = int(round(sample_rate * dur))
        if freq <= 0.0:
            raw_samples.extend([0.0] * n_samp)
            continue
        for i in range(n_samp):
            t = i / sample_rate
            env = min(1.0, i / attack, (n_samp - 1 - i) / release)
            tone = (
                math.sin(2.0 * math.pi * freq * t)
                + 0.45 * math.sin(2.0 * math.pi * (0.5 * freq) * t)
                + 0.60 * math.sin(2.0 * math.pi * (3.0 * freq) * t)
                + 0.25 * math.sin(2.0 * math.pi * (5.0 * freq) * t)
            )
            raw_samples.append(tone * env)

    max_abs = max((abs(s) for s in raw_samples), default=0.0)
    scale = (31450.0 / max_abs) if max_abs > 0.0 else 0.0
    pcm_samples = [
        int(max(-32767.0, min(32767.0, s * scale)))
        for s in raw_samples
    ]

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm_samples)}h", *pcm_samples))
    return buf.getvalue()


@lru_cache(maxsize=2)
def build_attention_reminder_wav() -> bytes:
    """
    Tong hop am nhac tap trung 2 not giang ro rang (~0.48s, am luong ~88% 16-bit PCM)
    cho canh bao R4 (roi ban hoc / quay mat khoi man hinh).
    """
    sample_rate = 44100
    pattern: List[Tuple[float, float]] = [
        (1568.0, 0.16),
        (0.0, 0.08),
        (1175.0, 0.24),
    ]
    raw_samples: List[float] = []
    attack = max(1, int(0.008 * sample_rate))
    release = max(1, int(0.012 * sample_rate))

    for freq, dur in pattern:
        n_samp = int(round(sample_rate * dur))
        if freq <= 0.0:
            raw_samples.extend([0.0] * n_samp)
            continue
        for i in range(n_samp):
            t = i / sample_rate
            env = min(1.0, i / attack, (n_samp - 1 - i) / release)
            tone = (
                math.sin(2.0 * math.pi * freq * t)
                + 0.45 * math.sin(2.0 * math.pi * (2.0 * freq) * t)
                + 0.25 * math.sin(2.0 * math.pi * (3.0 * freq) * t)
            )
            raw_samples.append(tone * env)

    max_abs = max((abs(s) for s in raw_samples), default=0.0)
    scale = (29000.0 / max_abs) if max_abs > 0.0 else 0.0
    pcm_samples = [
        int(max(-32767.0, min(32767.0, s * scale)))
        for s in raw_samples
    ]

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm_samples)}h", *pcm_samples))
    return buf.getvalue()


class AsyncAudioAlerter:
    """
    Phat am thanh canh bao coi dien tu ADAS (buon ngu) va am nhac tap trung (R4)
    tren daemon thread rieng bang winsound.PlaySound(..., SND_MEMORY) tren Windows,
    tuan thu nghiem ngat cooldown_sec va phim tat Mute ('M').
    """

    def __init__(
        self,
        cooldown_sec: float = 5.0,
        muted: bool = False,
        dry_run: bool = False,
        attention_cooldown_sec: float = 6.0,
    ) -> None:
        self.cooldown_sec: float = float(cooldown_sec)
        self.attention_cooldown_sec: float = float(attention_cooldown_sec)
        self.muted: bool = bool(muted)
        self.dry_run: bool = bool(dry_run)
        self.trigger_count: int = 0
        self.attention_trigger_count: int = 0

        self._last_trigger_ts: Optional[float] = None
        self._last_attention_ts: Optional[float] = None
        self._kind_lock = threading.Lock()
        self._pending_kind: str = "drowsy"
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
            with self._kind_lock:
                kind = self._pending_kind
                self._beep_event.clear()
            if self.muted:
                continue
            self._play_pattern(kind)

    @staticmethod
    def _play_pattern(kind: str = "drowsy") -> None:
        if winsound is None:
            return
        if not _GLOBAL_AUDIO_LOCK.acquire(blocking=False):
            return
        wav_bytes = build_attention_reminder_wav() if kind == "attention" else build_drowsy_alarm_wav()
        try:
            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
        except RuntimeError:
            try:
                if kind == "attention":
                    winsound.Beep(1568, 160)
                    time.sleep(0.06)
                    winsound.Beep(1175, 220)
                else:
                    winsound.Beep(2400, 200)
                    time.sleep(0.06)
                    winsound.Beep(2400, 200)
                    time.sleep(0.06)
                    winsound.Beep(2700, 240)
            except RuntimeError:
                pass
        finally:
            _GLOBAL_AUDIO_LOCK.release()

    def toggle_mute(self) -> bool:
        """Dao trang thai tat/bat tieng (Phim 'M'), tra ve trang thai muted moi."""
        self.muted = not self.muted
        if self.muted:
            self._beep_event.clear()
        return self.muted

    def trigger(self, now_ts: Optional[float] = None) -> bool:
        """
        Kich hoat phat canh bao buon ngu muc Do neu khong bi mute va da qua cooldown_sec.
        Tra ve True neu kich hoat thanh cong.
        """
        if self.muted:
            return False
        t_now = time.monotonic() if now_ts is None else float(now_ts)
        if self._last_trigger_ts is not None and (t_now - self._last_trigger_ts) < self.cooldown_sec:
            return False

        self._last_trigger_ts = t_now
        self.trigger_count += 1
        with self._kind_lock:
            self._pending_kind = "drowsy"
            if not self.dry_run:
                self._beep_event.set()
        return True

    def trigger_attention(self, now_ts: Optional[float] = None) -> bool:
        """
        Kich hoat am nhac tap trung (FACE LOST / LOOKING AWAY) tuan thu attention_cooldown_sec.
        Khong ghi de neu canh bao buon ngu muc Do dang cho phat.
        """
        if self.muted:
            return False
        t_now = time.monotonic() if now_ts is None else float(now_ts)
        if self._last_attention_ts is not None and (t_now - self._last_attention_ts) < self.attention_cooldown_sec:
            return False

        self._last_attention_ts = t_now
        self.attention_trigger_count += 1
        with self._kind_lock:
            if not (self._beep_event.is_set() and self._pending_kind == "drowsy"):
                self._pending_kind = "attention"
                if not self.dry_run:
                    self._beep_event.set()
        return True

    def reset_cooldown(self) -> None:
        """Reset moc thoi gian cooldown khi nguoi dung reset phien."""
        self._last_trigger_ts = None
        self._last_attention_ts = None

    def close(self) -> None:
        """Dung luong am thanh gon gang khi thoat ung dung."""
        self._stop_event.set()
        self._beep_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=0.5)


@lru_cache(maxsize=8)
def build_bell_chime_wav(kind: str = "break_start") -> bytes:
    """
    Tong hop chuong bao da hai am luong lon (~92% full-scale 16-bit PCM):
    - break_start: 3.30 giay (2 hoi chuong am ap bao gio nghi ngoi)
    - work_start:  3.25 giay (2 hoi chuong sang khoai bao phien hoc moi)
    - urgent_break: 1.50 giay (chuong kep canh bao buon ngu)
    """
    sample_rate = 22050
    patterns: dict[str, List[Tuple[float, float]]] = {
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
    peak_scale = 30000.0 / 1.85  # Tong bien do hoa am (1.0 + 0.55 + 0.30 = 1.85) -> ~92% PCM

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
    return buf.getvalue()


def _play_chime_worker(kind: str) -> None:
    if winsound is None:
        return
    if not _GLOBAL_AUDIO_LOCK.acquire(blocking=False):
        return
    wav_bytes = build_bell_chime_wav(kind)
    try:
        winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
    except RuntimeError:
        try:
            if kind == "work_start":
                winsound.Beep(988, 220)
                winsound.Beep(1318, 320)
            else:
                winsound.Beep(784, 220)
                winsound.Beep(1046, 320)
        except RuntimeError:
            pass
    finally:
        _GLOBAL_AUDIO_LOCK.release()


def play_pomodoro_chime_async(kind: str = "break_start", dry_run: bool = False) -> bool:
    """Phat chuong bao Pomodoro bat dong bo ra loa he thong Windows (khong chan API)."""
    if dry_run:
        return True
    if winsound is None:
        return False
    t = threading.Thread(target=_play_chime_worker, args=(kind,), name="PomodoroBellChime", daemon=True)
    t.start()
    return True
