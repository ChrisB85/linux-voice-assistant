"""Loudness of the raw microphone around a wake word, logged to compare satellites that heard the same word.

Several satellites in neighbouring rooms hear one wake word and Home Assistant keeps the first one to report it, not the nearest.
This log is the measurement step before arbitration between satellites: each detection writes the level envelope of the last seconds
(raw microphone, before mic volume, auto gain and noise suppression), so the wake word's level against the room's noise can be
compared offline across satellites. Off unless --wake-metrics-seconds is set.
"""

import os
import threading
import time
import wave
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

_RATE = 16000
_FLOOR_DB = -120  # the level of digital silence: log10(0) has no value


class LevelHistory:
    """RMS level (dBFS, whole dB) of each `frame_ms` frame of the raw microphone over the last `seconds`."""

    def __init__(self, frame_ms: int, seconds: float) -> None:
        self._frame = max(1, _RATE * frame_ms // 1000)
        self._levels: Deque[int] = deque(maxlen=max(1, int(seconds * 1000 // frame_ms)))
        self._rest = np.zeros(0, dtype=np.float32)

    def add(self, samples: np.ndarray) -> None:
        """Add a block of mono float samples in [-1, 1]; a part shorter than a frame waits for the next block."""
        data = np.concatenate([self._rest, samples.astype(np.float32, copy=False)])
        whole = len(data) // self._frame * self._frame
        if whole:
            frames = data[:whole].reshape(-1, self._frame)
            rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
            for value in rms:
                self._levels.append(int(round(20 * np.log10(value))) if value > 0 else _FLOOR_DB)
        self._rest = data[whole:].copy()

    def levels(self) -> List[int]:
        """The levels, oldest first, never below the silence floor."""
        return [max(_FLOOR_DB, v) for v in self._levels]


def format_metrics(word: str, probability: Optional[float], frame_ms: int, levels: List[int]) -> str:
    """One log line per detection; `probability` is the wake word model's mean over its sliding window (None when unknown)."""
    prob = f"{probability:.3f}" if probability is not None else "-"
    return f"Wake metrics: word={word} prob={prob} frame_ms={frame_ms} levels={','.join(str(v) for v in levels)}"


DEFAULT_WORD_MS = 1000  # the wake word ends right before its detection: its loudest frame lies in this much before it
DEFAULT_NOISE_MS = 1000  # the room right before the word; earlier frames can hold the digital silence some microphones give while
# the satellite's own speaker plays (bedroom 2026-11-11: -94 dBFS instead of the radiator's -64)


def wake_level(levels: List[int], frame_ms: int, word_ms: int = DEFAULT_WORD_MS) -> Optional[float]:
    """The wake word's loudest frame (dBFS) in the last `word_ms`: unlike the SNR it does not drop when the room is loud (music in the
    bedroom on 2026-11-11 raised its noise 8 dB and gave the hallway its wake words); the satellites' microphones differ, so it needs
    each satellite's offset. None when the history is shorter than `word_ms`."""
    n_word = max(1, word_ms // frame_ms)
    return float(max(levels[-n_word:])) if len(levels) >= n_word else None


def wake_snr(levels: List[int], frame_ms: int, word_ms: int = DEFAULT_WORD_MS, noise_ms: int = DEFAULT_NOISE_MS) -> Optional[float]:
    """How much louder the wake word was than the room right before it (dB): the loudest frame of the last `word_ms` less the median
    of the `noise_ms` before them. None when the history is too short to hold both (the satellite just started)."""
    n_word, n_noise = max(1, word_ms // frame_ms), max(1, noise_ms // frame_ms)
    if len(levels) < n_word + n_noise:
        return None
    word = levels[-n_word:]
    before = sorted(levels[-(n_word + n_noise):-n_word])
    return float(max(word) - before[len(before) // 2])


class WakePeaks:
    """Each wake word model's best probability per audio chunk over the last `seconds`, below its threshold too.

    A satellite that did not detect a wake word another one claimed (arbitration) logs how close it came: on 2026-12-07 the hallway took
    "Alexa" said in the living room because the room's model stayed under its threshold, and nothing showed by how much. Written by
    the audio thread, read by the arbitration's timer thread.
    """

    def __init__(self, seconds: float, solo: Optional["SoloMisses"] = None) -> None:
        self._seconds = seconds
        self._peaks: Dict[str, Deque[Tuple[float, float, float]]] = {}
        self._lock = threading.Lock()
        self._solo = solo  # also gets every chunk, to report the peaks no satellite claimed
        self._sources: Dict[str, Any] = {}  # word -> the active wake word whose model scored it last (a weak claim wakes it)

    def add(self, word: str, t: float, probability: float, threshold: float, source: Any = None) -> None:
        """The best probability of `word` in the chunk scored at monotonic time `t`, with the threshold it had and the active wake word
        that scored it."""
        with self._lock:
            if source is not None:
                self._sources[word] = source
            peaks = self._peaks.setdefault(word, deque())
            peaks.append((t, probability, threshold))
            while peaks and peaks[0][0] < t - self._seconds:
                peaks.popleft()
        if self._solo is not None:
            self._solo.add(word, t, probability, threshold)

    def source(self, word: str) -> Any:
        """The active wake word (detection.ActiveWakeWord) that last scored `word`, or None."""
        with self._lock:
            return self._sources.get(word)

    def chunks(self, word: str, since: float, until: float) -> List[Tuple[float, float, float]]:
        """(time, probability, threshold) of every chunk of `word` scored in [since, until], oldest first."""
        with self._lock:
            return [c for c in self._peaks.get(word, ()) if since <= c[0] <= until]

    def peak(self, word: str, since: float, until: float) -> Optional[Tuple[float, float]]:
        """(probability, threshold) of the best chunk of `word` scored in [since, until]; None when the model was not fed then (a
        pipeline ran, so detection was paused) or the word is not active."""
        with self._lock:
            chunks = [(prob, threshold) for t, prob, threshold in self._peaks.get(word, ()) if since <= t <= until]
        return max(chunks) if chunks else None


NEAR_MISS_LOOKBACK_S = 1.0  # how long before a peer's claim this satellite's model may have peaked on the same word: the claims of one
# word arrive up to ~250 ms apart (2026-11-11), and the probability peaks when the word ends


NEAR_MISS_GAP_S = 0.5  # how long a word's probability stays under the floor before its peak counts as over: longer than the dip between
# the syllables, shorter than the pause before the word is said again


class SoloMisses:
    """Peaks of a wake word's probability over `floor` that stayed under the threshold, reported to `on_miss(word, probability,
    threshold, t)` once the probability has stayed under the floor for NEAR_MISS_GAP_S (or the models were not fed that long).

    On 2026-12-07 15:59 "Alexa" was said twice in the living room before the third one woke it; no satellite detected the first two, so
    no peer's claim triggered the near miss line and nothing showed how close the model came. Fed by the audio thread only.
    """

    def __init__(self, floor: float, on_miss: Callable[[str, float, float, float], None]) -> None:
        self._floor = floor
        self._on_miss = on_miss
        self._open: Dict[str, Tuple[float, float, float, float]] = {}  # word -> (best probability, its threshold, its time, last time over the floor)

    def add(self, word: str, t: float, probability: float, threshold: float) -> None:
        """The best probability of `word` in the chunk scored at monotonic time `t`, with the threshold it had."""
        if self._floor <= 0:
            return
        episode = self._open.get(word)
        if episode is not None and t - episode[3] > NEAR_MISS_GAP_S:
            del self._open[word]
            best, best_threshold, best_t, _ = episode
            if best <= best_threshold:
                self._on_miss(word, best, best_threshold, best_t)
            episode = None
        if probability < self._floor:
            return
        if episode is None or probability > episode[0]:
            self._open[word] = (probability, threshold, t, t)
        else:
            self._open[word] = episode[:3] + (t,)


def format_near_miss(word: str, probability: Optional[float], threshold: Optional[float], peer: Optional[str], peer_score: Optional[float],
                     frame_ms: int, levels: List[int]) -> str:
    """One log line per wake word this satellite did not detect: its own best probability and the levels up to the peer's claim (or up to
    its own peak, peer "-" when no satellite claimed the word), in the shape of format_metrics, so tools/wake-metrics.py reads both."""
    prob = f"{probability:.3f}" if probability is not None else "-"
    thr = f"{threshold:.3f}" if threshold is not None else "-"
    score = f"{peer_score:.1f}" if peer_score is not None else "-"
    return (f"Wake near miss: word={word} prob={prob} threshold={thr} peer={peer or '-'} peer_score={score} frame_ms={frame_ms} "
            f"levels={','.join(str(v) for v in levels)}")


TRACE_MIN_PROB = 0.05  # chunks under this probability are only counted in the trace line, not listed


def format_trace(word: str, reason: str, t: float, chunks: List[Tuple[float, float, float]], wav: Optional[str]) -> str:
    """One log line per traced wake word: the model's probability of every chunk around the event at monotonic time `t` (offsets in ms,
    chunks under TRACE_MIN_PROB only counted), its peak and when it came, and the recording of the model's input."""
    if chunks:
        best_t, best, threshold = max(chunks, key=lambda c: c[1])
        peak = f"{best:.3f}@{(best_t - t) * 1000:+.0f}ms threshold={threshold:.3f}"
        span = f"{(chunks[0][0] - t) * 1000:+.0f}..{(chunks[-1][0] - t) * 1000:+.0f}ms"
    else:
        peak, span = "- threshold=-", "-"
    probs = ",".join(f"{(c_t - t) * 1000:+.0f}:{prob:.2f}" for c_t, prob, _ in chunks if prob >= TRACE_MIN_PROB)
    return (f"Wake trace: word={word} reason={reason} peak={peak} fed={len(chunks)} span={span} probs={probs or '-'} "
            f"wav={wav or '-'}")


class WakeTrace:
    """Diagnostic trace of a wake word event (own detection, a peer's claim, a solo near miss): `seconds/2` after the event it logs the
    model's probability of every chunk in [event - seconds/2, event + seconds/2] (format_trace) and writes the model's input audio of
    that span as a WAV file to `directory`, keeping the newest `keep` files.

    On 2026-12-13 the living room scored a loud "Alexa" (-30 dBFS, 29 dB over the room) at 0.079 while the hallway detected it; the
    near miss line only shows the best chunk up to the arbitration's decision, so a peak after it, or audio the model heard wrong,
    stayed invisible. Fed by the audio thread, dumped by a timer thread. Off unless --wake-trace-seconds is set.
    """

    def __init__(self, seconds: float, directory: str, keep: int, peaks: WakePeaks, log: Callable[[str], None],
                 wall: Callable[[], float] = time.time, clock: Callable[[], float] = time.monotonic,
                 schedule: Optional[Callable[[float, Callable[[], None]], None]] = None) -> None:
        self._half = seconds / 2
        self._directory = directory
        self._keep = keep
        self._peaks = peaks
        self._log = log
        self._wall = wall
        self._clock = clock
        self._schedule = schedule or _start_timer
        self._audio: Deque[Tuple[float, bytes]] = deque()
        self._lock = threading.Lock()
        self._pending: Dict[str, float] = {}  # word -> time of the event whose trace is scheduled (one trace covers the others)

    def add(self, t: float, pcm16: bytes) -> None:
        """A chunk of the model's input (16 kHz mono 16-bit PCM) that ended at monotonic time `t`."""
        with self._lock:
            self._audio.append((t, pcm16))
            while self._audio and self._audio[0][0] < t - 2 * self._half - 1.0:
                self._audio.popleft()

    def event(self, word: str, t: float, reason: str) -> None:
        """Trace `word` around monotonic time `t`, unless a trace of the same word already covers it."""
        with self._lock:
            pending = self._pending.get(word)
            if pending is not None and abs(t - pending) < self._half:
                return
            self._pending[word] = t
        wall_t = self._wall() - (self._clock() - t)
        self._schedule(self._half + 0.1, lambda: self._dump(word, t, wall_t, reason))

    def _dump(self, word: str, t: float, wall_t: float, reason: str) -> None:
        since, until = t - self._half, t + self._half
        with self._lock:
            if self._pending.get(word) == t:
                del self._pending[word]
            audio = b"".join(pcm for c_t, pcm in self._audio if since <= c_t <= until)
        wav = None
        if audio:
            try:
                wav = self._write(word, wall_t, reason, audio)
            except OSError as err:
                self._log(f"Wake trace: cannot write the recording: {err}")
        self._log(format_trace(word, reason, t, self._peaks.chunks(word, since, until), wav))

    def _write(self, word: str, wall_t: float, reason: str, audio: bytes) -> str:
        os.makedirs(self._directory, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(wall_t)) + f".{int(wall_t * 1000) % 1000:03d}"
        safe = "".join(ch if ch.isalnum() or ch == "-" else "_" for ch in f"{word}-{reason}")
        path = os.path.join(self._directory, f"{stamp}-{safe}.wav")
        with wave.open(path, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(_RATE)
            out.writeframes(audio)
        names = sorted(n for n in os.listdir(self._directory) if n.endswith(".wav"))
        for name in names[: max(0, len(names) - self._keep)]:
            os.remove(os.path.join(self._directory, name))
        return path


def _start_timer(delay: float, fn: Callable[[], None]) -> None:
    timer = threading.Timer(delay, fn)
    timer.daemon = True
    timer.start()


SCORES = {"level": wake_level, "snr": wake_snr}  # the arbitration's score of a wake word (--arbitration-score): name -> fn(levels, frame_ms)
