"""FlatSignalWatch: a microphone that still delivers blocks but only a constant noise floor (room 2026-12-06)."""

import subprocess

import numpy as np
import pytest

from linux_voice_assistant.microphone_flat import FLAT_EVENT, FlatSignalWatch, flat_event, reset_and_reopen, reset_usb_device, usb_authorized_path

RATE = 16000
BLOCK = 1024
RNG = np.random.default_rng(0)


def dead_block() -> np.ndarray:
    """The stuck Sound Blaster: noise of about -60 dBFS whose level does not move."""
    return (RNG.standard_normal(BLOCK) * 0.001).astype(np.float32)


def silent_block() -> np.ndarray:
    """Digital silence, given by healthy Sound Blasters while their own speaker plays."""
    return np.zeros(BLOCK, dtype=np.float32)


def loud_block() -> np.ndarray:
    return (RNG.standard_normal(BLOCK) * 0.03).astype(np.float32)


class Recorder:
    def __init__(self, reset_ok: bool = True) -> None:
        self.events = []
        self.resets = 0
        self.reset_ok = reset_ok

    def reset(self) -> bool:
        self.resets += 1
        return self.reset_ok

    def notify(self, state: str, spread_db: float, attempt: int) -> None:
        self.events.append((state, attempt))


def watch(rec: Recorder, window_s: float = 1.0, spread_db: float = 6.0, attempts: int = 3, with_reset: bool = True) -> FlatSignalWatch:
    return FlatSignalWatch(
        rate=RATE,
        window_s=window_s,
        min_spread_db=spread_db,
        report_after=attempts,
        reset=rec.reset if with_reset else None,
        notify=rec.notify,
        run_in_background=lambda fn: fn(),
    )


def feed(w: FlatSignalWatch, block, seconds: float) -> None:
    for _ in range(int(seconds * RATE / BLOCK) + 1):
        w.add(block())


def feed_alive(w: FlatSignalWatch, seconds: float) -> None:
    for i in range(int(seconds * RATE / BLOCK) + 1):
        w.add(loud_block() if i % 4 == 0 else dead_block())


class TestFlatSignalWatch:
    def test_flat_window_resets_and_notifies(self):
        rec = Recorder()
        w = watch(rec)
        feed(w, dead_block, 1.1)
        assert rec.resets == 1
        assert rec.events == [("reset", 1)]

    def test_varying_signal_does_nothing(self):
        rec = Recorder()
        w = watch(rec)
        feed_alive(w, 5)
        assert rec.resets == 0
        assert rec.events == []

    def test_digital_silence_counts_as_alive(self):
        # Healthy cards drop to digital zero while their own speaker plays; a dead one never does
        rec = Recorder()
        w = watch(rec)
        for i in range(int(1.1 * RATE / BLOCK) + 1):
            w.add(silent_block() if i == 3 else dead_block())
        assert rec.resets == 0

    def test_nothing_before_a_full_window(self):
        rec = Recorder()
        w = watch(rec)
        feed(w, dead_block, 0.8)
        assert rec.resets == 0

    def test_recovery_after_reset_is_reported_once(self):
        rec = Recorder()
        w = watch(rec)
        feed(w, dead_block, 1.1)
        feed_alive(w, 3)
        assert rec.events == [("reset", 1), ("recovered", 1)]

    def test_keeps_resetting_and_reports_a_lasting_failure_once(self):
        rec = Recorder()
        w = watch(rec, attempts=2)
        feed(w, dead_block, 6)
        assert rec.resets == 5  # never gives up: each of the 5 flat windows resets again
        assert rec.events == [("reset", 1), ("still_flat", 2)]

    def test_recovery_after_a_lasting_failure_reports_the_resets_made(self):
        rec = Recorder()
        w = watch(rec, attempts=2)
        feed(w, dead_block, 6)
        feed_alive(w, 2)
        assert rec.events[-1] == ("recovered", 5)

    def test_failed_reset_is_reported_once_per_episode(self):
        rec = Recorder(reset_ok=False)
        w = watch(rec, attempts=5)
        feed(w, dead_block, 3)
        assert rec.resets == 2
        assert rec.events == [("reset_failed", 1)]

    def test_without_reset_device_notifies_once_per_episode(self):
        rec = Recorder()
        w = watch(rec, with_reset=False)
        feed(w, dead_block, 4)
        feed_alive(w, 2)
        feed(w, dead_block, 3)
        assert rec.resets == 0
        assert rec.events == [("flat", 0), ("recovered", 0), ("flat", 0)]

    def test_new_episode_starts_counting_from_one(self):
        rec = Recorder()
        w = watch(rec)
        feed(w, dead_block, 1.1)
        feed_alive(w, 2)
        feed(w, dead_block, 1.1)
        assert rec.events == [("reset", 1), ("recovered", 1), ("reset", 1)]

    def test_window_zero_is_off(self):
        rec = Recorder()
        w = watch(rec, window_s=0)
        feed(w, dead_block, 3)
        assert rec.events == []


class TestResetUsbDevice:
    def test_deauthorizes_then_authorizes(self):
        calls = []
        ok = reset_usb_device("1-1", write=lambda path, value: calls.append((path, value)), sleep=lambda s: calls.append(("sleep", s)))
        assert ok
        assert [c[1] for c in calls] == ["0\n", calls[1][1], "1\n"]
        assert calls[0][0] == "/sys/bus/usb/devices/1-1/authorized"
        assert calls[1][0] == "sleep"

    def test_failed_write_returns_false(self):
        def write(path, value):
            raise subprocess.CalledProcessError(1, "sudo")

        assert not reset_usb_device("1-1", write=write, sleep=lambda s: None)


class TestResetAndReopen:
    """Mirror 2026-12-09: after the reset a second PulseAudio took the camera, LVA recorded another source for 3 hours."""

    def run(self, reset_ok: bool, back: bool):
        calls = []

        def reset() -> bool:
            calls.append("reset")
            return reset_ok

        def device_back() -> bool:
            calls.append("wait")
            return back

        ok = reset_and_reopen(reset, device_back, lambda: calls.append("reopen"))
        return ok, calls

    def test_reopens_when_device_is_back(self):
        assert self.run(True, True) == (True, ["reset", "wait", "reopen"])

    def test_device_not_back_is_a_failed_reset(self, caplog):
        assert self.run(True, False) == (False, ["reset", "wait"])
        assert "did not come back" in caplog.text

    def test_failed_reset_does_not_wait(self):
        assert self.run(False, True) == (False, ["reset"])


class TestUsbAuthorizedPath:
    @pytest.mark.parametrize("device", ["1-1", "3-1", "1-1.4", "2-1.2.3"])
    def test_valid_device(self, device):
        assert usb_authorized_path(device) == f"/sys/bus/usb/devices/{device}/authorized"

    @pytest.mark.parametrize("device", ["", "usb1", "1-1/../../x", "1-1 ", "1-1:1.0"])
    def test_invalid_device(self, device):
        with pytest.raises(ValueError):
            usb_authorized_path(device)


def test_flat_event_carries_state_spread_and_attempt():
    msg = flat_event("reset", 1.234, 2)
    assert msg.service == FLAT_EVENT and msg.is_event
    assert {d.key: d.value for d in msg.data} == {"state": "reset", "spread_db": "1.2", "attempt": "2"}
