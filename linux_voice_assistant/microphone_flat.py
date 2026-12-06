"""
Detecting a microphone that delivers audio whose level does not move, and resetting its USB device.

On 2026-12-06 the Sound Blaster of the satellite `room` kept delivering blocks for about 9.5 hours, but only a constant
noise floor of -60 dBFS: the level of 0.1 s frames stayed within 1 dB, even while its own speaker played. The read
watchdog in ``microphone.py`` saw nothing wrong, because reads finished in time, and no wake word was detected. Removing
and re-adding the USB device (``authorized`` 0, then 1) brought the microphone back without restarting LVA; the
``ReconnectingRecorder`` follows the new audio source by itself.

A working microphone always moves: a quiet room changed by several dB within a second (wake metrics at night), and
the Sound Blasters drop to digital silence for 0.3 s when their own speaker starts playing. ``FlatSignalWatch`` takes
the level of every recorded block and, after each window of audio, compares the loudest and the quietest block. A
spread below the threshold counts as a stuck microphone. Time is counted in recorded audio, not on the clock, so a
paused process does not fill a window.
"""

import logging
import re
import subprocess
import threading
import time
from typing import Callable, Optional

import numpy as np
from aioesphomeapi.api_pb2 import HomeassistantActionRequest, HomeassistantServiceMap  # type: ignore[attr-defined]  # pylint: disable=no-name-in-module

_LOGGER = logging.getLogger(__name__)

FLAT_EVENT = "esphome.lva_microphone_flat"
"""Home Assistant event for every change of the watch, with ``state``, ``spread_db`` and ``attempt`` in its data."""

_FLOOR_DB = -100.0  # level of digital silence
_USB_DEVICE = re.compile(r"^\d+-\d+(\.\d+)*$")  # sysfs name of a USB device (not of one of its interfaces)
_REAUTHORIZE_DELAY_S = 2.0  # time the kernel gets to remove the device before it is added again


def usb_authorized_path(device: str) -> str:
    """
    Path of the ``authorized`` attribute of a USB device.
    :param device: sysfs name of the device, for example ``1-1`` or ``1-1.4``.
    :raises ValueError: If the name is not a USB device name.
    """
    if not _USB_DEVICE.match(device):
        raise ValueError(f"Not a USB device name like 1-1 or 1-1.4: {device!r}")
    return f"/sys/bus/usb/devices/{device}/authorized"


def _write_as_root(path: str, value: str) -> None:
    subprocess.run(["sudo", "-n", "tee", path], input=value.encode(), stdout=subprocess.DEVNULL, check=True, timeout=10)


def reset_usb_device(device: str, write: Callable[[str, str], None] = _write_as_root, sleep: Callable[[float], None] = time.sleep) -> bool:
    """
    Remove a USB device from the system and add it again, which restarts its firmware the way replugging does, but
    without cutting its power.
    :param device: sysfs name of the device, see :func:`usb_authorized_path`.
    :param write: Writes a value to a sysfs file as root.
    :param sleep: Waits the given seconds.
    :return: Whether both writes succeeded.
    """
    path = usb_authorized_path(device)
    try:
        write(path, "0\n")
        sleep(_REAUTHORIZE_DELAY_S)
        write(path, "1\n")
    except (OSError, subprocess.SubprocessError) as err:
        _LOGGER.error("Resetting USB device %s failed: %s", device, err)
        return False
    _LOGGER.warning("USB device %s reset", device)
    return True


def flat_event(state: str, spread_db: float, attempt: int) -> HomeassistantActionRequest:
    """
    The Home Assistant event for one event of :class:`FlatSignalWatch`.
    :param state: Event name, see :class:`FlatSignalWatch`.
    :param spread_db: Level spread of the window that caused it.
    :param attempt: Reset attempt it belongs to.
    """
    data = {"state": state, "spread_db": f"{spread_db:.1f}", "attempt": str(attempt)}
    return HomeassistantActionRequest(service=FLAT_EVENT, is_event=True, data=[HomeassistantServiceMap(key=k, value=v) for k, v in data.items()])


def _start_thread(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, name="microphone-reset", daemon=True).start()


class FlatSignalWatch:
    """
    Watches the level of the recorded audio and resets the microphone when it stops moving.

    Fed by the audio thread. One flat window starts an episode: each flat window resets the device, up to
    ``max_resets`` times, then the watch gives up and reports it once. The first window that moves ends the episode.
    Without a reset function the watch only reports the start and the end of each episode.

    Events passed to ``notify(state, spread_db, attempt)``: ``reset`` and ``reset_failed`` (attempt 1 to max_resets),
    ``gave_up`` (after the last attempt), ``flat`` (no reset function, attempt 0) and ``recovered`` (attempt = resets
    made in the episode).
    """

    def __init__(
        self,
        rate: int,
        window_s: float,
        min_spread_db: float,
        max_resets: int,
        reset: Optional[Callable[[], bool]],
        notify: Callable[[str, float, int], None],
        run_in_background: Callable[[Callable[[], None]], None] = _start_thread,
    ) -> None:
        """
        :param rate: Sample rate of the recorded audio.
        :param window_s: Seconds of recorded audio per check; 0 turns the watch off.
        :param min_spread_db: Smallest difference between the loudest and the quietest block of a working microphone.
        :param max_resets: Resets per episode before the watch gives up.
        :param reset: Resets the microphone and tells whether that succeeded, or None to only report.
        :param notify: Receives every event of the watch.
        :param run_in_background: Runs the reset outside the audio thread.
        """
        self._window_samples = int(window_s * rate)
        self._min_spread_db = min_spread_db
        self._max_resets = max(0, max_resets)
        self._reset = reset
        self._notify = notify
        self._run_in_background = run_in_background
        self._samples = 0
        self._loudest = _FLOOR_DB
        self._quietest = 0.0
        self._in_episode = False
        self._resets = 0
        self._gave_up = False

    def add(self, samples: np.ndarray) -> None:
        """
        Add a block of mono float samples in [-1, 1].
        :param samples: The block, before any gain or processing.
        """
        if self._window_samples <= 0 or len(samples) == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        level = max(_FLOOR_DB, 20 * np.log10(rms)) if rms > 0 else _FLOOR_DB
        self._loudest = max(self._loudest, level)
        self._quietest = min(self._quietest, level)
        self._samples += len(samples)
        if self._samples >= self._window_samples:
            spread = self._loudest - self._quietest
            self._samples, self._loudest, self._quietest = 0, _FLOOR_DB, 0.0
            self._check(spread)

    def _check(self, spread: float) -> None:
        if spread >= self._min_spread_db:
            if spread < 2 * self._min_spread_db:
                _LOGGER.info("Microphone level spread %.1f dB, close to the stuck threshold %.1f dB", spread, self._min_spread_db)
            if self._in_episode:
                _LOGGER.warning("Microphone level moves again (spread %.1f dB) after %d reset(s)", spread, self._resets)
                self._notify("recovered", spread, self._resets)
                self._in_episode, self._resets, self._gave_up = False, 0, False
            return

        first = not self._in_episode
        self._in_episode = True
        if self._reset is None:
            if first:
                _LOGGER.error("Microphone stuck: level spread %.1f dB < %.1f dB, no USB device to reset", spread, self._min_spread_db)
                self._notify("flat", spread, 0)
            return
        if self._resets < self._max_resets:
            self._resets += 1
            attempt = self._resets
            _LOGGER.error("Microphone stuck: level spread %.1f dB < %.1f dB, reset %d of %d", spread, self._min_spread_db, attempt, self._max_resets)
            reset = self._reset

            def run() -> None:
                self._notify("reset" if reset() else "reset_failed", spread, attempt)

            self._run_in_background(run)
        elif not self._gave_up:
            self._gave_up = True
            _LOGGER.error("Microphone still stuck after %d reset(s), giving up until its level moves", self._max_resets)
            self._notify("gave_up", spread, self._max_resets)
