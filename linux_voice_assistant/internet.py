"""Whether the satellite can reach the internet, checked in the background by TCP connects to fixed hosts.

Home Assistant reports a cloud speech-to-text that cannot connect only after its own timeout (120 s on 2026-11-29), so the
satellite keeps its own answer ready for the moment a wake word is heard.
"""

import logging
import socket
import threading
from collections.abc import Callable
from typing import List, Tuple

_LOGGER = logging.getLogger(__name__)

Target = Tuple[str, int]


def parse_targets(value: str) -> List[Target]:
    """`host:port` comma-separated into a list of (host, port); empty = no targets (the check is off)."""
    targets: List[Target] = []
    for item in (part.strip() for part in value.split(",")):
        if not item:
            continue
        host, sep, port = item.rpartition(":")
        if not sep or not host or not port.isdigit():
            raise ValueError(f"Internet check target must be host:port, got {item!r}")
        targets.append((host, int(port)))
    return targets


def tcp_connect(target: Target, timeout: float) -> bool:
    """Whether a TCP connection to `target` opens within `timeout` seconds."""
    try:
        with socket.create_connection(target, timeout=timeout):
            return True
    except OSError:
        return False


class InternetMonitor:
    """Online while any target accepts a TCP connection; offline after `failures_offline` checks in a row reach none.

    Starts online, so a satellite without a finished check behaves as before. No targets = always online.
    """

    def __init__(
        self,
        targets: List[Target],
        interval_s: float,
        failures_offline: int,
        timeout_s: float,
        connect: Callable[[Target, float], bool] = tcp_connect,
    ) -> None:
        self._targets = targets
        self._interval_s = interval_s
        self._failures_offline = max(1, failures_offline)
        self._timeout_s = timeout_s
        self._connect = connect
        self._failures = 0
        self._up = True
        self._stop = threading.Event()

    def is_up(self) -> bool:
        return self._up

    def check_once(self) -> None:
        if not self._targets:
            return
        reachable = any(self._connect(target, self._timeout_s) for target in self._targets)
        self._failures = 0 if reachable else self._failures + 1
        up = reachable or self._failures < self._failures_offline
        if up != self._up:
            if up:
                _LOGGER.info("Internet online")
            else:
                _LOGGER.warning("Internet offline: none of %s reachable in %d checks", self._targets, self._failures)
        self._up = up

    def start(self) -> None:
        if not self._targets:
            return
        threading.Thread(target=self._run, name="internet-monitor", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.check_once()
            self._stop.wait(self._interval_s)
