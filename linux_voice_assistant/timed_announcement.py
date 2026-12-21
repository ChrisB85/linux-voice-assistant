"""
Start time of a timed announcement.

Home Assistant writes the start time of its next announcement into a one-shot text entity of every satellite and then
announces on all of them. Each satellite downloads the files, loads them paused and starts them at that time, so the
announcement plays in every room together. The clocks of the satellites are synchronized by NTP.
"""

import logging
import math
import shutil
import urllib.request
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

_LOGGER = logging.getLogger(__name__)


def parse_start(text: str) -> Optional[float]:
    """
    Read a start time written by Home Assistant.
    :param text: Unix time in seconds with a decimal part, e.g. ``"1766330000.123"``.
    :return: The time, or None when the text is empty or not a positive finite number (logged, except when empty).
    """
    if not text:
        return None
    try:
        start = float(text)
    except ValueError:
        start = math.nan
    if not math.isfinite(start) or start <= 0:
        _LOGGER.warning("Ignoring announcement start time %r: not a positive Unix time", text)
        return None
    return start


def current_start(start: Optional[float], now: float, expiry_s: float, max_lead_s: float = math.inf) -> Optional[float]:
    """
    Keep a start time only while it can still apply to the announcement that arrives now.
    :param start: Start time read from Home Assistant, or None.
    :param now: Current Unix time.
    :param expiry_s: How long after the start time it still applies.
    :param max_lead_s: How far ahead a start time may be; a later one (e.g. milliseconds instead of seconds) is ignored with a warning.
    :return: The start time, or None when there is none, it expired or it is too far ahead.
    """
    if start is None or now > start + expiry_s:
        return None
    if start > now + max_lead_s:
        _LOGGER.warning("Ignoring announcement start time %.3f: %.0f s ahead, more than %.0f s", start, start - now, max_lead_s)
        return None
    return start


def fetch_to_files(urls: List[str], directory: Path, timeout_s: float) -> List[str]:
    """
    Download the files of an announcement, so they can be loaded and started without waiting for the network.
    :param urls: HTTP(S) URLs or local paths, in playing order. Local paths are kept as they are.
    :param directory: Where the downloads go.
    :param timeout_s: Network timeout of each download.
    :return: Local paths in the same order.
    :raises OSError: A download failed (``urllib.error.URLError`` and ``HTTPError`` are subclasses).
    """
    paths: List[str] = []
    for index, url in enumerate(urls):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            paths.append(url)
            continue
        target = directory / f"{index}{Path(parsed.path).suffix}"
        with urllib.request.urlopen(url, timeout=timeout_s) as response, open(target, "wb") as file:  # nosec B310 - scheme checked above
            shutil.copyfileobj(response, file)
        paths.append(str(target))
    return paths


def join_files(paths: List[str]) -> str:
    """
    One mpv timeline playing local files back to back, for sounds that must keep their timing (chime, then speech).

    Played one after another, mpv closes and reopens the audio output between files; that gap differs per device, so
    satellites started together drift apart. An EDL timeline is one file to mpv; together with a fixed output format
    (``audio-samplerate``, ``audio-channels``) the output stays open across the segments.
    :param paths: Local file paths in playing order.
    :return: The only path unchanged, otherwise an ``edl://`` URL (segment lengths in bytes, so any path is safe).
    """
    if len(paths) == 1:
        return paths[0]
    return "edl://" + ";".join(f"%{len(path.encode())}%{path}" for path in paths)
