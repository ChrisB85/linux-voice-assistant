# mpv_player.py
import logging
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Union

from .peer_ducking import PEER_CONVERSATION_OWNER
from .player.libmpv import LibMpvPlayer
from .player.state import PlayerState
from .timed_announcement import fetch_to_files, join_files

_DUCK_OWNERS = ("conversation", "timer", "announce", "media_announcement", PEER_CONVERSATION_OWNER)
_DUCK_MODES = ("duck", "pause")


@dataclass(frozen=True)
class _Schedule:
    """When the next playback starts (see :meth:`MpvMediaPlayer.schedule_next_play`)."""

    start_at: float
    output_delay_s: float
    fetch_timeout_s: float


class MpvMediaPlayer:
    """
    Linux Voice Assistant MediaPlayer implementation based on libmpv.

    This class provides the MediaPlayer interface expected by LVA and
    delegates all playback logic to LibMpvPlayer.
    """

    def __init__(
        self,
        device: str | None = None,
        name: str = "mpv",
        duck_mode: str = "duck",
        clock: Callable[[], float] = time.time,
        fetch: Callable[[List[str], Path, float], List[str]] = fetch_to_files,
        spawn: Optional[Callable[[Callable[[], None]], None]] = None,
        timer: Callable[[float, Callable[[], None]], Any] = threading.Timer,
        output_format: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        :param device: mpv audio device name, None for the default.
        :param name: Name of the player in the log, for example ``music`` or ``tts``.
        :param duck_mode: ``duck`` lowers the volume while ducked, ``pause`` pauses playback and resumes it afterwards.
        :param clock: Unix time, for a scheduled start.
        :param fetch: Downloads the files of a scheduled playback.
        :param spawn: Runs the download of a scheduled playback, by default in a daemon thread.
        :param timer: Creates the timer that starts a scheduled playback (``threading.Timer`` interface).
        :param output_format: mpv options fixing the output format of the player (``audio-samplerate``, ``audio-channels``);
            a scheduled playback of several files plays them as one timeline (:func:`join_files`), which keeps the output
            open between them only in a fixed format.
        :raises ValueError: If the duck mode is not a known one.
        """
        if duck_mode not in _DUCK_MODES:
            raise ValueError(f"Unknown duck mode {duck_mode!r}, expected one of {_DUCK_MODES}")
        self._log = logging.getLogger(f"{self.__class__.__name__}[{name}]")
        self._player = LibMpvPlayer(device=device, name=name, output_format=output_format)
        self._done_callback: Optional[Callable[[], None]] = None
        self._done_on_supersede = False
        self._playlist: List[str] = []
        self._duck_lock = threading.Lock()
        self._duck_owners: Set[str] = set()
        self._duck_mode = duck_mode
        self._paused_by_duck = False
        self._clock = clock
        self._fetch = fetch
        self._spawn = spawn or (lambda work: threading.Thread(target=work, name=f"{name}-timed", daemon=True).start())
        self._make_timer = timer
        self._timed_lock = threading.Lock()
        self._schedule: Optional[_Schedule] = None
        self._timed_generation = 0
        self._timed_timer: Any = None
        self._timed_dir: Optional[Path] = None
        self._timed_pending = False  # a scheduled playback is downloading: an end of an earlier track must not finish it

        self._log.debug("MpvMediaPlayer initialized (device=%s, duck mode=%s)", device, duck_mode)

    def play(
        self,
        url: Union[str, List[str]],
        done_callback: Optional[Callable[[], None]] = None,
        stop_first: bool = False,
        done_on_supersede: bool = False,
    ) -> None:
        """
        Play a media URL.
        :param url: Media URL or list of URLs for sequential playback.
        :param done_callback: Optional callback invoked when playback finishes.
        :param stop_first: Kept for API compatibility.
        :param done_on_supersede: Also invoke ``done_callback`` when a later ``play()`` replaces this playback.
            By default a replaced playback drops its callback. That includes a playback that already ended
            and only waits for its audio to drain.
        """
        # Handle single URL vs list
        if isinstance(url, str):
            urls = [url]
        else:
            urls = list(url)  # Copy the list

        if not urls:
            self._log.warning("play() called with empty URL list")
            return

        # Track is changing - stop if needed
        superseded: Optional[Callable[[], None]] = None
        if self._done_callback is not None:
            if self._player.state() != PlayerState.IDLE:
                self._log.debug("Stopping active playback before starting new media")
                self._player.stop(for_replacement=True)
            if self._done_on_supersede:
                superseded = self._done_callback
            else:
                self._log.info("Dropping done_callback %s of the replaced playback", getattr(self._done_callback, "__name__", self._done_callback))
            self._done_callback = None

        self._log.info("Playing %d URL(s): %s", len(urls), urls[0])
        self._release_pause_by_duck()
        self._cancel_timed()

        # Store playlist and callback
        self._playlist = urls
        self._done_callback = done_callback
        self._done_on_supersede = done_on_supersede

        schedule, self._schedule = self._schedule, None
        if schedule is not None:
            if self._player.state() != PlayerState.IDLE:
                # A sound without a callback (mute, volume step) may still play: its end would start the announcement unscheduled
                self._player.stop(for_replacement=True)
            self._playlist = []  # filled by the download, so nothing starts the announcement before it
            self._play_timed(urls, schedule)
        else:
            # Start playing first URL
            next_url = self._playlist.pop(0)
            self._player.play(next_url, done_callback=self._on_track_finished, stop_first=stop_first)

        if superseded is not None:
            self._log.debug("Invoking done_callback of the replaced playback")
            try:
                superseded()
            except Exception as e:
                self._log.exception("Error in done_callback: %s", e)

    def _on_track_finished(self) -> None:
        """Called when a track finishes - plays next or invokes done callback."""
        if self._timed_pending:
            self._log.debug("Ignoring the end of an earlier track while a timed announcement downloads")
            return
        if self._playlist:
            # More tracks to play
            next_url = self._playlist.pop(0)
            self._log.debug("Playing next URL from playlist: %s", next_url)
            self._player.play(next_url, done_callback=self._on_track_finished, stop_first=False)
        else:
            # Playlist finished
            self._remove_timed_files()
            callback = self._done_callback
            self._done_callback = None

            if callback:
                self._log.debug("Playlist finished, invoking done_callback")
                try:
                    callback()
                except Exception as e:
                    self._log.exception("Error in done_callback: %s", e)

    def schedule_next_play(self, start_at: float, output_delay_s: float, fetch_timeout_s: float) -> None:
        """
        Let the next :meth:`play` start at a given time instead of at once, so several players start it together.

        The next ``play`` downloads its files, loads the first one paused and resumes it ``output_delay_s`` before
        ``start_at``. Started late, it resumes at once. A failed download plays the original URLs at once.
        :param start_at: Unix time at which the sound is heard.
        :param output_delay_s: How long the audio output takes from resume until the sound is heard.
        :param fetch_timeout_s: Network timeout of each download.
        """
        self._schedule = _Schedule(start_at, output_delay_s, fetch_timeout_s)

    def clear_schedule(self) -> None:
        """Drop a schedule that no :meth:`play` took, so it cannot delay a later playback."""
        self._schedule = None

    def _play_timed(self, urls: List[str], schedule: _Schedule) -> None:
        """Download in the background, then load paused and start at the scheduled time."""
        with self._timed_lock:
            self._timed_generation += 1
            generation = self._timed_generation
            directory = Path(tempfile.mkdtemp(prefix="lva-announcement-"))
            self._timed_dir = directory
            self._timed_pending = True

        def prepare() -> None:
            try:
                paths = self._fetch(urls, directory, schedule.fetch_timeout_s)
            except Exception as err:  # pylint: disable=broad-exception-caught  # any failure must still play the announcement
                self._log.warning("Timed announcement: download failed (%r), playing it now", err)
                paths = []
            with self._timed_lock:
                if generation != self._timed_generation:
                    shutil.rmtree(directory, ignore_errors=True)
                    return
                self._timed_pending = False
                if not paths:
                    self._playlist = urls[1:]
                    self._player.play(urls[0], done_callback=self._on_track_finished, stop_first=False)
                    return
                # chime and speech as one timeline: between separate files mpv reopens the output, a gap that differs per device
                self._playlist = []
                if len(paths) > 1:
                    self._player.play(join_files(paths), done_callback=self._on_track_finished, stop_first=True)
                else:
                    self._player.play(paths[0], done_callback=self._on_track_finished, stop_first=True)
                resume_at = schedule.start_at - schedule.output_delay_s
                wait = resume_at - self._clock()
                if wait <= 0:
                    self._log.info("Timed announcement late by %.0f ms (start %.3f, output delay %.0f ms)", -wait * 1000, schedule.start_at, schedule.output_delay_s * 1000)
                    self._player.resume()
                    return
                self._timed_timer = self._make_timer(wait, lambda: self._start_timed(generation, resume_at, schedule))
                self._timed_timer.start()

        self._spawn(prepare)

    def _start_timed(self, generation: int, resume_at: float, schedule: _Schedule) -> None:
        with self._timed_lock:
            if generation != self._timed_generation:
                return
            self._timed_timer = None
            self._log.info(
                "Timed announcement started %.0f ms after its time (start %.3f, output delay %.0f ms)",
                (self._clock() - resume_at) * 1000,
                schedule.start_at,
                schedule.output_delay_s * 1000,
            )
            self._player.resume()

    def _cancel_timed(self) -> None:
        """Drop a scheduled start that has not happened yet and the files of an earlier scheduled playback."""
        with self._timed_lock:
            self._timed_generation += 1
            self._timed_pending = False
            if self._timed_timer is not None:
                self._timed_timer.cancel()
                self._timed_timer = None
        self._remove_timed_files()

    def _remove_timed_files(self) -> None:
        with self._timed_lock:
            directory, self._timed_dir = self._timed_dir, None
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)

    def pause(self) -> None:
        """Pause playback."""
        self._log.debug("pause() called")
        self._release_pause_by_duck()
        self._player.pause()

    def resume(self) -> None:
        """Resume playback."""
        self._log.debug("resume() called")
        self._release_pause_by_duck()
        self._player.resume()

    def stop(self) -> None:
        """Stop playback and invoke the done callback if present."""
        self._log.debug("stop() called")
        self._release_pause_by_duck()
        self._cancel_timed()

        self._player.stop()

        if self._done_callback:
            self._log.debug("Invoking done_callback due to stop()")
            try:
                self._done_callback()
            finally:
                self._done_callback = None

    @property
    def is_playing(self) -> bool:
        """Check if the player is currently playing or paused."""
        state = self._player.state()
        return state in (PlayerState.PLAYING, PlayerState.PAUSED, PlayerState.LOADING)

    @property
    def is_paused(self) -> bool:
        """Check if the player is currently paused. A pause that only serves ducking does not count."""
        return self._player.state() == PlayerState.PAUSED and not self._paused_by_duck

    def set_volume(self, volume: float) -> None:
        """
        Set playback volume.
        :param volume: Volume in percent (0.0-100.0).
        """
        self._player.set_volume(volume)

    def duck(self, owner: str, factor: float = 0.5) -> None:
        """
        Temporarily reduce volume, or pause playback in ``pause`` mode.
        :param owner: Who asks: ``conversation``, ``timer``, ``announce``, ``media_announcement`` or ``peer_conversation``. The volume is restored when every owner has called :meth:`unduck`.
        :param factor: Volume multiplier (0.0-1.0), not used in ``pause`` mode.
        :raises ValueError: If the owner is not a known one.
        """
        self._check_duck_owner(owner)
        with self._duck_lock:
            self._duck_owners.add(owner)
            self._log.debug("Duck requested by %s, factor %.2f (owners: %s)", owner, factor, sorted(self._duck_owners))
            if self._duck_mode == "pause":
                if self._player.state() == PlayerState.PLAYING and not self._paused_by_duck:
                    self._log.debug("Pausing instead of ducking")
                    self._paused_by_duck = True
                    self._player.pause()
            else:
                self._player.duck(factor)

    def unduck(self, owner: str) -> None:
        """
        Restore volume (or resume playback in ``pause`` mode) after ducking, once no owner wants it ducked any more.
        :param owner: The owner that called :meth:`duck`.
        :raises ValueError: If the owner is not a known one.
        """
        self._check_duck_owner(owner)
        with self._duck_lock:
            self._duck_owners.discard(owner)
            if self._duck_owners:
                self._log.debug("Unduck by %s, stays ducked for %s", owner, sorted(self._duck_owners))
            else:
                self._log.debug("Unduck by %s, no owner left", owner)
                if self._duck_mode == "pause":
                    if self._paused_by_duck:
                        self._paused_by_duck = False
                        if self._player.state() == PlayerState.PAUSED:
                            self._log.debug("Resuming playback paused for ducking")
                            self._player.resume()
                else:
                    self._player.unduck()

    def _release_pause_by_duck(self) -> None:
        """A command from outside takes over a pause that only served ducking, so the unduck does not undo it."""
        with self._duck_lock:
            self._paused_by_duck = False

    def _check_duck_owner(self, owner: str) -> None:
        if owner not in _DUCK_OWNERS:
            raise ValueError(f"Unknown duck owner {owner!r}, expected one of {_DUCK_OWNERS}")
