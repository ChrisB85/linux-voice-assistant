"""Unit tests of the timed start of MpvMediaPlayer: an announcement scheduled for a time plays at that time."""

import logging
from pathlib import Path
from typing import Callable, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from linux_voice_assistant.player.state import PlayerState
from linux_voice_assistant.timed_announcement import join_files


class FakeTimer:
    """Stands in for threading.Timer: records the delay, runs only when the test fires it."""

    def __init__(self, delay: float, function: Callable[[], None]) -> None:
        self.delay = delay
        self.function = function
        self.cancelled = False

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        if not self.cancelled:
            self.function()


class Harness:
    """An MpvMediaPlayer with a mocked LibMpvPlayer, a set clock, a fake download and deferred background work."""

    def __init__(self, now: float, fetch_error: Optional[Exception] = None, output_format: Optional[dict] = None) -> None:
        self.now = now
        self.fetch_error = fetch_error
        self.fetched_dirs: List[Path] = []
        self.background: List[Callable[[], None]] = []
        self.timers: List[FakeTimer] = []
        self.lib = MagicMock()
        self.lib.state.return_value = PlayerState.IDLE
        with patch("linux_voice_assistant.mpv_player.LibMpvPlayer", return_value=self.lib) as lib_class:
            from linux_voice_assistant.mpv_player import MpvMediaPlayer

            self.player = MpvMediaPlayer(
                name="tts",
                clock=lambda: self.now,
                fetch=self.fetch,
                spawn=self.background.append,
                timer=self.make_timer,
                output_format=output_format,
            )
        self.lib_kwargs = lib_class.call_args.kwargs

    def fetch(self, urls: List[str], directory: Path, timeout_s: float) -> List[str]:  # pylint: disable=unused-argument
        if self.fetch_error is not None:
            raise self.fetch_error
        self.fetched_dirs.append(directory)
        paths = []
        for index, _url in enumerate(urls):
            path = directory / f"{index}.mp3"
            path.write_bytes(b"audio")
            paths.append(str(path))
        return paths

    def make_timer(self, delay: float, function: Callable[[], None]) -> FakeTimer:
        timer = FakeTimer(delay, function)
        self.timers.append(timer)
        return timer

    def run_background(self) -> None:
        while self.background:
            self.background.pop(0)()

    def played(self):
        return [(c.args[0], c.kwargs.get("stop_first")) for c in self.lib.play.call_args_list]


URLS = ["http://ha/chime.flac", "http://ha/tts.mp3"]


def test_timed_play_loads_paused_and_resumes_at_start_minus_delay():
    h = Harness(now=1000.0)
    h.player.schedule_next_play(1003.0, output_delay_s=0.2, fetch_timeout_s=10.0)
    h.player.play(URLS, done_callback=MagicMock())
    h.run_background()

    assert h.played() == [(join_files([str(h.fetched_dirs[0] / "0.mp3"), str(h.fetched_dirs[0] / "1.mp3")]), True)]
    h.lib.resume.assert_not_called()
    assert h.timers[0].delay == pytest.approx(2.8)
    h.timers[0].fire()
    h.lib.resume.assert_called_once()


def test_timed_play_late_resumes_immediately(caplog):
    h = Harness(now=1005.0)
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    with caplog.at_level(logging.INFO):
        h.player.play(URLS)
        h.run_background()

    h.lib.resume.assert_called_once()
    assert not h.timers
    assert "late by 2000 ms" in caplog.text


def test_timed_play_fetch_error_plays_original_urls(caplog):
    h = Harness(now=1000.0, fetch_error=OSError("connection refused"))
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS)
    h.run_background()

    assert h.played() == [(URLS[0], False)]
    assert not h.timers
    assert "connection refused" in caplog.text


def test_stop_before_start_cancels_timed_play():
    h = Harness(now=1000.0)
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS)
    h.run_background()
    h.player.stop()
    h.timers[0].fire()

    assert h.timers[0].cancelled
    h.lib.resume.assert_not_called()


def test_stop_during_download_drops_the_downloaded_files():
    h = Harness(now=1000.0)
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS)
    h.player.stop()
    h.run_background()

    assert h.played() == []
    assert not h.timers
    assert not h.fetched_dirs[0].exists()


def test_a_new_play_during_download_replaces_the_timed_one():
    h = Harness(now=1000.0)
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS)
    h.player.play(["http://ha/reply.mp3"])
    h.run_background()

    assert h.played() == [("http://ha/reply.mp3", False)]
    assert not h.timers


def test_next_play_without_schedule_is_unchanged():
    h = Harness(now=1000.0)
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS)
    h.run_background()
    h.player.play(["http://ha/reply.mp3"])

    assert h.played()[-1] == ("http://ha/reply.mp3", False)
    assert not h.background


def test_files_are_removed_when_the_playlist_ends():
    h = Harness(now=1000.0)
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS)
    h.run_background()
    h.timers[0].fire()
    h.lib.play.call_args.kwargs["done_callback"]()  # the joined file (chime and speech) done

    assert not h.fetched_dirs[0].exists()


def test_clear_schedule_drops_an_unused_schedule():
    h = Harness(now=1000.0)
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.clear_schedule()
    h.player.play(["http://ha/reply.mp3"])

    assert h.played() == [("http://ha/reply.mp3", False)]
    assert not h.background


def test_a_sound_still_playing_does_not_start_the_announcement_early():
    # review 2026-12-21: a mute/volume sound without a callback kept playing; its end popped the announcement URL and streamed it at once
    h = Harness(now=1000.0)
    h.lib.state.return_value = PlayerState.PLAYING
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS)
    h.lib.stop.assert_called_once_with(for_replacement=True)
    h.player._on_track_finished()  # the old sound ends during the download

    h.lib.state.return_value = PlayerState.IDLE
    h.run_background()
    assert h.played() == [(join_files([str(h.fetched_dirs[0] / "0.mp3"), str(h.fetched_dirs[0] / "1.mp3")]), True)]


def test_any_download_error_plays_the_original_urls():
    # review 2026-12-21: http.client.IncompleteRead is not an OSError and killed the download thread: silence, music stayed ducked
    h = Harness(now=1000.0, fetch_error=ValueError("IncompleteRead"))
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS)
    h.run_background()

    assert h.played() == [(URLS[0], False)]


def test_chime_and_speech_play_as_one_file_in_a_fixed_output_format():
    # 2026-12-21: played one after another, mpv closed and reopened the audio output between chime and speech; the gap
    # differed per device (Bluetooth most), so the speech drifted apart although the chime started together. The fixed format
    # belongs to the player (not to the file: restored at its end, it cut the end of the speech)
    output = {"audio-samplerate": "48000", "audio-channels": "stereo"}
    h = Harness(now=1000.0, output_format=output)
    done = MagicMock()
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(URLS, done_callback=done)
    h.run_background()

    assert h.lib_kwargs["output_format"] == output
    assert h.lib.play.call_count == 1
    assert "options" not in h.lib.play.call_args.kwargs
    h.timers[0].fire()
    h.lib.play.call_args.kwargs["done_callback"]()
    done.assert_called_once()
    assert h.lib.play.call_count == 1


def test_a_single_timed_file_plays_as_it_is():
    h = Harness(now=1000.0, output_format={"audio-samplerate": "48000"})
    h.player.schedule_next_play(1003.0, output_delay_s=0.0, fetch_timeout_s=10.0)
    h.player.play(["http://ha/tts.mp3"])
    h.run_background()

    assert h.played() == [(str(h.fetched_dirs[0] / "0.mp3"), True)]
