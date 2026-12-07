"""Tests for the log line of a wake word no satellite detected (__main__._log_solo_miss)."""

import logging
import time

from linux_voice_assistant.__main__ import _log_solo_miss
from linux_voice_assistant.arbitration import Arbiter
from linux_voice_assistant.wake_metrics import LevelHistory

from .conftest import make_state


class _Peers(Arbiter):
    def __init__(self, claimed):
        super().__init__("room", [], 0.3)
        self._claimed = claimed

    def peer_claimed(self, word, since, until):
        return self._claimed


def _log(caplog, arbiter):
    state = make_state(wake_metrics_frame_ms=20, wake_metrics_seconds=3.0, arbiter=arbiter)
    with caplog.at_level(logging.INFO):
        _log_solo_miss(state, LevelHistory(20, 3.0), "Alexa", 0.873, 0.92, time.monotonic())
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Wake near miss")]


def test_a_word_nobody_claimed_is_logged_with_peer_dash(caplog):
    assert [line.split(" frame_ms")[0] for line in _log(caplog, None)] == [
        "Wake near miss: word=Alexa prob=0.873 threshold=0.920 peer=- peer_score=-"]


def test_a_word_a_peer_claimed_is_left_to_the_peer_near_miss_line(caplog):
    assert _log(caplog, _Peers(claimed=True)) == []
    assert len(_log(caplog, _Peers(claimed=False))) == 1
