"""A cut-off TTS response must leave a trace in the journal at the default INFO level."""

import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from linux_voice_assistant.player.libmpv import LibMpvPlayer
from linux_voice_assistant.player.state import PlayerState
from linux_voice_assistant.pipeline import StandardPipeline

from .unit.conftest import make_state


def _pipeline(tmp_path) -> StandardPipeline:
    # Stopping moved into the voice pipeline with upstream #730
    return StandardPipeline(make_state(tmp_path), MagicMock())


def _player() -> LibMpvPlayer:
    player = LibMpvPlayer.__new__(LibMpvPlayer)
    player._log = logging.getLogger("LibMpvPlayer")
    player._state = PlayerState.PLAYING
    player._state_lock = threading.Lock()
    player._done_callback = None
    return player


def test_stopping_tts_logs_at_info(tmp_path, caplog):
    pipeline = _pipeline(tmp_path)
    with caplog.at_level(logging.INFO):
        pipeline.stop_listening()

    assert any(r.levelno == logging.INFO and "Pipeline stopped manually" in r.getMessage() for r in caplog.records)


def test_end_of_file_logs_its_reason_at_info(caplog):
    player = _player()
    with caplog.at_level(logging.INFO):
        player._on_end_file(SimpleNamespace(data=SimpleNamespace(reason=2)))

    assert any(r.levelno == logging.INFO and "reason=2" in r.getMessage() for r in caplog.records)
