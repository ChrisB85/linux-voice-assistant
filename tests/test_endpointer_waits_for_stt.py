"""The endpointer ends a stream only after Home Assistant started STT on it.

2026-12-13 23:14: Home Assistant answered a wake word with RUN_START 8.7 s late (a second satellite woke as well). LVA had
been streaming since the wake word, and its 2 s listen timeout ("No speech, HA VAD did not start") sent the end of audio
at 2.1 s: Home Assistant got "Puść radio" and lost "w sypialni i łazience". HA's VAD cannot start before HA starts STT,
so until STT_START neither the silence timeout nor the short-burst end may fire.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from aioesphomeapi.api_pb2 import VoiceAssistantAudio
from aioesphomeapi.model import VoiceAssistantEventType

from linux_voice_assistant.endpointer import ShortBurstEndpointer
from linux_voice_assistant.pipeline import StandardPipeline
from linux_voice_assistant.pipeline.wake_word_verification import WakeWordVerificationPipeline

BLOCK_S = 1024 / 16000


def block(rms: int) -> bytes:
    return np.full(1024, rms, dtype="<i2").tobytes()


def _pipeline(cls):
    p = cls.__new__(cls)
    p.state = SimpleNamespace(muted=False, follow_up_timeout=5, listen_timeout=2)
    p.send_messages = MagicMock()
    p._connection = SimpleNamespace(send_messages=p.send_messages)
    p._followup_stream = False
    p._is_streaming_audio = False
    p._run_requested = False
    p._run_aborted = False
    p._vad_started = False
    p._endpointer = ShortBurstEndpointer()
    p._ep_streaming = False
    p._pipeline_active = False
    p._wake_word_audio = []
    p._verification_wanted = lambda: False
    return p


def _ends(p) -> int:
    return sum(1 for c in p.send_messages.call_args_list for m in c.args[0] if isinstance(m, VoiceAssistantAudio) and m.end)


def _feed(p, rms: int, seconds: float) -> None:
    for _ in range(int(round(seconds / BLOCK_S))):
        p.handle_audio(block(rms))


PIPELINES = [StandardPipeline, WakeWordVerificationPipeline]


@pytest.mark.parametrize("cls", PIPELINES)
def test_no_end_while_home_assistant_has_not_started_stt(cls):
    p = _pipeline(cls)
    p._request_run("Alexa")
    _feed(p, 30, 8.0)  # Home Assistant is late: silence well past the 2 s listen timeout
    assert _ends(p) == 0 and p._is_streaming_audio


@pytest.mark.parametrize("cls", PIPELINES)
def test_short_word_before_stt_start_does_not_end_the_stream(cls):
    p = _pipeline(cls)
    p._request_run("Alexa")
    _feed(p, 30, 1.0)
    _feed(p, 700, 0.3)  # "Puść radio", then a pause before "w sypialni"
    _feed(p, 30, 2.0)
    assert _ends(p) == 0


@pytest.mark.parametrize("cls", PIPELINES)
def test_listen_timeout_counts_from_stt_start(cls):
    p = _pipeline(cls)
    p._request_run("Alexa")
    _feed(p, 30, 5.0)
    p.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_START, {})
    _feed(p, 30, 1.5)
    assert _ends(p) == 0  # 1.5 s after STT_START: still listening
    _feed(p, 30, 1.0)
    assert _ends(p) == 1  # past 2 s after STT_START: the silent stream ends


@pytest.mark.parametrize("cls", PIPELINES)
def test_every_run_waits_for_its_own_stt_start(cls):
    p = _pipeline(cls)
    p._request_run("Alexa")
    p.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_START, {})
    _feed(p, 30, 3.0)
    assert _ends(p) == 1
    p.send_messages.reset_mock()
    p._request_run("")  # the next run (a follow-up) must not inherit the previous run's STT_START
    _feed(p, 30, 6.0)
    assert _ends(p) == 0


def test_endpointer_alone_is_open_by_default():
    ep = ShortBurstEndpointer(no_speech_s=2.0)
    assert any(ep.feed(block(30), False) for _ in range(int(3.0 / BLOCK_S)))
