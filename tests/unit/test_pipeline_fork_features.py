"""Fork features that live in the voice pipeline work in every pipeline (standard and wake word verification).

Upstream #730 moved the conversation out of the satellite into ``pipeline/``; the fork's no-internet sound, LVA-side
endpointer, follow-up wake word hint and duplicate wake-up log were ported into both pipelines.
"""

from unittest.mock import MagicMock

import pytest
from aioesphomeapi.api_pb2 import VoiceAssistantAnnounceRequest, VoiceAssistantAudio  # type: ignore[attr-defined]
from aioesphomeapi.model import VoiceAssistantEventType

from linux_voice_assistant.entity import OneShotTextEntity
from linux_voice_assistant.pipeline import StandardPipeline
from linux_voice_assistant.pipeline.wake_word_verification import WakeWordVerificationPipeline

from .conftest import make_state


@pytest.fixture(name="pipeline", params=["standard", "wake_word_verification"])
def pipeline_fixture(request, tmp_path):
    state = make_state(tmp_path)
    if request.param == "standard":
        pipeline = StandardPipeline(state, MagicMock())
    else:
        pipeline = WakeWordVerificationPipeline(state, MagicMock(), lambda: False)
    pipeline._emit = MagicMock()  # type: ignore[method-assign]
    return pipeline


def _sent(pipeline):
    return [m for c in pipeline._connection.send_messages.call_args_list for m in c.args[0]]


def test_no_internet_plays_the_sound_and_starts_no_run(pipeline):
    pipeline.state.internet_up = lambda: False
    pipeline.state.no_internet_sound = "/sounds/no_internet.flac"

    pipeline.wakeup(MagicMock(wake_word="Alexa"))

    assert pipeline.state.tts_player.play.call_args.args[0] == "/sounds/no_internet.flac"
    assert not _sent(pipeline)
    assert pipeline.active
    pipeline.state.tts_player.play.call_args.kwargs["done_callback"]()
    assert not pipeline.active


def test_no_link_starts_nothing_without_a_sound(pipeline):
    pipeline.state.link_up = lambda: False
    pipeline.state.no_internet_sound = ""

    pipeline.wakeup(MagicMock(wake_word="Alexa"))

    pipeline.state.tts_player.play.assert_not_called()
    assert not _sent(pipeline)
    assert not pipeline.active


def test_silent_listening_is_ended_by_the_endpointer(pipeline):
    pipeline.state.listen_timeout = 1.5
    pipeline._is_streaming_audio = True
    silence = bytes(2048)  # 64 ms of 16 kHz 16-bit silence

    for _ in range(40):
        pipeline.handle_audio(silence)
        if not pipeline._is_streaming_audio:
            break

    assert not pipeline._is_streaming_audio
    assert any(isinstance(m, VoiceAssistantAudio) and m.end for m in _sent(pipeline))


def test_speech_detected_by_home_assistant_keeps_the_endpointer_out(pipeline):
    pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_START, {})
    assert pipeline._vad_started is False
    pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_START, {})
    assert pipeline._vad_started is True


def test_follow_up_request_uses_the_follow_up_timeout(pipeline):
    pipeline._send_continued_conversation_request()
    assert pipeline._followup_stream is True


def test_start_conversation_takes_the_follow_up_wake_word_once(pipeline):
    hint = OneShotTextEntity(server=MagicMock(), key=1, name="Follow-up Wake Word", object_id="follow_up_wake_word", icon="mdi:account-voice")
    hint.value = "Alexa"
    pipeline.state.follow_up_wake_word_entity = hint

    pipeline.announce(VoiceAssistantAnnounceRequest(media_id="http://x/q.mp3", start_conversation=True))

    assert pipeline._wake_word_phrase == "Alexa"
    assert hint.value == ""


def test_duplicate_wake_up_is_logged(pipeline, caplog):
    import logging

    with caplog.at_level(logging.INFO):
        pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_ERROR, {"code": "duplicate_wake_up_detected"})
    assert "Wake word taken by another satellite" in caplog.text
