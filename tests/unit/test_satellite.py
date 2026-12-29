"""Unit tests for VoiceSatelliteProtocol logic."""

import json
import logging
from unittest.mock import MagicMock, call, patch

import pytest
from aioesphomeapi.api_pb2 import (  # type: ignore[attr-defined]  # pylint: disable=no-name-in-module
    HomeAssistantStateResponse,
    MediaPlayerCommandRequest,
    SubscribeHomeAssistantStateResponse,
    SubscribeHomeAssistantStatesRequest,
    VoiceAssistantAnnounceRequest,
)
from aioesphomeapi.api_pb2 import MediaPlayerCommandRequest as _unused  # noqa: F401  # type: ignore[attr-defined]  # pylint: disable=no-name-in-module

from linux_voice_assistant.models import DetectionResult, Preferences
from linux_voice_assistant.peripheral_api import LVAEvent
from tests.unit.conftest import make_satellite, make_state

# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestInit:
    def test_satellite_stored_on_state(self, tmp_path):
        sat = make_satellite(tmp_path)
        assert sat.state.satellite is sat

    def test_connected_starts_false(self, tmp_path):
        sat = make_satellite(tmp_path)
        assert sat.state.connected is False

    def test_media_player_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import MediaPlayerEntity

        sat = make_satellite(tmp_path)
        assert sat.state.media_player_entity is not None
        assert isinstance(sat.state.media_player_entity, MediaPlayerEntity)

    def test_media_player_entity_shares_the_sendspin_volume_by_default(self, tmp_path):
        sat = make_satellite(tmp_path)
        assert sat.state.media_player_entity.sendspin_volume_sync is True

    def test_media_player_entity_gets_the_sendspin_volume_sync_setting(self, tmp_path):
        sat = make_satellite(tmp_path, state_overrides={"sendspin_volume_sync": False})
        assert sat.state.media_player_entity.sendspin_volume_sync is False

    def test_mute_switch_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import MuteSwitchEntity

        sat = make_satellite(tmp_path)
        assert sat.state.mute_switch_entity is not None
        assert isinstance(sat.state.mute_switch_entity, MuteSwitchEntity)

    def test_mute_entity_is_switch_by_default(self, tmp_path):
        assert make_satellite(tmp_path).state.mute_switch_entity._remote_unmute_enabled is True  # pylint: disable=protected-access

    def test_mute_entity_is_status_when_remote_unmute_disabled(self, tmp_path):
        sat = make_satellite(tmp_path, {"remote_unmute_enabled": False})
        assert sat.state.mute_switch_entity._remote_unmute_enabled is False  # pylint: disable=protected-access

    def test_thinking_sound_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import ThinkingSoundEntity

        sat = make_satellite(tmp_path)
        assert sat.state.thinking_sound_entity is not None
        assert isinstance(sat.state.thinking_sound_entity, ThinkingSoundEntity)

    def test_follow_up_sound_switch_created_disabled(self, tmp_path):
        from linux_voice_assistant.entity import ContinueConversationSoundEntity

        sat = make_satellite(tmp_path)
        assert isinstance(sat.state.continue_conversation_sound_entity, ContinueConversationSoundEntity)
        assert sat.state.continue_conversation_sound_enabled is False

    def test_mic_gain_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import MicSettingEntity

        sat = make_satellite(tmp_path)
        assert sat.state.mic_gain_entity is not None
        assert isinstance(sat.state.mic_gain_entity, MicSettingEntity)

    def test_mic_noise_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import MicSettingEntity

        sat = make_satellite(tmp_path)
        assert sat.state.mic_noise_suppression_entity is not None
        assert isinstance(sat.state.mic_noise_suppression_entity, MicSettingEntity)

    def test_mic_volume_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import MicSettingEntity

        sat = make_satellite(tmp_path)
        assert sat.state.mic_volume_entity is not None
        assert isinstance(sat.state.mic_volume_entity, MicSettingEntity)

    def test_follow_up_timeout_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import MicSettingEntity

        sat = make_satellite(tmp_path)
        entity = sat.state.follow_up_timeout_entity
        assert isinstance(entity, MicSettingEntity)
        assert entity.object_id == "follow_up_timeout"
        assert entity in sat.state.entities

    def test_follow_up_timeout_set_from_home_assistant_is_saved(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.follow_up_timeout_entity._set_value(8.0)
        assert sat.state.follow_up_timeout == 8
        assert sat.state.preferences.follow_up_timeout == 8
        assert '"follow_up_timeout": 8' in (tmp_path / "preferences.json").read_text()

    def test_follow_up_timeout_is_clamped(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.persist_follow_up_timeout(99)
        assert sat.state.follow_up_timeout == 15
        sat.state.persist_follow_up_timeout(-3)
        assert sat.state.follow_up_timeout == 0

    def test_listen_timeout_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import MicSettingEntity

        sat = make_satellite(tmp_path)
        entity = sat.state.listen_timeout_entity
        assert isinstance(entity, MicSettingEntity)
        assert entity.object_id == "listen_timeout"
        assert entity in sat.state.entities
        assert sat.state.listen_timeout == 0  # default leaves it to Home Assistant

    def test_listen_timeout_set_from_home_assistant_is_saved(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.listen_timeout_entity._set_value(3.0)
        assert sat.state.listen_timeout == 3
        assert '"listen_timeout": 3' in (tmp_path / "preferences.json").read_text()
        sat.state.persist_listen_timeout(99)
        assert sat.state.listen_timeout == 15

    def test_pipeline_not_active_on_start(self, tmp_path):
        sat = make_satellite(tmp_path)
        assert sat.pipeline._pipeline_active is False

    def test_not_streaming_audio_on_start(self, tmp_path):
        sat = make_satellite(tmp_path)
        assert sat.pipeline._is_streaming_audio is False

    def test_not_muted_on_start(self, tmp_path):
        sat = make_satellite(tmp_path)
        assert sat.state.muted is False

    def test_thinking_sound_loaded_from_preferences(self, tmp_path):
        state = make_state(tmp_path)
        state.preferences.thinking_sound = 1

        with (
            patch("linux_voice_assistant.satellite.WakeWord1SensitivityNumberEntity", MagicMock()),
            patch("linux_voice_assistant.satellite.WakeWord2SensitivityNumberEntity", MagicMock()),
            patch("linux_voice_assistant.satellite.StopWordSensitivityNumberEntity", MagicMock()),
        ):
            from linux_voice_assistant.satellite import VoiceSatelliteProtocol

            sat = VoiceSatelliteProtocol(state)

        assert sat.state.thinking_sound_enabled is True

    def test_follow_up_sound_loaded_from_preferences(self, tmp_path):
        state = make_state(tmp_path)
        state.preferences.continue_conversation_sound = 1

        with (
            patch("linux_voice_assistant.satellite.WakeWord1SensitivityNumberEntity", MagicMock()),
            patch("linux_voice_assistant.satellite.WakeWord2SensitivityNumberEntity", MagicMock()),
            patch("linux_voice_assistant.satellite.StopWordSensitivityNumberEntity", MagicMock()),
        ):
            from linux_voice_assistant.satellite import VoiceSatelliteProtocol

            sat = VoiceSatelliteProtocol(state)

        assert sat.state.continue_conversation_sound_enabled is True

    def _follow_up_sound_enabled(self, tmp_path, preference, flag):
        state = make_state(tmp_path, continue_conversation_sound_enabled=flag)
        state.preferences.continue_conversation_sound = preference
        with (
            patch("linux_voice_assistant.satellite.WakeWord1SensitivityNumberEntity", MagicMock()),
            patch("linux_voice_assistant.satellite.WakeWord2SensitivityNumberEntity", MagicMock()),
            patch("linux_voice_assistant.satellite.StopWordSensitivityNumberEntity", MagicMock()),
        ):
            from linux_voice_assistant.satellite import VoiceSatelliteProtocol

            return VoiceSatelliteProtocol(state).state.continue_conversation_sound_enabled

    @pytest.mark.parametrize(("preference", "flag", "expected"), [(None, True, True), (None, False, False), (0, True, False), (1, False, True)])
    def test_follow_up_sound_switch_wins_over_the_flag_once_set(self, tmp_path, preference, flag, expected):
        # upstream v2.1.0 (#429) turns the sound on with --enable-continue-conversation-sound; the fork's switch in HA overrides it once used
        assert self._follow_up_sound_enabled(tmp_path, preference, flag) is expected

    def test_output_only_sets_limited_features(self, tmp_path):
        from aioesphomeapi.model import VoiceAssistantFeature

        state = make_state(tmp_path)
        state.output_only = True

        with (
            patch("linux_voice_assistant.satellite.WakeWord1SensitivityNumberEntity", MagicMock()),
            patch("linux_voice_assistant.satellite.WakeWord2SensitivityNumberEntity", MagicMock()),
            patch("linux_voice_assistant.satellite.StopWordSensitivityNumberEntity", MagicMock()),
        ):
            from linux_voice_assistant.satellite import VoiceSatelliteProtocol

            sat = VoiceSatelliteProtocol(state)

        assert sat.supported_features & VoiceAssistantFeature.VOICE_ASSISTANT == 0


# ---------------------------------------------------------------------------
# _set_muted()
# ---------------------------------------------------------------------------


class TestSetMuted:
    def test_muting_sets_muted_flag(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_muted(True)
        assert sat.state.muted is True

    def test_unmuting_clears_muted_flag(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.muted = True
        sat._set_muted(False)
        assert sat.state.muted is False

    def test_muting_stops_tts_player(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_muted(True)
        sat.state.tts_player.stop.assert_called()

    def test_muting_plays_mute_sound(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_muted(True)
        sat.state.tts_player.play.assert_called_with(sat.state.mute_sound)

    def test_unmuting_plays_unmute_sound(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_muted(False)
        sat.state.tts_player.play.assert_called_with(sat.state.unmute_sound)

    def test_muting_stops_audio_streaming(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._is_streaming_audio = True
        sat._set_muted(True)
        assert sat.pipeline._is_streaming_audio is False

    def test_muting_is_saved_in_preferences(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_muted(True)
        assert sat.state.preferences.muted == 1
        assert Preferences.from_dict(json.loads(sat.state.preferences_path.read_text(encoding="utf-8"))).muted == 1

    def test_unmuting_is_saved_in_preferences(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_muted(True)
        sat._set_muted(False)
        assert sat.state.preferences.muted == 0
        assert Preferences.from_dict(json.loads(sat.state.preferences_path.read_text(encoding="utf-8"))).muted == 0


class TestMutedDuringConversation:
    """Muting in the middle of a run ends the conversation; no reply is left waiting for a callback that unmuting would drop."""

    @staticmethod
    def _run_muted_before_reply(sat, continue_conversation="1"):
        from aioesphomeapi import VoiceAssistantEventType

        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {"url": "http://example.com/tts.mp3"})
        sat._set_muted(True)
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_END, {"text": "co tam"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_START, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_END, {"continue_conversation": continue_conversation})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_TTS_END, {"url": "http://example.com/tts.mp3"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})

    def test_reply_is_not_played_while_muted(self, tmp_path):
        sat = make_satellite(tmp_path)
        self._run_muted_before_reply(sat)
        played = [c.args[0] for c in sat.state.tts_player.play.call_args_list]
        assert "http://example.com/tts.mp3" not in played

    def test_run_end_while_muted_leaves_the_pipeline(self, tmp_path):
        sat = make_satellite(tmp_path)
        self._run_muted_before_reply(sat)
        assert sat.pipeline._pipeline_active is False
        assert not sat.state.stop_word_requests.active

    def test_run_end_while_muted_plays_no_pipeline_ended_sound(self, tmp_path):
        sat = make_satellite(tmp_path)
        self._run_muted_before_reply(sat, continue_conversation="0")
        played = [c.args[0] for c in sat.state.tts_player.play.call_args_list]
        assert sat.state.pipeline_ended_sound not in played

    def test_no_thinking_sound_while_muted(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.thinking_sound_enabled = True
        self._run_muted_before_reply(sat)
        played = [c.args[0] for c in sat.state.tts_player.play.call_args_list]
        assert sat.state.processing_sound not in played

    def test_unmuting_after_the_run_hears_the_wake_word(self, tmp_path):
        # Production 2026-12-08: unmuting replaced the reply on the shared player and the satellite stayed busy for good
        sat = make_satellite(tmp_path)
        self._run_muted_before_reply(sat)
        sat._set_muted(False)
        assert sat.pipeline._pipeline_active is False
        sat.state.tts_player.play.assert_called_with(sat.state.unmute_sound)


# ---------------------------------------------------------------------------
# _set_thinking_sound_enabled()
# ---------------------------------------------------------------------------


class TestSetThinkingSoundEnabled:
    def test_enables_thinking_sound(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_thinking_sound_enabled(True)
        assert sat.state.thinking_sound_enabled is True

    def test_disables_thinking_sound(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.thinking_sound_enabled = True
        sat._set_thinking_sound_enabled(False)
        assert sat.state.thinking_sound_enabled is False

    def test_updates_preferences(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_thinking_sound_enabled(True)
        assert sat.state.preferences.thinking_sound == 1

    def test_saves_preferences_to_file(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_thinking_sound_enabled(True)
        assert sat.state.preferences_path.exists()


# ---------------------------------------------------------------------------
# _set_continue_conversation_sound_enabled()
# ---------------------------------------------------------------------------


class TestSetContinueConversationSoundEnabled:
    # Production 2026-12-10: the Follow-up Sound switch from Home Assistant raised AttributeError
    # (ServerState.save_preferences), which dropped the API connection and left the file unsaved
    def test_saves_the_switch_to_the_preferences_file(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_continue_conversation_sound_enabled(False)
        saved = Preferences.from_dict(json.loads(sat.state.preferences_path.read_text(encoding="utf-8")))
        assert sat.state.continue_conversation_sound_enabled is False
        assert saved.continue_conversation_sound == 0

    def test_saves_switching_it_back_on(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_continue_conversation_sound_enabled(False)
        sat._set_continue_conversation_sound_enabled(True)
        saved = Preferences.from_dict(json.loads(sat.state.preferences_path.read_text(encoding="utf-8")))
        assert saved.continue_conversation_sound == 1


# ---------------------------------------------------------------------------
# _set_sensitivity_1/2 and _set_stop_sensitivity
# ---------------------------------------------------------------------------


class TestSensitivitySetters:
    def test_set_sensitivity_1_updates_threshold(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_sensitivity_1(0.85)
        assert sat.state.wake_word_1_threshold == pytest.approx(0.85)

    def test_set_sensitivity_1_updates_preferences(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_sensitivity_1(0.85)
        assert sat.state.preferences.wake_word_1_sensitivity == pytest.approx(0.85)

    def test_set_sensitivity_2_updates_threshold(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_sensitivity_2(0.6)
        assert sat.state.wake_word_2_threshold == pytest.approx(0.6)

    def test_set_sensitivity_2_updates_preferences(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_sensitivity_2(0.6)
        assert sat.state.preferences.wake_word_2_sensitivity == pytest.approx(0.6)

    def test_set_stop_sensitivity_updates_threshold(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_stop_sensitivity(0.5)
        assert sat.state.stop_word_threshold == pytest.approx(0.5)

    def test_set_stop_sensitivity_updates_preferences(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_stop_sensitivity(0.5)
        assert sat.state.preferences.stop_word_sensitivity == pytest.approx(0.5)

    def test_sensitivity_saves_preferences(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._set_sensitivity_1(0.9)
        assert sat.state.preferences_path.exists()


# ---------------------------------------------------------------------------
# handle_audio()
# ---------------------------------------------------------------------------


class TestHandleAudio:
    def test_does_not_send_when_not_streaming(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._is_streaming_audio = False
        sat.pipeline.handle_audio(b"\x00" * 320)
        sat._writelines.assert_not_called()

    def test_does_not_send_when_muted(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._is_streaming_audio = True
        sat.state.muted = True
        sat.pipeline.handle_audio(b"\x00" * 320)
        sat._writelines.assert_not_called()

    def test_sends_when_streaming_and_not_muted(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._is_streaming_audio = True
        sat.state.muted = False
        sat._loop = None
        sat.pipeline.handle_audio(b"\x00" * 320)
        sat._writelines.assert_called()


# ---------------------------------------------------------------------------
# play_tts()
# ---------------------------------------------------------------------------


class TestPlayTts:
    def test_does_not_play_when_no_url(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._tts_url = None
        sat.pipeline.play_tts()
        sat.state.tts_player.play.assert_not_called()

    def test_does_not_play_when_already_played(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._tts_url = "http://example.com/tts.mp3"
        sat.pipeline._tts_played = True
        sat.pipeline.play_tts()
        sat.state.tts_player.play.assert_not_called()

    def test_plays_tts_url(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._tts_url = "http://example.com/tts.mp3"
        sat.pipeline._tts_played = False
        sat.pipeline.play_tts()
        sat.state.tts_player.play.assert_called_once()
        args, _ = sat.state.tts_player.play.call_args
        assert args[0] == "http://example.com/tts.mp3"

    def test_sets_tts_played_flag(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._tts_url = "http://example.com/tts.mp3"
        sat.pipeline._tts_played = False
        sat.pipeline.play_tts()
        assert sat.pipeline._tts_played is True

    def test_requests_the_stop_word(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._tts_url = "http://example.com/tts.mp3"
        sat.pipeline._tts_played = False
        sat.pipeline.play_tts()
        assert sat.state.stop_word_requests.active


# ---------------------------------------------------------------------------
# stop_listening()
# ---------------------------------------------------------------------------


class TestPeripheralStatusProperties:
    def test_timer_ringing_follows_the_timer_alarm(self, tmp_path):
        sat = make_satellite(tmp_path)
        assert sat.timer_ringing is False
        _ring(sat)
        assert sat.timer_ringing is True

    def test_announcing_follows_the_announcement_flag(self, tmp_path):
        sat = make_satellite(tmp_path)
        assert sat.pipeline.announcing is False
        sat.pipeline._announce_ducking = True
        assert sat.pipeline.announcing is True


class TestTimerEventsGoToTheTimerList:
    def test_event_is_applied_to_the_timer_list(self, tmp_path):
        from aioesphomeapi.model import VoiceAssistantTimerEventType

        sat = make_satellite(tmp_path)
        sat.handle_timer_event(VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_STARTED, _timer_msg(seconds_left=60))
        timer = sat.state.timers.timers["t1"]
        assert timer.name == "pasta"
        assert timer.total_seconds == 300

    def test_timer_keeps_ringing_when_home_assistant_disconnects(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.connections.append(sat)
        _ring(sat)
        sat.connection_lost(None)

        assert sat.state.timer_alarm.ringing
        assert sat.state.stop_word_requests.active
        sat.state.alarm_player.stop.assert_not_called()
        sat.state.tts_player.stop.assert_called_once()
        assert call.unduck(owner="timer") not in sat.state.music_player.mock_calls
        assert call.unduck(owner="conversation") in sat.state.music_player.mock_calls

    def test_disconnect_without_ringing_timer_stops_playback(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.connections.append(sat)
        sat.connection_lost(None)

        sat.state.tts_player.stop.assert_called_once()
        assert call.unduck(owner="timer") in sat.state.music_player.mock_calls


class TestStopListening:
    def test_stop_clears_pipeline_active(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._pipeline_active = True
        sat.pipeline.stop_listening()
        assert sat.pipeline._pipeline_active is False

    def test_stop_releases_the_stop_word(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.stop_word_requests.request("speech", lambda: None)
        sat.pipeline.stop_listening()
        assert not sat.state.stop_word_requests.active

    def test_stop_calls_tts_player_stop(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline.stop_listening()
        sat.state.tts_player.stop.assert_called()


# ---------------------------------------------------------------------------
# Continued conversation
# ---------------------------------------------------------------------------


class TestWakeWordDetectionEvent:
    def test_wakeup_emits_slot_and_score(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._emit = MagicMock()

        sat.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"), DetectionResult("hey_jarvis", 1, 0.93))

        sat.pipeline._emit.assert_called_once_with(LVAEvent.WAKE_WORD_DETECTED, {"wake_word_id": "hey_jarvis", "slot": 1, "score": 0.93})

    def test_wakeup_without_detection_has_no_data(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._emit = MagicMock()

        sat.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))

        sat.pipeline._emit.assert_called_once_with(LVAEvent.WAKE_WORD_DETECTED, None)


class TestWakeWordPhraseLogging:
    def test_streaming_start_logs_phrase(self, tmp_path, caplog):
        sat = make_satellite(tmp_path)
        sat.send_messages = MagicMock()

        with caplog.at_level("DEBUG"):
            sat.pipeline._start_audio_streaming("Hey Jarvis")

        assert "with wake_word_phrase 'Hey Jarvis'" in caplog.text

    def test_streaming_after_wake_sound_logs_phrase(self, tmp_path, caplog):
        sat = make_satellite(tmp_path)
        sat.send_messages = MagicMock()
        sat.pipeline._pipeline_active = True

        with caplog.at_level("DEBUG"):
            sat.pipeline._on_wakeup_sound_finished("Hey Jarvis")

        assert "with wake_word_phrase 'Hey Jarvis'" in caplog.text


class TestWakeWordPhraseSent:
    def test_phrase_is_the_name_of_the_detected_wake_word(self, tmp_path):
        # Home Assistant compares the phrase with the name in the wake word selection to choose the pipeline.
        sat = make_satellite(tmp_path)
        sat.send_messages = MagicMock()

        sat.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"), DetectionResult("Internal - MWW - Hey Jarvis", 0, 0.9))

        assert sat.pipeline._wake_word_phrase == "Internal - MWW - Hey Jarvis"

    def test_phrase_of_the_model_is_used_without_a_detection(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.send_messages = MagicMock()

        sat.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))

        assert sat.pipeline._wake_word_phrase == "Hey Jarvis"


class TestStartListening:
    def test_plays_the_start_listening_sound_with_an_active_wake_word(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.wake_words = {"Internal - MWW - Hey Jarvis": MagicMock()}
        sat.state.active_wake_words = {"Internal - MWW - Hey Jarvis"}

        sat.pipeline.start_listening()

        sat.state.tts_player.play.assert_called_once()
        assert sat.pipeline._pipeline_active is True

    def test_is_ignored_without_an_active_wake_word(self, tmp_path, caplog):
        sat = make_satellite(tmp_path)
        sat.state.wake_words = {"Internal - MWW - Hey Jarvis": MagicMock()}
        sat.state.active_wake_words = set()

        with caplog.at_level("DEBUG"):
            sat.pipeline.start_listening()

        sat.state.tts_player.play.assert_not_called()
        assert sat.pipeline._pipeline_active is False
        assert "Ignoring start_listening - no wake word is active" in caplog.text


class TestContinueConversation:
    def _follow_up_request(self, sat):
        sat.send_messages = MagicMock()
        sat.pipeline._continue_conversation = True
        with patch("linux_voice_assistant.pipeline.standard.threading.Timer") as timer_cls:
            sat.pipeline._tts_finished()
        _delay, callback = timer_cls.call_args.args
        callback()
        return sat.send_messages.call_args.args[0][0]

    def test_follow_up_resends_wake_word_phrase(self, tmp_path):
        # HA picks the pipeline by wake word phrase; without it the follow-up
        # runs the first pipeline instead of the one the user woke up.
        sat = make_satellite(tmp_path)
        sat.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))
        sat.pipeline._pipeline_active = False

        request = self._follow_up_request(sat)

        assert request.start
        assert request.wake_word_phrase == "Hey Jarvis"
        # Without explicit audio settings Home Assistant multiplies the audio by 0.0
        assert request.audio_settings.volume_multiplier == 1.0

    def test_follow_up_logs_phrase(self, tmp_path, caplog):
        sat = make_satellite(tmp_path)
        sat.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))
        sat.pipeline._pipeline_active = False

        with caplog.at_level("DEBUG"):
            self._follow_up_request(sat)

        assert "wake_word_phrase 'Hey Jarvis' (continued conversation)" in caplog.text

    def test_follow_up_after_button_press_has_no_phrase(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.wake_words = {"Internal - MWW - Hey Jarvis": MagicMock()}
        sat.state.active_wake_words = {"Internal - MWW - Hey Jarvis"}
        sat.pipeline._wake_word_phrase = "Hey Jarvis"
        sat.pipeline.start_listening()
        sat.pipeline._pipeline_active = False

        request = self._follow_up_request(sat)

        assert request.wake_word_phrase == ""


# ---------------------------------------------------------------------------
# duck() / unduck()
# ---------------------------------------------------------------------------


class TestDuckUnduck:
    def test_duck_calls_music_player_duck(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline.duck()
        sat.state.music_player.duck.assert_called_once_with(owner="conversation")

    def test_unduck_calls_music_player_unduck(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline.unduck()
        sat.state.music_player.unduck.assert_called_once_with(owner="conversation")

    def test_duck_passes_owner(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline.duck(owner="timer")
        sat.pipeline.unduck(owner="timer")
        sat.state.music_player.duck.assert_called_once_with(owner="timer")
        sat.state.music_player.unduck.assert_called_once_with(owner="timer")


class TestEmitMediaPlaying:
    def test_sent_by_the_status_poll_not_for_a_sendspin_url(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat._emit = MagicMock()
        list(sat.handle_message(MediaPlayerCommandRequest(key=999, has_media_url=True, media_url="sendspin://current")))
        sat._emit.assert_not_called()
        sat.emit_media_playing()
        sat._emit.assert_called_once_with(LVAEvent.MEDIA_PLAYER_PLAYING)

    def test_skipped_during_a_conversation(self, tmp_path, caplog):
        sat = make_satellite(tmp_path)
        sat._emit = MagicMock()
        sat.pipeline._pipeline_active = True
        with caplog.at_level(logging.DEBUG, logger="linux_voice_assistant.satellite"):
            sat.emit_media_playing()
        sat._emit.assert_not_called()
        assert "Not sending media_player_playing for Sendspin, a conversation is running" in caplog.text


class TestDuckOwnersInSatellite:
    def test_timer_finished_ducks_for_timer(self, tmp_path):
        from aioesphomeapi.model import VoiceAssistantTimerEventType

        sat = make_satellite(tmp_path)
        sat.state.peripheral_api = MagicMock()
        sat.handle_timer_event(VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_FINISHED, _timer_msg())
        sat.state.music_player.duck.assert_called_once_with(owner="timer")

    def test_stop_while_ringing_unducks_timer_only(self, tmp_path):
        sat = make_satellite(tmp_path)
        _ring(sat)
        sat.state.timer_alarm.stop_ringing()
        sat.state.music_player.unduck.assert_called_once_with(owner="timer")

    def test_wakeup_while_ringing_hands_ducking_to_conversation(self, tmp_path):
        sat = make_satellite(tmp_path)
        _ring(sat)
        sat.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))

        assert sat.state.music_player.mock_calls == [call.duck(owner="conversation"), call.unduck(owner="timer")]

    def test_button_while_ringing_hands_ducking_to_conversation(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.wake_words = {"okay_nabu": MagicMock()}
        sat.state.active_wake_words = {"okay_nabu"}
        _ring(sat)
        sat.pipeline.start_listening()

        assert sat.state.music_player.mock_calls == [call.duck(owner="conversation"), call.unduck(owner="timer")]

    def test_wakeup_without_ringing_timer_does_not_unduck_timer(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.music_player.reset_mock()
        sat.pipeline.wakeup(MagicMock(wake_word="Hey Jarvis"))

        assert sat.state.music_player.mock_calls == [call.duck(owner="conversation")]

    def test_button_without_ringing_timer_does_not_unduck_timer(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.wake_words = {"okay_nabu": MagicMock()}
        sat.state.active_wake_words = {"okay_nabu"}
        sat.state.music_player.reset_mock()
        sat.pipeline.start_listening()

        assert sat.state.music_player.mock_calls == [call.duck(owner="conversation")]

    def test_announcement_ducks_for_announce(self, tmp_path):
        sat = make_satellite(tmp_path)
        list(sat.handle_message(VoiceAssistantAnnounceRequest(media_id="http://x/a.mp3")))
        sat.state.music_player.duck.assert_called_once_with(owner="announce")

    def test_announcement_end_unducks_announce_and_conversation(self, tmp_path):
        sat = make_satellite(tmp_path)
        list(sat.handle_message(VoiceAssistantAnnounceRequest(media_id="http://x/a.mp3")))
        sat.state.tts_player.play.call_args.kwargs["done_callback"]()

        assert call.unduck(owner="announce") in sat.state.music_player.mock_calls
        assert sat.pipeline._announce_ducking is False

    def test_announcement_with_start_conversation_hands_over_without_gap(self, tmp_path):
        sat = make_satellite(tmp_path)
        list(sat.handle_message(VoiceAssistantAnnounceRequest(media_id="http://x/a.mp3", start_conversation=True)))
        sat.state.music_player.reset_mock()
        with patch("linux_voice_assistant.pipeline.standard.threading.Timer"):
            sat.state.tts_player.play.call_args.kwargs["done_callback"]()

        assert sat.state.music_player.mock_calls == [call.duck(owner="conversation"), call.unduck(owner="announce")]

    def test_tts_finished_without_announcement_does_not_touch_announce_owner(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._tts_finished()
        assert call.unduck(owner="announce") not in sat.state.music_player.mock_calls

    def test_last_client_lost_releases_every_owner(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.connection_lost(None)
        for owner in ("conversation", "timer", "announce"):
            assert call.unduck(owner=owner) in sat.state.music_player.mock_calls


# ---------------------------------------------------------------------------
# pipeline ended sound
# ---------------------------------------------------------------------------


class TestPipelineEndedSound:
    def test_run_end_without_tts_plays_sound(self, tmp_path):
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.assert_called_once()
        assert sat.state.tts_player.play.call_args.args[0] == sat.state.pipeline_ended_sound
        sat.state.music_player.unduck.assert_not_called()

    def test_sound_finished_goes_idle(self, tmp_path):
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.call_args.kwargs["done_callback"]()
        sat.state.music_player.unduck.assert_called_once()
        assert sat.pipeline._pipeline_active is False

    def test_run_end_with_tts_does_not_play_sound(self, tmp_path):
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline._tts_played = True
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.assert_not_called()

    def test_tts_finished_callback_does_not_play_sound(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._tts_finished()
        sat.state.tts_player.play.assert_not_called()
        sat.state.music_player.unduck.assert_called_once()

    def test_empty_sound_path_disables_sound(self, tmp_path):
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path, {"pipeline_ended_sound": ""})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.assert_not_called()
        sat.state.music_player.unduck.assert_called_once()

    def test_duplicate_wake_up_does_not_play_sound(self, tmp_path):
        # Another satellite heard the same wake word and HA gave the run to it.
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_ERROR, {"code": "duplicate_wake_up_detected"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.assert_not_called()
        sat.state.music_player.unduck.assert_called_once()
        assert sat.pipeline._pipeline_active is False

    def test_duplicate_wake_up_is_logged_for_the_wake_metrics(self, tmp_path, caplog):
        # wake_metrics: the satellite that lost the wake word to another one says so in its log
        import logging

        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        with caplog.at_level(logging.INFO):
            sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_ERROR, {"code": "duplicate_wake_up_detected"})
        assert "Wake word taken by another satellite" in caplog.text

    def test_sound_plays_again_after_a_duplicate_wake_up(self, tmp_path):
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_ERROR, {"code": "duplicate_wake_up_detected"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_ERROR, {"code": "stt-no-text-recognized"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.assert_called_once()
        assert sat.state.tts_player.play.call_args.args[0] == sat.state.pipeline_ended_sound

    def test_speech_detected_by_home_assistant_keeps_the_stream_open(self, tmp_path):
        # 2026-12-02 20:02:03 (merge of v2.0.0): HA sent STT_VAD_START, but the endpointer still ended the stream as if HA's VAD never
        # started ("Short sound at 1.1s followed by silence"), so "odlicz dziesięć sekund" reached HA as "odlicz 10"
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline._emit = MagicMock()
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_START, {})
        assert sat.pipeline._vad_started is True
        sat.pipeline._emit.assert_called_once_with(LVAEvent.SPEECH_DETECTED)

    def test_speech_detected_by_home_assistant_is_emitted(self, tmp_path):
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline._emit = MagicMock()
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_VAD_START, {})
        sat.pipeline._emit.assert_called_once_with(LVAEvent.SPEECH_DETECTED)

    def test_run_ending_after_stt_does_not_play_sound(self, tmp_path):
        # HA ends the run after speech recognition when an automation handles the answer (ask_question).
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_END, {"text": " Musik"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.assert_not_called()
        sat.state.music_player.unduck.assert_called_once()
        assert sat.pipeline._pipeline_active is False

    def test_run_with_intent_but_no_reply_plays_sound(self, tmp_path):
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_END, {"text": "turn on the light"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_INTENT_START, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.assert_called_once()
        assert sat.state.tts_player.play.call_args.args[0] == sat.state.pipeline_ended_sound

    def test_sound_plays_again_after_a_run_ending_after_stt(self, tmp_path):
        from aioesphomeapi import VoiceAssistantEventType

        sat = make_satellite(tmp_path)
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_STT_END, {"text": "Musik"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_START, {})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_ERROR, {"code": "stt-no-text-recognized"})
        sat.pipeline.handle_voice_event(VoiceAssistantEventType.VOICE_ASSISTANT_RUN_END, {})
        sat.state.tts_player.play.assert_called_once()


# ---------------------------------------------------------------------------
# connection_lost()
# ---------------------------------------------------------------------------


class TestConnectionLost:
    def test_connection_lost_clears_connected_flag(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.connected = True
        sat.connection_lost(None)
        assert sat.state.connected is False

    def test_client_lost_signals_address_check(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.connection_lost(None)
        assert sat.state.client_disconnected.is_set()

    def test_client_lost_signals_address_check_while_another_client_is_connected(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.connections.append(MagicMock())
        sat.connection_lost(None)
        assert sat.state.client_disconnected.is_set()

    def test_connection_lost_clears_satellite_reference(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.connection_lost(None)
        assert sat.state.satellite is None

    def test_connection_lost_stops_streaming(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._is_streaming_audio = True
        sat.connection_lost(None)
        assert sat.pipeline._is_streaming_audio is False

    def test_connection_lost_clears_pipeline_active(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.pipeline._pipeline_active = True
        sat.connection_lost(None)
        assert sat.pipeline._pipeline_active is False

    def test_connection_lost_stops_music_player(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.connection_lost(None)
        sat.state.music_player.stop.assert_called()

    def test_connection_lost_stops_tts_player(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.connection_lost(None)
        sat.state.tts_player.stop.assert_called()


# ---------------------------------------------------------------------------
# Named timers
# ---------------------------------------------------------------------------


class TestAnnouncementDuringRing:
    """An announcement that plays while a timer rings must not end the ring's stop word (fork: named timers)."""

    def test_stop_word_stays_active_after_an_announcement_during_the_ring(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.stop_word_requests.request("timer", lambda: None)
        sat.state.stop_word_requests.request("speech", sat.pipeline.stop_listening)
        sat.pipeline._tts_finished()
        assert sat.state.stop_word_requests.active

    def test_stop_word_ends_with_the_reply_without_a_ring(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.stop_word_requests.request("speech", sat.pipeline.stop_listening)
        sat.pipeline._tts_finished()
        assert not sat.state.stop_word_requests.active


class TestFollowUpWakeWord:
    def _announce(self, sat, start_conversation=True):
        from aioesphomeapi.api_pb2 import VoiceAssistantAnnounceRequest  # type: ignore[attr-defined]

        sat.state.media_player_entity = MagicMock()
        msg = VoiceAssistantAnnounceRequest(media_id="http://x/q.mp3", text="q", start_conversation=start_conversation)
        list(sat.handle_message(msg))

    def test_entity_created(self, tmp_path):
        from linux_voice_assistant.entity import OneShotTextEntity

        sat = make_satellite(tmp_path)
        assert isinstance(sat.state.follow_up_wake_word_entity, OneShotTextEntity)
        assert sat.state.follow_up_wake_word_entity in sat.state.entities

    def test_text_command_from_home_assistant_reaches_the_entity(self, tmp_path):
        from aioesphomeapi.api_pb2 import TextCommandRequest, TextStateResponse  # type: ignore[attr-defined]

        sat = make_satellite(tmp_path)
        entity = sat.state.follow_up_wake_word_entity
        responses = list(sat.handle_message(TextCommandRequest(key=entity.key, state="Alexa")))
        assert entity.value == "Alexa"
        assert any(isinstance(r, TextStateResponse) and r.state == "Alexa" for r in responses)

    def test_start_conversation_uses_the_phrase_once(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.follow_up_wake_word_entity.value = "Alexa"
        self._announce(sat)
        assert sat.pipeline._wake_word_phrase == "Alexa"
        assert sat.state.follow_up_wake_word_entity.value == ""
        self._announce(sat)
        assert sat.pipeline._wake_word_phrase == ""

    def test_plain_announcement_leaves_the_phrase_alone(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.follow_up_wake_word_entity.value = "Alexa"
        self._announce(sat, start_conversation=False)
        assert sat.pipeline._wake_word_phrase == ""
        assert sat.state.follow_up_wake_word_entity.value == "Alexa"


# ---------------------------------------------------------------------------
# Timer events
# ---------------------------------------------------------------------------


def _timer_msg(seconds_left=60, total_seconds=300, timer_id="t1", name="pasta"):
    msg = MagicMock()
    msg.timer_id = timer_id
    msg.name = name
    msg.total_seconds = total_seconds
    msg.seconds_left = seconds_left
    msg.is_active = True
    return msg


def _ring(sat):
    """Let a timer ring through the event of Home Assistant, then forget the calls that made it ring."""
    from aioesphomeapi.model import VoiceAssistantTimerEventType

    sat.handle_timer_event(VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_FINISHED, _timer_msg(seconds_left=0, timer_id="ringing"))
    sat.state.music_player.reset_mock()
    sat.state.tts_player.reset_mock()


class TestHandleTimerEvent:
    def _sat(self, tmp_path):
        sat = make_satellite(tmp_path)
        sat.state.peripheral_api = MagicMock()
        return sat

    def _emitted(self, sat):
        return [c.args for c in sat.state.peripheral_api.emit_event_sync.call_args_list]

    def test_started_emits_ticking_with_data(self, tmp_path):
        from aioesphomeapi.model import VoiceAssistantTimerEventType

        from linux_voice_assistant.peripheral_api import LVAEvent

        sat = self._sat(tmp_path)
        sat.handle_timer_event(VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_STARTED, _timer_msg())
        event, data = self._emitted(sat)[0]
        assert event == LVAEvent.TIMER_TICKING
        assert data["seconds_left"] == 60

    def test_cancelled_zeroes_the_countdown(self, tmp_path):
        from aioesphomeapi.model import VoiceAssistantTimerEventType

        from linux_voice_assistant.peripheral_api import LVAEvent

        sat = self._sat(tmp_path)
        sat.handle_timer_event(
            VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_CANCELLED,
            _timer_msg(seconds_left=42),
        )
        emitted = self._emitted(sat)
        assert [e for e, *_ in emitted] == [LVAEvent.TIMER_UPDATED, LVAEvent.IDLE]

        _, data = emitted[0]
        assert data["seconds_left"] == 0
        # The identity is preserved, so a peripheral tracking several timers
        # knows which one went away.
        assert data["id"] == "t1"
        assert data["total_seconds"] == 300

    # Peripherals that re-check a running timer on `idle` must see the zeroed
    # update first, or they stay in the countdown state.
    def test_cancelled_still_ends_with_idle(self, tmp_path):
        from aioesphomeapi.model import VoiceAssistantTimerEventType

        from linux_voice_assistant.peripheral_api import LVAEvent

        sat = self._sat(tmp_path)
        sat.handle_timer_event(VoiceAssistantTimerEventType.VOICE_ASSISTANT_TIMER_CANCELLED, _timer_msg())
        assert self._emitted(sat)[-1][0] == LVAEvent.IDLE


# ---------------------------------------------------------------------------
# VoiceAssistantSetConfiguration
# ---------------------------------------------------------------------------


class TestConfigurationRequest:
    def test_wake_words_are_offered_by_their_name(self, tmp_path):
        from aioesphomeapi.api_pb2 import VoiceAssistantConfigurationRequest, VoiceAssistantConfigurationResponse

        from linux_voice_assistant.models import AvailableWakeWord, WakeWordType

        sat = make_satellite(tmp_path)
        sat.state.available_wake_words = {
            "Internal - OWW - Hey Jarvis": AvailableWakeWord("Internal - OWW - Hey Jarvis", WakeWordType.OPEN_WAKE_WORD, "Hey Jarvis", ["en"], tmp_path / "hey_jarvis_v0.1.json", origin="internal"),
            "Custom - MWW - Okay Nabu": AvailableWakeWord("Custom - MWW - Okay Nabu", WakeWordType.MICRO_WAKE_WORD, "Okay Nabu", ["en"], tmp_path / "okay_nabu.json", origin="custom"),
        }

        responses = list(sat.handle_message(VoiceAssistantConfigurationRequest()))

        response = next(msg for msg in responses if isinstance(msg, VoiceAssistantConfigurationResponse))
        assert {ww.id: ww.wake_word for ww in response.available_wake_words} == {
            "Internal - OWW - Hey Jarvis": "Hey Jarvis (OWW)",
            "Custom - MWW - Okay Nabu": "Okay Nabu",
        }


class TestSetConfiguration:
    def _make_sat(self, tmp_path, loaded):
        sat = make_satellite(tmp_path)
        sat.state.wake_words = {ww_id: MagicMock() for ww_id in loaded}
        sat.state.active_wake_words = set(loaded)
        return sat

    def test_deselected_wake_word_is_unloaded(self, tmp_path):
        from aioesphomeapi.api_pb2 import VoiceAssistantSetConfiguration

        sat = self._make_sat(tmp_path, ["okay_nabu", "hey_jarvis"])
        kept = sat.state.wake_words["hey_jarvis"]

        list(sat.handle_message(VoiceAssistantSetConfiguration(active_wake_words=["hey_jarvis"])))

        assert sat.state.wake_words == {"hey_jarvis": kept}
        assert sat.state.active_wake_words == {"hey_jarvis"}
        assert sat.state.wake_words_changed is True

    def test_former_id_from_home_assistant_is_resolved_to_the_wake_word(self, tmp_path):
        from aioesphomeapi.api_pb2 import VoiceAssistantSetConfiguration

        from linux_voice_assistant.models import AvailableWakeWord, WakeWordSelection, WakeWordType

        sat = self._make_sat(tmp_path, [])
        word = AvailableWakeWord("Internal - MWW - Hey Jarvis", WakeWordType.MICRO_WAKE_WORD, "Hey Jarvis", ["en"], tmp_path / "hey_jarvis.json", origin="internal", file_id="hey_jarvis")
        sat.state.available_wake_words = {word.id: word}

        with patch.object(AvailableWakeWord, "load", return_value=MagicMock()):
            list(sat.handle_message(VoiceAssistantSetConfiguration(active_wake_words=["hey_jarvis"])))

        assert list(sat.state.wake_words) == ["Internal - MWW - Hey Jarvis"]
        assert sat.state.active_wake_words == {"Internal - MWW - Hey Jarvis"}
        assert sat.state.preferences.active_wake_words == [WakeWordSelection("internal", "mww", "hey_jarvis"), None]

    def test_unknown_only_selection_keeps_loaded_models(self, tmp_path):
        from aioesphomeapi.api_pb2 import VoiceAssistantSetConfiguration

        sat = self._make_sat(tmp_path, ["okay_nabu"])

        list(sat.handle_message(VoiceAssistantSetConfiguration(active_wake_words=["does_not_exist"])))

        assert list(sat.state.wake_words) == ["okay_nabu"]
        assert sat.state.active_wake_words == set()


class TestWakeupWithoutNetwork:
    """A wake word heard while the satellite has no network link starts nothing (no wake sound, no pipeline)."""

    def test_no_link_drops_the_wake_word(self, tmp_path):
        # 2026-11-23 22:55:47: the hallway satellite woke during a Wi-Fi reconnect; its messages reached HA 4 s later, past HA's
        # duplicate window, so a second conversation ran next to the living room's (radio started in two rooms).
        sat = make_satellite(tmp_path, state_overrides={"link_up": lambda: False})
        sat.pipeline.wakeup(MagicMock(wake_word="Alexa"))

        assert not sat.pipeline._pipeline_active
        sat.state.tts_player.play.assert_not_called()

    def test_link_up_wakes(self, tmp_path):
        sat = make_satellite(tmp_path, state_overrides={"link_up": lambda: True})
        sat.pipeline.wakeup(MagicMock(wake_word="Alexa"))

        assert sat.pipeline._pipeline_active
        sat.state.tts_player.play.assert_called_once()


class TestWakeupWithoutInternet:
    """A wake word heard without internet plays the no-internet sound at once and starts no pipeline.

    2026-11-29 11:32:50: during an internet outage the hallway satellite woke, streamed to HA and got stt-stream-failed only
    after 120 s, then the generic pipeline ended sound - the user waited two minutes to learn nothing could be done.
    """

    def _sat(self, tmp_path, **overrides):
        values = {"no_internet_sound": "/sounds/no_internet.flac", "internet_up": lambda: False}
        values.update(overrides)
        return make_satellite(tmp_path, state_overrides=values)

    def test_no_internet_plays_the_sound_and_starts_nothing(self, tmp_path):
        sat = self._sat(tmp_path)
        sat.pipeline.wakeup(MagicMock(wake_word="Alexa"))

        sat.state.tts_player.play.assert_called_once()
        assert sat.state.tts_player.play.call_args.args[0] == "/sounds/no_internet.flac"
        sat._writelines.assert_not_called()  # no VoiceAssistantRequest to HA
        assert sat.pipeline._pipeline_active  # the sound itself must not wake the satellite

        sat.state.tts_player.play.call_args.kwargs["done_callback"]()
        assert not sat.pipeline._pipeline_active

    def test_no_link_plays_the_sound_too(self, tmp_path):
        sat = self._sat(tmp_path, internet_up=lambda: True, link_up=lambda: False)
        sat.pipeline.wakeup(MagicMock(wake_word="Alexa"))

        assert sat.state.tts_player.play.call_args.args[0] == "/sounds/no_internet.flac"
        sat._writelines.assert_not_called()

    def test_empty_sound_is_silent_and_starts_nothing(self, tmp_path):
        sat = self._sat(tmp_path, no_internet_sound="")
        sat.pipeline.wakeup(MagicMock(wake_word="Alexa"))

        sat.state.tts_player.play.assert_not_called()
        assert not sat.pipeline._pipeline_active

    def test_internet_up_wakes_with_the_wake_sound(self, tmp_path):
        sat = self._sat(tmp_path, internet_up=lambda: True)
        sat.pipeline.wakeup(MagicMock(wake_word="Alexa"))

        assert sat.pipeline._pipeline_active
        assert sat.state.tts_player.play.call_args.args[0] == "/sounds/wake.flac"


class TestPipelineActiveProperty:
    def test_reflects_internal_flag(self, tmp_path):
        satellite = make_satellite(tmp_path)

        satellite.pipeline._pipeline_active = False
        assert satellite.pipeline.active is False

        satellite.pipeline._pipeline_active = True
        assert satellite.pipeline.active is True


class TestPipelineDelegation:
    def test_satellite_runs_the_standard_pipeline(self, tmp_path):
        from linux_voice_assistant.pipeline import StandardPipeline

        sat = make_satellite(tmp_path)
        assert isinstance(sat.pipeline, StandardPipeline)

    def test_announcement_goes_to_the_pipeline(self, tmp_path):
        from aioesphomeapi.api_pb2 import VoiceAssistantAnnounceRequest  # type: ignore[attr-defined]  # pylint: disable=no-name-in-module

        sat = make_satellite(tmp_path)
        sat.pipeline = MagicMock()
        request = VoiceAssistantAnnounceRequest(media_id="http://tts")

        list(sat.handle_message(request))

        sat.pipeline.announce.assert_called_once_with(request)


class TestDuckStreamLevel:
    ENTITY = "number.pokoj_hdmi_cec_glosnosc_kina"

    def test_subscribes_to_the_level_entity(self, tmp_path):
        sat = make_satellite(tmp_path, state_overrides={"duck_stream_level_entity": self.ENTITY, "music_stream_ducker": MagicMock()})
        replies = list(sat.handle_message(SubscribeHomeAssistantStatesRequest()))
        subscriptions = [r for r in replies if isinstance(r, SubscribeHomeAssistantStateResponse)]
        assert [r.entity_id for r in subscriptions] == [self.ENTITY]

    def test_no_subscription_without_an_entity(self, tmp_path):
        sat = make_satellite(tmp_path)
        replies = list(sat.handle_message(SubscribeHomeAssistantStatesRequest()))
        assert not [r for r in replies if isinstance(r, SubscribeHomeAssistantStateResponse)]

    def test_state_of_the_level_entity_goes_to_the_ducker(self, tmp_path):
        ducker = MagicMock()
        sat = make_satellite(tmp_path, state_overrides={"duck_stream_level_entity": self.ENTITY, "music_stream_ducker": ducker})
        list(sat.handle_message(HomeAssistantStateResponse(entity_id=self.ENTITY, state="12.0")))
        list(sat.handle_message(HomeAssistantStateResponse(entity_id="sensor.other", state="3")))
        ducker.set_level.assert_called_once_with("12.0")


class TestEntitySinkVolume:
    NIGHT = "input_boolean.night_mode"

    def _sat(self, tmp_path):
        volume = MagicMock()
        volume.entity_id = self.NIGHT
        return make_satellite(tmp_path, state_overrides={"entity_sink_volume": volume}), volume

    def test_subscribes_to_the_entity(self, tmp_path):
        sat, _ = self._sat(tmp_path)
        replies = list(sat.handle_message(SubscribeHomeAssistantStatesRequest()))
        assert [r.entity_id for r in replies if isinstance(r, SubscribeHomeAssistantStateResponse)] == [self.NIGHT]

    def test_state_goes_to_the_sink_volume(self, tmp_path):
        sat, volume = self._sat(tmp_path)
        list(sat.handle_message(HomeAssistantStateResponse(entity_id=self.NIGHT, state="on")))
        volume.set_state.assert_called_once_with(self.NIGHT, "on")


class TestPeerDucking:
    HALL = "assist_satellite.hall"

    def _sat(self, tmp_path):
        peer = MagicMock()
        peer.entity_ids = (self.HALL,)
        return make_satellite(tmp_path, state_overrides={"peer_ducking": peer}), peer

    def test_subscribes_to_the_other_satellites(self, tmp_path):
        sat, _ = self._sat(tmp_path)
        replies = list(sat.handle_message(SubscribeHomeAssistantStatesRequest()))
        assert [r.entity_id for r in replies if isinstance(r, SubscribeHomeAssistantStateResponse)] == [self.HALL]

    def test_state_of_another_satellite_goes_to_the_peer_ducking(self, tmp_path):
        sat, peer = self._sat(tmp_path)
        list(sat.handle_message(HomeAssistantStateResponse(entity_id=self.HALL, state="listening")))
        peer.set_state.assert_called_once_with(self.HALL, "listening")

    def test_last_disconnect_releases_the_peer_ducking(self, tmp_path):
        sat, peer = self._sat(tmp_path)
        sat.state.connections.append(sat)
        sat.connection_lost(None)
        peer.reset.assert_called_once_with()
