"""The satellite starts a Home Assistant announcement at the start time Home Assistant wrote right before it."""

from unittest.mock import call, patch

from aioesphomeapi.api_pb2 import (  # type: ignore[attr-defined]
    ListEntitiesNumberResponse,
    ListEntitiesRequest,
    ListEntitiesTextResponse,
    NumberCommandRequest,
    TextCommandRequest,
    VoiceAssistantAnnounceRequest,
)

from .conftest import make_satellite

START = "1766330000.123"


def _set_start(sat, text=START):
    list(sat.handle_message(TextCommandRequest(key=sat.state.announcement_start_entity.key, state=text)))


def _announce(sat):
    list(sat.handle_message(VoiceAssistantAnnounceRequest(media_id="http://x/a.mp3")))


def _at(now):
    return patch("linux_voice_assistant.satellite.time.time", return_value=now)


def test_entities_are_listed(tmp_path):
    sat = make_satellite(tmp_path)
    responses = [r for e in sat.state.entities for r in e.handle_message(ListEntitiesRequest())]
    texts = [r.object_id for r in responses if isinstance(r, ListEntitiesTextResponse)]
    numbers = {r.object_id: r for r in responses if isinstance(r, ListEntitiesNumberResponse)}
    assert "announcement_start" in texts
    assert numbers["announcement_output_delay"].max_value == 1000.0


def test_announcement_after_a_start_time_is_scheduled_before_it_plays(tmp_path):
    sat = make_satellite(tmp_path, {"timed_announcement_fetch_timeout_s": 10.0})
    _set_start(sat)
    with _at(1766330000.0):
        _announce(sat)

    calls = sat.state.tts_player.mock_calls
    scheduled = call.schedule_next_play(1766330000.123, 0.0, 10.0)
    assert scheduled in calls
    assert calls.index(scheduled) < [c[0] for c in calls].index("play")


def test_the_start_time_applies_once(tmp_path):
    sat = make_satellite(tmp_path)
    _set_start(sat)
    with _at(1766330000.0):
        _announce(sat)
        sat.state.tts_player.reset_mock()
        _announce(sat)

    sat.state.tts_player.schedule_next_play.assert_not_called()


def test_announcement_without_start_time_is_unchanged(tmp_path):
    sat = make_satellite(tmp_path)
    _announce(sat)
    sat.state.tts_player.schedule_next_play.assert_not_called()


def test_expired_start_time_is_ignored(tmp_path):
    sat = make_satellite(tmp_path, {"timed_announcement_expiry_s": 5.0})
    _set_start(sat)
    with _at(1766330006.0):
        _announce(sat)
    sat.state.tts_player.schedule_next_play.assert_not_called()


def test_media_player_announcement_leaves_the_start_time_for_home_assistant(tmp_path):
    sat = make_satellite(tmp_path)
    _set_start(sat)
    sat.state.media_player_entity.play("http://x/b.mp3", announcement=True)
    assert sat.state.announcement_start_entity.value == START


def test_schedule_not_taken_by_the_pipeline_is_dropped(tmp_path):
    sat = make_satellite(tmp_path)
    _set_start(sat)
    with _at(1766330000.0), patch.object(sat.pipeline, "announce"):
        _announce(sat)
    sat.state.tts_player.clear_schedule.assert_called_once()


def test_output_delay_is_saved_and_used(tmp_path):
    sat = make_satellite(tmp_path)
    entity = sat.state.announcement_output_delay_entity
    list(sat.handle_message(NumberCommandRequest(key=entity.key, state=175)))
    assert sat.state.preferences.announcement_output_delay_ms == 175

    _set_start(sat)
    with _at(1766330000.0):
        _announce(sat)
    assert sat.state.tts_player.schedule_next_play.call_args.args[1] == 0.175


def test_start_too_far_ahead_plays_as_today(tmp_path):
    sat = make_satellite(tmp_path, {"timed_announcement_max_lead_s": 60.0})
    _set_start(sat, "1766330000123")
    with _at(1766330000.0):
        _announce(sat)
    sat.state.tts_player.schedule_next_play.assert_not_called()
