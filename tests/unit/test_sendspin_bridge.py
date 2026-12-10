"""Tests for creating and starting the Sendspin bridge."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from linux_voice_assistant.models import Preferences
from linux_voice_assistant.sendspin.bridge import (
    create_sendspin_player,
    create_server_stream_ducker,
    start_sendspin_bridge,
    start_server_stream_ducker,
)
from linux_voice_assistant.sendspin.pulse_stream_ducker import LevelCap, OwnedStreamDucker, PulseStreamDucker, StreamDuck
from tests.unit.conftest import make_state


def test_bridge_off_creates_nothing():
    assert create_sendspin_player(False, "/run/sendspin-cli", "pulse", Preferences()) == (None, None)


def test_pulse_mode_creates_a_stream_ducker_with_the_saved_ducking():
    player, stream_ducker = create_sendspin_player(True, "/run/sendspin-cli", "pulse", Preferences(sendspin_stream_ducked_from=0.8, sendspin_stream_ducked_to=0.4))

    assert player is not None
    assert player._socket_path == str(Path("/run/sendspin-cli/control.sock"))  # pylint: disable=protected-access
    assert isinstance(stream_ducker, PulseStreamDucker)
    assert stream_ducker._duck == StreamDuck(original=0.8, ducked=0.4)  # pylint: disable=protected-access


def test_stop_and_duck_mode_have_no_stream_ducker():
    for mode in ("stop", "duck"):
        player, stream_ducker = create_sendspin_player(True, "/tmp", mode, Preferences())
        assert player is not None
        assert stream_ducker is None


def test_start_without_player_does_nothing(tmp_path):
    assert start_sendspin_bridge(make_state(tmp_path), None) is None


def test_start_polls_and_saves_the_group_ducking(tmp_path):
    player = MagicMock()
    state = make_state(tmp_path, sendspin_player=player)
    state.preferences.sendspin_ducked_from = 80
    state.preferences.sendspin_ducked_to = 40

    assert start_sendspin_bridge(state, None) is None

    player.start_polling.assert_called_once()
    save, saved = player.set_duck_persistence.call_args.args
    assert saved == (80, 40)
    save(None, None)
    assert Preferences.from_dict(json.loads(state.preferences_path.read_text())).sendspin_ducked_from is None


async def test_start_runs_the_stream_ducker_and_saves_its_ducking(tmp_path):
    state = make_state(tmp_path, sendspin_player=MagicMock())
    stream_ducker = MagicMock()
    assert start_sendspin_bridge(state, stream_ducker) is stream_ducker.start.return_value

    save = stream_ducker.start.call_args.args[0]
    save(StreamDuck(original=0.8, ducked=0.4))
    assert (state.preferences.sendspin_stream_ducked_from, state.preferences.sendspin_stream_ducked_to) == (0.8, 0.4)
    save(None)
    assert (state.preferences.sendspin_stream_ducked_from, state.preferences.sendspin_stream_ducked_to) == (None, None)


def test_no_server_stream_ducker_without_a_server():
    assert create_server_stream_ducker(None, "sendspin-cli", Preferences()) is None


def test_server_stream_ducker_uses_the_server_and_the_saved_ducking():
    owned = create_server_stream_ducker("unix:/run/lva/ha-pulse.sock", "sendspin-cli", Preferences(server_stream_ducked_from=0.8, server_stream_ducked_to=0.4))

    assert isinstance(owned, OwnedStreamDucker)
    ducker = owned.ducker
    assert ducker._server == "unix:/run/lva/ha-pulse.sock"  # pylint: disable=protected-access
    assert ducker.application_name == "sendspin-cli"
    assert ducker._stream_required is False  # pylint: disable=protected-access
    assert ducker._duck == StreamDuck(original=0.8, ducked=0.4)  # pylint: disable=protected-access


def test_start_without_server_stream_ducker_does_nothing(tmp_path):
    assert start_server_stream_ducker(make_state(tmp_path)) is None


def test_start_runs_the_server_stream_ducker_and_saves_its_ducking(tmp_path):
    ducker = MagicMock()
    state = make_state(tmp_path, music_stream_ducker=OwnedStreamDucker(ducker))

    assert start_server_stream_ducker(state) is ducker.start.return_value

    save = ducker.start.call_args.args[0]
    save(StreamDuck(original=0.8, ducked=0.4))
    saved = Preferences.from_dict(json.loads(state.preferences_path.read_text()))
    assert (saved.server_stream_ducked_from, saved.server_stream_ducked_to) == (0.8, 0.4)
    save(None)
    assert state.preferences.server_stream_ducked_from is None


def test_bridge_passes_the_duck_cap_to_the_player():
    player, _ = create_sendspin_player(True, "/run/sendspin-cli", "pulse", Preferences(), duck_max_volume=25)
    assert player._duck_max_volume == 25  # pylint: disable=protected-access


def test_server_stream_ducker_gets_the_level_cap():
    owned = create_server_stream_ducker("unix:/x.sock", "sendspin-cli", Preferences(), max_level=8, db_per_level=2.0)
    assert owned._cap == LevelCap(max_level=8, db_per_level=2.0)  # pylint: disable=protected-access
    assert create_server_stream_ducker("unix:/x.sock", "sendspin-cli", Preferences())._cap is None  # pylint: disable=protected-access


def test_bridge_passes_the_owner_caps_to_the_player():
    player, _ = create_sendspin_player(True, "/run/sendspin-cli", "pulse", Preferences(), duck_max_volume=25, owner_caps={"peer_conversation": 40})
    assert player._owner_caps == {"peer_conversation": 40}  # pylint: disable=protected-access


def test_server_stream_ducker_gets_the_owner_caps():
    owned = create_server_stream_ducker("unix:/x.sock", "sendspin-cli", Preferences(), max_level=8, db_per_level=2.0, owner_max_levels={"peer_conversation": 12})
    assert owned._owner_caps == {"peer_conversation": LevelCap(max_level=12, db_per_level=2.0)}  # pylint: disable=protected-access
