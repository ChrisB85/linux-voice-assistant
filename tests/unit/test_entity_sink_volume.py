"""Tests for the sink volume that follows an on/off entity of Home Assistant (--sink-volume-entity)."""

import asyncio
from unittest.mock import MagicMock, call

import pytest

from linux_voice_assistant.player.entity_sink_volume import EntitySinkVolume, create_entity_sink_volume, start_entity_sink_volume
from linux_voice_assistant.player.system_volume import SystemVolume

NIGHT = "input_boolean.night_mode"


@pytest.fixture(name="sink")
def sink_fixture():
    return MagicMock(spec=SystemVolume)


@pytest.fixture(name="volume")
def volume_fixture(sink):
    return EntitySinkVolume(NIGHT, on_percent=43.0, off_percent=58.5, system_volume=sink)


def test_each_state_sets_its_volume(volume, sink):
    assert volume.set_state(NIGHT, "on")
    assert volume.set_state(NIGHT, "off")
    assert sink.set_volume.call_args_list == [call(0.43), call(0.585)]


def test_a_repeated_state_is_applied_again(volume, sink):
    volume.set_state(NIGHT, "on")
    volume.set_state(NIGHT, "on")
    assert sink.set_volume.call_count == 2


@pytest.mark.parametrize("state", ["unavailable", "unknown", ""])
def test_an_unusable_state_keeps_the_volume(volume, sink, state):
    assert volume.set_state(NIGHT, state)
    sink.set_volume.assert_not_called()


def test_other_entities_are_ignored(volume, sink):
    assert not volume.set_state("input_boolean.guests", "on")
    sink.set_volume.assert_not_called()


def test_nothing_is_created_without_an_entity():
    assert create_entity_sink_volume(None, None, None, ("pulse", None), hardware_sync=False) is None


def test_created_for_the_sinks_of_the_output_devices():
    volume = create_entity_sink_volume(NIGHT, 90.0, 100.0, ("pulse/speaker", "pulse/music"), hardware_sync=False)
    assert volume is not None
    assert volume.entity_id == NIGHT
    assert volume.system_volume.sinks == ("speaker", "music")


@pytest.mark.parametrize(
    ("entity_id", "on_percent", "off_percent", "hardware_sync"),
    [
        (NIGHT, None, 100.0, False),
        (NIGHT, 90.0, None, False),
        (None, 90.0, None, False),
        (NIGHT, 101.0, 100.0, False),
        (NIGHT, 90.0, -1.0, False),
        (NIGHT, 90.0, 100.0, True),
    ],
)
def test_wrong_options_are_refused(entity_id, on_percent, off_percent, hardware_sync):
    with pytest.raises(ValueError):
        create_entity_sink_volume(entity_id, on_percent, off_percent, ("pulse", None), hardware_sync=hardware_sync)


async def test_start_follows_the_sound_server_only_with_an_entity(volume, sink):
    assert start_entity_sink_volume(None) is None
    task = asyncio.create_task(asyncio.sleep(0))
    sink.start.return_value = task
    assert start_entity_sink_volume(volume) is task
    await task
