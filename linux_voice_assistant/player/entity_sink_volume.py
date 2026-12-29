"""
Sets the volume of the output device from an on/off entity of Home Assistant (``--sink-volume-entity``), for example a night mode switch.

Home Assistant sends the state of the entity when it connects and on every change (LVA subscribes to it through the ESPHome API). The
volume goes to the sink in PulseAudio/PipeWire, so it is separate from LVA's own volume and lowers everything that plays on that sink.
"""

import asyncio
import logging
from typing import Dict, Optional, Sequence

from .system_volume import SystemVolume, output_sinks

_LOGGER = logging.getLogger(__name__)


class EntitySinkVolume:
    """Sets one sink volume while the entity is on and another one while it is off."""

    def __init__(self, entity_id: str, on_percent: float, off_percent: float, system_volume: SystemVolume) -> None:
        """
        :param entity_id: The on/off entity in Home Assistant.
        :param on_percent: Sink volume while it is on, 0 to 100.
        :param off_percent: Sink volume while it is off, 0 to 100.
        :param system_volume: The sinks that get the volume.
        """
        self.entity_id = entity_id
        self.system_volume = system_volume
        self._percents: Dict[str, float] = {"on": on_percent, "off": off_percent}

    def set_state(self, entity_id: str, state: str) -> bool:
        """
        Take a state from Home Assistant. A state other than ``on`` and ``off`` (for example ``unavailable``) keeps the volume.
        :param entity_id: The entity the state belongs to.
        :param state: Its state.
        :return: False if it is another entity.
        """
        if entity_id != self.entity_id:
            return False
        percent = self._percents.get(state)
        if percent is None:
            _LOGGER.debug("%s is %s: the sink volume stays", entity_id, state or "(empty)")
            return True
        _LOGGER.info("%s is %s: sink volume %g %%", entity_id, state, percent)
        self.system_volume.set_volume(percent / 100)
        return True


def create_entity_sink_volume(
    entity_id: Optional[str],
    on_percent: Optional[float],
    off_percent: Optional[float],
    devices: Sequence[Optional[str]],
    hardware_sync: bool,
) -> Optional[EntitySinkVolume]:
    """
    Create the sink volume for ``--sink-volume-entity``.
    :param entity_id: ``--sink-volume-entity``, None turns it off.
    :param on_percent: ``--sink-volume-on``.
    :param off_percent: ``--sink-volume-off``.
    :param devices: ``--audio-output-device`` and ``--music-output-device`` (None if not set).
    :param hardware_sync: Whether ``--enable-volume-hardware-sync`` already sets the volume of the sinks.
    :return: The sink volume, None when turned off.
    :raises ValueError: If the options do not fit together.
    """
    if not entity_id and on_percent is None and off_percent is None:
        return None
    if not entity_id or on_percent is None or off_percent is None:
        raise ValueError("--sink-volume-entity, --sink-volume-on and --sink-volume-off need each other")
    if not all(0 <= percent <= 100 for percent in (on_percent, off_percent)):
        raise ValueError("--sink-volume-on and --sink-volume-off must be between 0 and 100")
    if hardware_sync:
        raise ValueError("--sink-volume-entity cannot be used with --enable-volume-hardware-sync 1, both set the volume of the sink")
    return EntitySinkVolume(entity_id, on_percent, off_percent, SystemVolume(output_sinks(devices)))


def start_entity_sink_volume(volume: Optional[EntitySinkVolume]) -> "Optional[asyncio.Task[None]]":
    """
    Start setting the sinks. Must be called on the event loop. A sink volume changed by someone else stays until the next state.
    :param volume: The sink volume, None when turned off.
    :return: The task, to be cancelled on shutdown, None when turned off.
    """
    if volume is None:
        return None
    return volume.system_volume.start(lambda _volume: None)
