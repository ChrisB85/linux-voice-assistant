"""
Creates and starts the Sendspin bridge: the client of the control socket and, in ``pulse`` duck mode, the ducker of the sound stream.

Kept out of ``__main__.py`` so that the start of LVA only needs one call before and one after the server state is built.
"""

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Optional, Tuple

from .player import CONTROL_SOCKET_NAME, DUCK_MODE_PULSE, SendspinPlayer
from .pulse_stream_ducker import SENDSPIN_APPLICATION_NAME, LevelCap, OwnedStreamDucker, PulseStreamDucker, StreamDuck

if TYPE_CHECKING:
    from ..models import Preferences, ServerState

_LOGGER = logging.getLogger(__name__)


def create_sendspin_player(
    enabled: bool,
    control_dir: str,
    duck_mode: str,
    preferences: "Preferences",
    duck_max_volume: Optional[int] = None,
    owner_caps: Optional[Mapping[str, int]] = None,
) -> Tuple[Optional[SendspinPlayer], Optional[PulseStreamDucker]]:
    """
    Create the client of the Sendspin player.
    :param enabled: Whether the Sendspin bridge is on (``--enable-sendspin-bridge``).
    :param control_dir: Directory that holds ``control.sock`` (``--sendspin-control-dir``).
    :param duck_mode: ``pulse``, ``stop`` or ``duck`` (``--sendspin-player-duck-mode``).
    :param preferences: The preferences, for a ducking of the sound stream that an earlier run did not restore.
    :param duck_max_volume: The most the player sounds like while ducked (``--sendspin-duck-max-volume``), None ducks to half.
    :param owner_caps: Caps of single owners instead of ``duck_max_volume`` (``--sendspin-duck-peer-max-volume``).
    :return: The client and the ducker of the sound stream (only in ``pulse`` mode), both None if the bridge is off.
    """
    if not enabled:
        _LOGGER.debug("Sendspin bridge is off")
        return None, None

    socket_path = Path(control_dir) / CONTROL_SOCKET_NAME
    stream_ducker: Optional[PulseStreamDucker] = None
    if duck_mode == DUCK_MODE_PULSE:
        stream_ducker = PulseStreamDucker(SENDSPIN_APPLICATION_NAME, saved=_saved_stream_duck(preferences))

    _LOGGER.debug("Sendspin bridge is on, control socket: %s, duck mode: %s", socket_path, duck_mode)
    return SendspinPlayer(socket_path, duck_mode=duck_mode, stream_ducker=stream_ducker, duck_max_volume=duck_max_volume, owner_caps=owner_caps), stream_ducker


def start_sendspin_bridge(state: "ServerState", stream_ducker: Optional[PulseStreamDucker]) -> Optional["asyncio.Task[None]"]:
    """
    Start polling the Sendspin player and, in ``pulse`` mode, ducking its sound stream. Must be called on the event loop.
    :param state: The server state, its ``sendspin_player`` is the client from :func:`create_sendspin_player`.
    :param stream_ducker: The ducker of the sound stream, None outside ``pulse`` mode.
    :return: The task of the stream ducker, to be cancelled on shutdown, None if there is none.
    """
    player = state.sendspin_player
    if player is None:
        return None

    def save_group_duck(volume_from: Optional[int], volume_to: Optional[int]) -> None:
        state.preferences.sendspin_ducked_from = volume_from
        state.preferences.sendspin_ducked_to = volume_to
        state.preferences.save(state.preferences_path)

    player.set_duck_persistence(save_group_duck, (state.preferences.sendspin_ducked_from, state.preferences.sendspin_ducked_to))
    player.start_polling(lambda status: state.media_player_entity.on_sendspin_status(status) if state.media_player_entity else None)

    if stream_ducker is None:
        return None

    def save_stream_duck(duck: Optional[StreamDuck]) -> None:
        state.preferences.sendspin_stream_ducked_from = duck.original if duck is not None else None
        state.preferences.sendspin_stream_ducked_to = duck.ducked if duck is not None else None
        state.preferences.save(state.preferences_path)

    return stream_ducker.start(save_stream_duck)


def create_server_stream_ducker(
    server: Optional[str],
    application_name: str,
    preferences: "Preferences",
    max_level: Optional[float] = None,
    db_per_level: Optional[float] = None,
    owner_max_levels: Optional[Mapping[str, float]] = None,
) -> Optional[OwnedStreamDucker]:
    """
    Create the ducker of a player's stream in another sound server, for a player whose control socket LVA cannot reach
    (for example the Local Audio add-on on the Home Assistant host).
    :param server: Address of that sound server in the form of ``PULSE_SERVER`` (``--duck-stream-server``), None turns it off.
    :param application_name: Application name of the player's stream (``--duck-stream-application``).
    :param preferences: The preferences, for a ducking that an earlier run did not restore.
    :param max_level: Duck down to this level of ``--duck-stream-level-entity`` (``--duck-stream-max-level``), None ducks to half.
    :param db_per_level: dB of one level step (``--duck-stream-db-per-level``), needed with ``max_level`` and ``owner_max_levels``.
    :param owner_max_levels: Levels of single owners instead of ``max_level`` (``--duck-stream-peer-max-level``).
    :return: The ducker, None if there is no server.
    """
    if not server:
        return None
    saved = _stream_duck(preferences.server_stream_ducked_from, preferences.server_stream_ducked_to)
    _LOGGER.debug("Ducking the stream of %s in the sound server %s", application_name, server)
    cap = LevelCap(max_level=max_level, db_per_level=db_per_level) if max_level is not None and db_per_level is not None else None
    owner_caps = {owner: LevelCap(max_level=level, db_per_level=db_per_level) for owner, level in (owner_max_levels or {}).items()} if db_per_level is not None else {}
    return OwnedStreamDucker(PulseStreamDucker(application_name, saved=saved, server=server, stream_required=False), cap=cap, owner_caps=owner_caps)


def start_server_stream_ducker(state: "ServerState") -> Optional["asyncio.Task[None]"]:
    """
    Start the ducker from :func:`create_server_stream_ducker`. Must be called on the event loop.
    :param state: The server state, its ``music_stream_ducker`` is the ducker.
    :return: The task of the ducker, to be cancelled on shutdown, None if there is none.
    """
    owned = state.music_stream_ducker
    if owned is None:
        return None

    def save_duck(duck: Optional[StreamDuck]) -> None:
        state.preferences.server_stream_ducked_from = duck.original if duck is not None else None
        state.preferences.server_stream_ducked_to = duck.ducked if duck is not None else None
        state.preferences.save(state.preferences_path)

    return owned.ducker.start(save_duck)


def _saved_stream_duck(preferences: "Preferences") -> Optional[StreamDuck]:
    return _stream_duck(preferences.sendspin_stream_ducked_from, preferences.sendspin_stream_ducked_to)


def _stream_duck(original: Optional[float], ducked: Optional[float]) -> Optional[StreamDuck]:
    if original is None or ducked is None:
        return None
    return StreamDuck(original=original, ducked=ducked)
