"""
Ducks the music while another satellite is in a conversation (``--duck-for-satellite``).

Home Assistant sends the state of the other satellites' ``assist_satellite`` entities (LVA subscribes to them through the ESPHome
API). While one of them listens, processes or responds, the music is ducked with its own owner, so its cap can differ from the one of
the satellite's own conversation (``--duck-stream-peer-max-level``, ``--sendspin-duck-peer-max-volume``). The music comes back a
moment after the last of them has left the turn, so a follow-up question does not raise it in between.
"""

import logging
import threading
from typing import Callable, Dict, Iterable, Optional, Tuple

_LOGGER = logging.getLogger(__name__)

PEER_CONVERSATION_OWNER = "peer_conversation"
TURN_STATES = frozenset({"listening", "processing", "responding"})


class PeerConversationDucking:
    """Follows the states of other satellites and asks for ducking while one of them is in a turn."""

    def __init__(
        self,
        entity_ids: Iterable[str],
        duck: Callable[..., None],
        unduck: Callable[..., None],
        release_delay: float,
        timer_factory: Callable[[float, Callable[[], None]], threading.Timer] = threading.Timer,
    ) -> None:
        """
        :param entity_ids: The ``assist_satellite`` entities of the other satellites in Home Assistant.
        :param duck: Called with ``owner=`` when the first of them starts a turn (``ServerState.duck_music``).
        :param unduck: Called with ``owner=`` when the last of them has been out of a turn for ``release_delay``.
        :param release_delay: Seconds the music stays ducked after the last turn ended, 0 releases at once.
        :param timer_factory: Creates the release timer (``threading.Timer``), replaced in tests.
        """
        self._entity_ids: Tuple[str, ...] = tuple(dict.fromkeys(entity_ids))
        self._duck = duck
        self._unduck = unduck
        self._release_delay = release_delay
        self._timer_factory = timer_factory
        self._in_turn: Dict[str, bool] = {}
        self._ducked = False
        self._timer: Optional[threading.Timer] = None
        self._lock = threading.Lock()

    @property
    def entity_ids(self) -> Tuple[str, ...]:
        """The entities LVA subscribes to in Home Assistant."""
        return self._entity_ids

    def set_state(self, entity_id: str, state: str) -> bool:
        """
        Take a state of another satellite from Home Assistant.
        :param entity_id: The entity the state belongs to.
        :param state: Its state, for example ``listening`` or ``idle``.
        :return: False if the entity is not one of the other satellites.
        """
        if entity_id not in self._entity_ids:
            return False
        with self._lock:
            self._in_turn[entity_id] = state in TURN_STATES
            talking = sorted(e for e, in_turn in self._in_turn.items() if in_turn)
            _LOGGER.debug("Satellite %s is %s (in a turn: %s)", entity_id, state, talking or "none")
            if talking:
                self._cancel_timer()
                if self._ducked:
                    return True
                self._ducked = True
                duck = True
            else:
                if not self._ducked or self._timer is not None:
                    return True
                if self._release_delay > 0:
                    self._timer = self._timer_factory(self._release_delay, self._release)
                    self._timer.daemon = True
                    self._timer.start()
                    return True
                self._ducked = False
                duck = False
        if duck:
            _LOGGER.info("Another satellite is in a conversation: ducking the music")
            self._duck(owner=PEER_CONVERSATION_OWNER)
        else:
            _LOGGER.info("No other satellite is in a conversation: the music comes back")
            self._unduck(owner=PEER_CONVERSATION_OWNER)
        return True

    def reset(self) -> None:
        """Forget the other satellites and release the ducking at once (the connection to Home Assistant was lost)."""
        with self._lock:
            self._cancel_timer()
            self._in_turn.clear()
            if not self._ducked:
                return
            self._ducked = False
        _LOGGER.info("Ducking for other satellites released: no connection to Home Assistant")
        self._unduck(owner=PEER_CONVERSATION_OWNER)

    def _release(self) -> None:
        with self._lock:
            self._timer = None
            if not self._ducked or any(self._in_turn.values()):
                return
            self._ducked = False
        _LOGGER.info("No other satellite is in a conversation: the music comes back")
        self._unduck(owner=PEER_CONVERSATION_OWNER)

    def _cancel_timer(self) -> None:
        """Expects the lock to be held."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
