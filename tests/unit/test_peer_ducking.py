"""Tests for ducking the music while another satellite is in a conversation (--duck-for-satellite)."""

from unittest.mock import MagicMock, call

import pytest

from linux_voice_assistant.peer_ducking import PEER_CONVERSATION_OWNER, PeerConversationDucking

HALL = "assist_satellite.hall"
OTHER = "assist_satellite.other"


class FakeTimer:
    """A threading.Timer that runs only when the test fires it."""

    created: list = []

    def __init__(self, interval, function):
        self.interval = interval
        self.function = function
        self.cancelled = False
        self.daemon = False
        FakeTimer.created.append(self)

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.function()


@pytest.fixture(name="peer")
def peer_fixture():
    FakeTimer.created = []
    duck, unduck = MagicMock(), MagicMock()
    peer = PeerConversationDucking([HALL, OTHER], duck, unduck, release_delay=2.0, timer_factory=FakeTimer)
    return peer, duck, unduck


def test_a_turn_of_the_other_satellite_ducks_once(peer):
    peer, duck, unduck = peer
    assert peer.set_state(HALL, "listening") is True
    peer.set_state(HALL, "processing")
    peer.set_state(HALL, "responding")

    duck.assert_called_once_with(owner=PEER_CONVERSATION_OWNER)
    unduck.assert_not_called()


def test_the_end_of_the_turn_releases_after_the_delay(peer):
    peer, _, unduck = peer
    peer.set_state(HALL, "responding")
    peer.set_state(HALL, "idle")

    unduck.assert_not_called()
    assert FakeTimer.created[-1].interval == 2.0
    FakeTimer.created[-1].fire()
    unduck.assert_called_once_with(owner=PEER_CONVERSATION_OWNER)


def test_a_follow_up_within_the_delay_keeps_the_music_ducked(peer):
    peer, duck, unduck = peer
    peer.set_state(HALL, "responding")
    peer.set_state(HALL, "idle")
    peer.set_state(HALL, "listening")
    FakeTimer.created[0].fire()

    duck.assert_called_once()
    unduck.assert_not_called()


def test_music_stays_ducked_while_any_satellite_talks(peer):
    peer, _, unduck = peer
    peer.set_state(HALL, "listening")
    peer.set_state(OTHER, "listening")
    peer.set_state(HALL, "idle")
    assert not FakeTimer.created

    peer.set_state(OTHER, "unavailable")
    FakeTimer.created[-1].fire()
    unduck.assert_called_once()


def test_other_entities_are_ignored(peer):
    peer, duck, _ = peer
    assert peer.set_state("number.level", "listening") is False
    duck.assert_not_called()


def test_idle_without_a_turn_does_nothing(peer):
    peer, duck, unduck = peer
    peer.set_state(HALL, "idle")
    assert not FakeTimer.created
    duck.assert_not_called()
    unduck.assert_not_called()


def test_reset_releases_at_once(peer):
    peer, _, unduck = peer
    peer.set_state(HALL, "responding")
    peer.reset()
    unduck.assert_called_once_with(owner=PEER_CONVERSATION_OWNER)

    peer.reset()
    unduck.assert_called_once()


def test_reset_cancels_a_pending_release(peer):
    peer, _, unduck = peer
    peer.set_state(HALL, "responding")
    peer.set_state(HALL, "idle")
    peer.reset()
    FakeTimer.created[-1].fire()
    assert unduck.mock_calls == [call(owner=PEER_CONVERSATION_OWNER)]


def test_no_delay_releases_at_once():
    duck, unduck = MagicMock(), MagicMock()
    peer = PeerConversationDucking([HALL], duck, unduck, release_delay=0.0)
    peer.set_state(HALL, "listening")
    peer.set_state(HALL, "idle")
    unduck.assert_called_once_with(owner=PEER_CONVERSATION_OWNER)


def test_entity_ids_are_kept_in_order():
    peer = PeerConversationDucking([HALL, OTHER], MagicMock(), MagicMock(), release_delay=1.0)
    assert peer.entity_ids == (HALL, OTHER)


def test_peer_caps_name_the_owner_only_when_a_cap_is_given():
    from linux_voice_assistant.__main__ import _peer_caps  # pylint: disable=import-outside-toplevel

    assert _peer_caps(12.0) == {PEER_CONVERSATION_OWNER: 12.0}
    assert not _peer_caps(None)
