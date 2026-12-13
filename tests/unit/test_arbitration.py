"""Tests for the arbitration between satellites that heard one wake word (arbitration.Arbiter)."""

import json
import time

from linux_voice_assistant.arbitration import Arbiter, parse_pair_offsets, parse_peers

PEER = ("10.0.0.2", 6056)


class Rig:
    """An arbiter with a hand-driven clock; the window's end runs when the test calls `end()`."""

    def __init__(self, name="room", offset_db=0.0, peers=(PEER,), repeats=1, pair_offsets=None):
        self.now = 100.0
        self.sent = []
        self.pending = []
        self.won = 0
        self.a = Arbiter(name, list(peers), 0.15, offset_db, clock=lambda: self.now, send=lambda d, p: self.sent.append((json.loads(d), p)),
                         schedule=lambda delay, fn: self.pending.append(fn), repeats=repeats, repeat_interval_s=0.04,
                         pair_offsets=pair_offsets or {})

    def peer(self, score, word="Alexa", name="mirror", address=PEER[0], claim_id=None):
        msg = {"name": name, "word": word, "score": score}
        if claim_id is not None:
            msg["id"] = claim_id
        self.a.received(json.dumps(msg).encode(), address)

    def claim(self, snr, word="Alexa"):
        self.a.claim(word, snr, self._win)

    def _win(self):
        self.won += 1

    def end(self):
        for fn in self.pending:
            fn()
        self.pending.clear()


def test_the_higher_score_starts_and_the_claim_goes_to_every_peer():
    r = Rig()
    r.claim(35)
    assert [(m["name"], m["word"], m["score"], p) for m, p in r.sent] == [("room", "Alexa", 35.0, PEER)]
    r.now += 0.05
    r.peer(30)
    r.end()
    assert r.won == 1


def test_a_peer_that_heard_it_better_takes_it_whether_it_claimed_before_or_after():
    # 2026-11-11 living room: the hallway reported first with SNR 30, the room 62 ms later with 35; the hallway must yield
    before = Rig(name="mirror")
    before.peer(35, name="room")
    before.now += 0.06
    before.claim(30)
    before.end()
    after = Rig(name="mirror")
    after.claim(30)
    after.now += 0.06
    after.peer(35, name="room")
    after.end()
    assert before.won == after.won == 0


def test_the_offset_from_the_configuration_counts():
    # 2026-11-11 bedroom: the hallway's microphone heard it with SNR 39, the bedroom's with 35; the hallway's offset -6 gives it to the bedroom
    r = Rig(name="mirror", offset_db=-6)
    r.claim(39)
    r.peer(35, name="bedroom")
    r.end()
    assert r.won == 0 and r.sent[0][0]["score"] == 33.0


def test_claims_outside_the_window_or_of_another_word_do_not_compete():
    r = Rig()
    r.peer(50)                                    # an earlier wake word
    r.now += 1.0
    r.peer(50, word="Hey Jarvis")
    r.claim(20)
    r.end()
    assert r.won == 1


def test_only_configured_peers_count():
    r = Rig()
    r.peer(50, address="10.0.0.99")
    r.a.received(b"not json", PEER[0])
    r.claim(20)
    r.end()
    assert r.won == 1


def test_equal_scores_go_to_the_same_satellite_on_both_sides():
    a, b = Rig(name="bedroom"), Rig(name="mirror")
    a.claim(30)
    a.peer(30, name="mirror")
    b.claim(30)
    b.peer(30, name="bedroom")
    a.end()
    b.end()
    assert (a.won, b.won) == (1, 0)


def test_without_peers_or_history_it_starts_at_once():
    lone = Rig(peers=())
    lone.claim(20)
    early = Rig()
    early.claim(None)                              # the satellite just started: no history for an SNR
    assert lone.won == early.won == 1 and not early.sent and not lone.pending


def test_two_arbiters_talk_over_udp():
    won = []
    a = Arbiter("room", [("127.0.0.1", 46102)], 0.2)
    b = Arbiter("mirror", [("127.0.0.1", 46101)], 0.2)
    a.start(46101)
    b.start(46102)
    a.claim("Alexa", 35, lambda: won.append("room"))
    b.claim("Alexa", 30, lambda: won.append("mirror"))
    deadline = time.monotonic() + 2
    while not won and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.3)
    assert won == ["room"]


def test_a_lost_datagram_is_covered_by_the_repeats():
    # 2026-11-17 22:41:55 living room: both satellites heard it in the same millisecond, the room's single datagram to the hallway was lost
    # on Wi-Fi (3 % loss), so the hallway won against nobody (-44 vs the room's -32) and both played the wake sound
    r = Rig(repeats=3)
    r.claim(35)
    r.end()                                        # the repeats go out from the scheduler before the decision
    copies = [m for m, _ in r.sent]
    assert len(copies) == 3 and len({m["id"] for m in copies}) == 1
    hallway = Rig(name="mirror")
    hallway.claim(30)
    hallway.peer(35, name="room", claim_id=copies[0]["id"])   # only a later copy arrived
    hallway.end()
    assert hallway.won == 0


def test_copies_of_one_claim_count_once():
    r = Rig()
    for _ in range(3):
        r.peer(50, claim_id="x1")
    r.peer(50, claim_id="x2")                      # another claim of the same peer is not a copy
    assert len(r.a._claims) == 2


def test_one_repeat_sends_a_single_datagram():
    r = Rig(repeats=1)
    r.claim(35)
    r.end()
    assert len(r.sent) == 1


def test_peers_are_parsed_with_the_default_port():
    assert parse_peers("127.0.0.1, 127.0.0.2:7000,", 6056) == [("127.0.0.1", 6056), ("127.0.0.2", 7000)]


def test_detections_of_the_same_word_during_its_window_make_one_claim():
    # 2026-12-02 19:57:09 (v2.0.0, refractory 0 by default): one "Okay Nabu" was detected in 5 audio chunks before the pipeline started,
    # so 5 claims went out and 5 windows were decided
    r = Rig()
    r.claim(-27.0)
    r.now += 0.05
    r.claim(-27.0)
    assert len(r.sent) == 1
    r.end()
    assert r.won == 1


def test_a_new_claim_after_the_window_is_decided():
    r = Rig()
    r.claim(-27.0)
    r.end()
    r.now += 5
    r.claim(-27.0)
    r.end()
    assert len(r.sent) == 2
    assert r.won == 2


def test_another_word_during_the_window_is_claimed():
    r = Rig()
    r.claim(-27.0, word="Alexa")
    r.claim(-27.0, word="Okay Nabu")
    assert len(r.sent) == 2


class PeerOnlyRig(Rig):
    """A rig that also records the peers' claims this satellite did not answer with its own."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.unanswered = []
        self.a.on_peer_only = self.unanswered.append


def test_a_peer_claim_without_an_own_claim_is_reported_after_the_window():
    # 2026-12-07 09:05:17 the hallway took "Alexa" said in the living room: the room never claimed, so nothing showed how close it was
    r = PeerOnlyRig()
    r.peer(-44, name="mirror")
    assert r.unanswered == []                            # the own detection may still come within the window
    r.end()
    assert [(c.name, c.word, c.score) for c in r.unanswered] == [("mirror", "Alexa", -44.0)]


def test_a_peer_claim_answered_by_an_own_claim_is_not_reported():
    for own_first in (True, False):
        r = PeerOnlyRig()
        if own_first:
            r.claim(-32)
            r.now += 0.05
            r.peer(-39)
        else:
            r.peer(-39)
            r.now += 0.05
            r.claim(-32)
        r.end()
        assert r.unanswered == []


def test_an_own_claim_of_another_word_does_not_answer_a_peer_claim():
    r = PeerOnlyRig()
    r.claim(-32, word="Okay Nabu")
    r.peer(-39, word="Alexa")
    r.end()
    assert [c.word for c in r.unanswered] == ["Alexa"]


def test_copies_of_one_peer_claim_are_reported_once():
    r = PeerOnlyRig()
    r.peer(-44, claim_id="abc")
    r.peer(-44, claim_id="abc")
    r.end()
    assert len(r.unanswered) == 1


def test_without_a_listener_peer_claims_are_only_kept():
    r = Rig()
    r.peer(-44)
    r.end()
    assert r.won == 0


def test_one_word_claimed_by_two_peers_is_reported_once():
    # 2026-12-07 09:25:39 the bedroom logged two near misses for one "Alexa": one per claim of the hallway and the living room
    r = PeerOnlyRig(peers=(PEER, ("10.0.0.3", 6056)))
    r.peer(-40, name="mirror")
    r.now += 0.03
    r.peer(-35, name="room", address="10.0.0.3")
    r.end()
    assert [(c.name, c.score) for c in r.unanswered] == [("mirror", -40.0)]
    r.now += 5
    r.peer(-38, name="room", address="10.0.0.3")
    r.end()
    assert len(r.unanswered) == 2                        # a later word is reported again


def test_peer_claimed_tells_whether_a_peer_claimed_the_word_in_a_time_range():
    # a solo near miss of a word a peer claimed is the peer near miss already logged: one line per word
    r = Rig()
    r.peer(-40)
    assert r.a.peer_claimed("Alexa", 99.0, 101.0)
    assert not r.a.peer_claimed("Alexa", 100.5, 102.0)
    assert not r.a.peer_claimed("Okay Nabu", 99.0, 101.0)
    r.now += 10
    r.claim(-30)
    assert not r.a.peer_claimed("Alexa", 109.0, 111.0)   # own claims never count


class WeakRig(Rig):
    """A satellite whose own model may have peaked under its threshold on a word a peer claimed: `probe` answers with that score."""

    def __init__(self, name="room", probe_scores=(), margin_db=3.0, latest_s=0.15, **kw):
        super().__init__(name=name, **kw)
        self.a.weak_margin_db = margin_db
        self.a.weak_latest_s = latest_s
        self.probes = []
        self._scores = list(probe_scores)
        self.weak_won = 0
        self.a.weak_probe = self._probe

    def _probe(self, peer):
        self.probes.append(peer.word)
        score = self._scores.pop(0) if self._scores else None
        return None if score is None else (score, self._weak_win)

    def _weak_win(self):
        self.weak_won += 1

    def weak_peer(self, score, word="Alexa", name="mirror", address=PEER[0]):
        self.a.received(json.dumps({"name": name, "word": word, "score": score, "weak": True}).encode(), address)


def test_a_weak_claim_takes_the_word_from_a_detection_heard_much_quieter():
    # 2026-12-11 07:57:54 living room: the room's model gave "Alexa" 0.823 under its 0.85, the hallway detected it at -40 dB (after its
    # offset); the room heard it at -33 dB. The room claims weakly and starts; the hallway yields to it.
    room = WeakRig(probe_scores=[-33])
    room.peer(-40)
    assert [(m["word"], m["score"], m.get("weak")) for m, _ in room.sent] == [("Alexa", -33.0, True)]
    room.end()
    assert room.weak_won == 1 and room.won == 0
    hallway = Rig(name="mirror")
    hallway.a.weak_margin_db = 3.0                     # every satellite has the same margin (unit flag)
    hallway.claim(-40)
    hallway.now += 0.05
    hallway.a.received(json.dumps({"name": "room", "word": "Alexa", "score": -33.0, "weak": True}).encode(), PEER[0])
    hallway.end()
    assert hallway.won == 0


def test_a_weak_claim_within_the_margin_leaves_the_word_to_the_detection():
    # 2026-12-10 20:27:48: the hallway peaked under its threshold 1 dB over the room's detection; a near tie stays with the detection
    room = WeakRig(probe_scores=[-38])
    room.peer(-40)
    room.end()
    assert room.weak_won == 0
    hallway = Rig(name="mirror")
    hallway.a.weak_margin_db = 3.0                     # every satellite has the same margin (unit flag)
    hallway.claim(-40)
    hallway.a.received(json.dumps({"name": "room", "word": "Alexa", "score": -38.0, "weak": True}).encode(), PEER[0])
    hallway.end()
    assert hallway.won == 1


def test_a_weak_claim_never_starts_without_a_detection_in_its_window():
    r = WeakRig()
    r.a.claim("Alexa", -20, r._weak_win, weak=True)
    r.weak_peer(-50)                                   # another satellite under its threshold too: nobody detected the word
    r.end()
    assert r.weak_won == 0


def test_two_weak_claims_compete_by_score_and_need_the_margin_over_the_detection():
    r = WeakRig(probe_scores=[-30], peers=(PEER, ("10.0.0.3", 6056)))
    r.peer(-40)
    r.weak_peer(-28, name="bedroom", address="10.0.0.3")
    r.end()
    assert r.weak_won == 0                             # the bedroom's weak claim is higher and also 12 dB over the detection


def test_the_probe_is_asked_again_until_the_latest_time_for_a_weak_claim():
    # the satellite's own model may peak a little after the peer's claim arrives: the detections of one word spread up to ~250 ms
    r = WeakRig(probe_scores=[None, None, -30], latest_s=0.12)
    delays = []
    r.a._schedule = lambda delay, fn: (delays.append(delay), r.pending.append(fn))
    r.peer(-40)
    r.end()
    assert r.probes == ["Alexa"] * 3 and r.weak_won == 1
    late = WeakRig(latest_s=0.12)
    late.a._schedule = lambda delay, fn: late.pending.append(fn)
    late.peer(-40)
    late.end()
    assert len(late.probes) == 1 + 2                   # at 0, 40 and 80 ms (the copies' interval); 120 ms is the last moment, not past it


def test_no_probe_for_a_weak_peer_claim_or_a_word_this_satellite_claimed():
    r = WeakRig(probe_scores=[-30])
    r.weak_peer(-40)
    assert r.probes == []
    r.now += 5
    r.claim(-35)
    r.peer(-40)
    assert r.probes == []


def test_a_claim_without_the_weak_field_is_a_detection():
    # satellites on an older build send no "weak"
    r = WeakRig(probe_scores=[-30])
    r.a.received(json.dumps({"name": "mirror", "word": "Alexa", "score": -40}).encode(), PEER[0])
    r.end()
    assert r.weak_won == 1


def test_without_a_probe_peer_claims_make_no_weak_claim():
    r = Rig()
    r.peer(-40)
    r.end()
    assert r.sent == []


def test_an_own_detection_during_an_open_weak_claim_makes_it_a_detection():
    # 2026-12-12 21:30:57 kitchen: the hallway detected "Alexa" (-32 after its offset); the kitchen's model was still rising (0.692) when
    # the probe asked it, so the kitchen claimed weakly at -30; 40 ms later its model detected the word (0.963), but the open weak claim
    # swallowed the detection and the hallway kept the word on the 3 dB margin. The detection must go out and decide as a detection.
    kitchen = WeakRig(name="kitchen", probe_scores=[-30])
    kitchen.peer(-32)
    kitchen.now += 0.04
    kitchen.claim(-30)
    assert [(m["score"], bool(m.get("weak"))) for m, _ in kitchen.sent] == [(-30.0, True), (-30.0, False)]
    kitchen.end()
    assert kitchen.won == 1 and kitchen.weak_won == 0
    hallway = Rig(name="mirror")
    hallway.a.weak_margin_db = 3.0
    hallway.claim(-32)
    for m, _ in kitchen.sent:
        hallway.a.received(json.dumps(m).encode(), PEER[0])
    hallway.end()
    assert hallway.won == 0


def test_a_weak_claim_after_an_own_detection_changes_nothing():
    r = WeakRig(probe_scores=[-20])
    r.claim(-30)
    r.a.claim("Alexa", -20, r._weak_win, weak=True)
    assert len(r.sent) == 1 and not r.sent[0][0].get("weak")
    r.end()
    assert r.won == 1 and r.weak_won == 0


# 2026-12-13: from the right of the living room the hallway's C925e heard "Alexa" 7-16 dB louder than the room's microphone, from the
# hallway 22-33 dB; the hallway's -11 offset kept its pair with the bedroom right, so only the pair hallway/room gets -8 more.
PAIRS = {("mirror", "room"): -8.0}


def test_a_pair_offset_counts_against_that_peer_only():
    r = Rig(name="room", pair_offsets=PAIRS)
    r.claim(-29)                                         # the room after its offset 0
    r.peer(-27)                                          # the hallway after its -11: -35 against the room
    r.end()
    assert r.won == 1 and r.sent[0][0]["score"] == -29.0  # the score sent stays without the pair offset


def test_a_pair_offset_counts_the_same_on_the_other_side():
    r = Rig(name="mirror", offset_db=-11, pair_offsets=PAIRS)
    r.claim(-16)                                         # -27 after the offset, -35 against the room
    r.peer(-29, name="room")
    r.end()
    assert r.won == 0


def test_a_pair_offset_keeps_a_clear_hallway_word():
    r = Rig(name="mirror", offset_db=-11, pair_offsets=PAIRS)
    r.claim(-13)                                         # place A: the hallway 22 dB louder than the room
    r.peer(-35, name="room")
    r.end()
    assert r.won == 1


def test_a_pair_offset_does_not_touch_other_pairs():
    r = Rig(name="mirror", offset_db=-11, pair_offsets=PAIRS)
    r.claim(-16)                                         # -27 against the bedroom, no pair entry
    r.peer(-29, name="bedroom")
    r.end()
    assert r.won == 1


def test_pair_offsets_are_parsed():
    assert parse_pair_offsets("mirror/room=-8, kitchen/bedroom=+2.5") == {("mirror", "room"): -8.0, ("kitchen", "bedroom"): 2.5}
    assert parse_pair_offsets("") == {}
