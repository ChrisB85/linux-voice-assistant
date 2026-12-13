"""Which satellite answers a wake word that several of them heard: the one that heard it best, not the first to report it.

Home Assistant keeps the first satellite to report a wake word and turns the others away (duplicate_wake_up_detected). In neighbouring
rooms that is close to random: on 2026-11-11 the hallway took 2 of 4 wake words said in the living room, reporting ~50 ms earlier.
Here each satellite that detects a wake word sends its score (wake_metrics.SCORES: the word's level or its SNR, plus its own offset) to its peers over UDP, waits
`window_s`, and starts the conversation only when no peer claimed the same word with a higher score within `window_s` before or after
its own claim. A satellite with no peers, or whose peers are down, starts after the window as before.
Only datagrams from the configured peers' addresses count. A claim goes out `repeats` times (one id, copies `repeat_interval_s` apart),
because over Wi-Fi a single lost datagram made both satellites start (2026-11-17); the copies count once.
A peer's claim this satellite did not answer with its own claim of the word within the window goes to `on_peer_only` after the window,
so the satellite can log how close its own model came.
A nearer satellite whose model stayed just under its threshold used to lose the word to a farther one that detected it (2026-12-11:
the living room heard "Alexa" 7 dB louder at 0.823 under its 0.85, the hallway took it). With `weak_probe` set, a peer's detection
asks this satellite's model about the same word until `weak_latest_s` after the claim arrived; a peak the probe accepts goes out as a
weak claim. A weak claim beats a detection only by `weak_margin_db` or more, never starts without a detection in its window, and
competes with other weak claims by score as detections do. An own detection while the own weak claim of the word is open goes out
and decides as a detection: the probe may catch the model still rising (2026-12-12: 0.692, the detection 40 ms later at 0.963).
One offset per satellite cannot fit every pair: on 2026-12-13 the hallway's microphone heard the right of the living room 7-16 dB
louder than the room's own, the hallway itself 22-33 dB louder, while its offset had to stay for the pair with the bedroom.
`pair_offsets` {(a, b): dB} adds dB to a's score only when a competes with b; every satellite gets the same table, so both sides agree.
"""

import dataclasses

import json
import logging
import socket
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

_LOGGER = logging.getLogger(__name__)

_MAX_CLAIMS = 64  # claims kept from peers; only those of the last window matter


@dataclass(frozen=True)
class Claim:
    name: str
    word: str
    score: float
    t: float  # local monotonic time the claim was made or received
    id: str = ""  # the same for every copy of one claim
    weak: bool = False  # the model stayed under its threshold: the claim only answers a peer's detection


def parse_peers(text: str, default_port: int) -> List[Tuple[str, int]]:
    """"host[:port],host[:port]" into (address, port); a host is resolved once, at start."""
    peers = []
    for item in (p.strip() for p in text.split(",")):
        if not item:
            continue
        host, _, port = item.partition(":")
        peers.append((socket.gethostbyname(host), int(port) if port else default_port))
    return peers


def parse_pair_offsets(text: str) -> Dict[Tuple[str, str], float]:
    """"a/b=dB,c/d=dB" into {(a, b): dB}: a's score against b gets dB more."""
    pairs = {}
    for item in (p.strip() for p in text.split(",")):
        if not item:
            continue
        names, _, db = item.partition("=")
        a, _, b = names.partition("/")
        pairs[(a.strip(), b.strip())] = float(db)
    return pairs


def beats(a: Claim, b: Claim, weak_margin_db: float = 0.0) -> bool:
    """Whether claim `a` wins over `b`: the higher score; the same score goes to the name first in order, so every satellite agrees.
    A weak claim against a detection needs `weak_margin_db` more, and a detection keeps the word against a weak claim short of it."""
    if a.weak and not b.weak:
        return a.score >= b.score + weak_margin_db
    if b.weak and not a.weak:
        return b.score < a.score + weak_margin_db
    return (a.score, b.name) > (b.score, a.name)


class Arbiter:
    """Claims of one satellite and of its peers; `claim` calls `on_win` after the window unless a peer's claim beats it."""

    def __init__(
        self,
        name: str,
        peers: List[Tuple[str, int]],
        window_s: float,
        offset_db: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        send: Optional[Callable[[bytes, Tuple[str, int]], None]] = None,
        schedule: Optional[Callable[[float, Callable[[], None]], None]] = None,
        repeats: int = 1,
        repeat_interval_s: float = 0.0,
        weak_margin_db: float = 0.0,
        weak_latest_s: float = 0.0,
        pair_offsets: Optional[Dict[Tuple[str, str], float]] = None,
    ) -> None:
        self.name = name
        self.peers = peers
        self.window_s = window_s
        self.offset_db = offset_db
        self.repeats = max(1, repeats)
        self.repeat_interval_s = repeat_interval_s
        self.weak_margin_db = weak_margin_db
        self.weak_latest_s = weak_latest_s
        self.pair_offsets = pair_offsets or {}
        # set by the caller with a wake word model: peer's detection -> (score, on_win) when the own model peaked under its threshold
        self.weak_probe: Optional[Callable[[Claim], Optional[Tuple[float, Callable[[], None]]]]] = None
        self._clock = clock
        self._send = send
        self._schedule = schedule or _timer
        self._claims: Deque[Claim] = deque(maxlen=_MAX_CLAIMS)
        self._lock = threading.Lock()
        # Words whose window is still open -> the own claim and its on_win: further detections of the same utterance must not claim again
        # (v2 has no refractory by default), except a detection over an open weak claim, which replaces it
        self._open: Dict[str, Tuple[Claim, Callable[[], None]]] = {}
        self._own: Deque[Claim] = deque(maxlen=_MAX_CLAIMS)
        self._reported: Dict[str, float] = {}  # word -> time of the last peer claim passed to on_peer_only
        self.on_peer_only: Optional[Callable[[Claim], None]] = None  # set by the caller that logs near misses
        self._sock: Optional[socket.socket] = None

    def start(self, port: int) -> None:
        """Listen for the peers' claims on UDP `port` (a daemon thread) and send own claims from the same socket."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", port))
        self._sock = sock
        if self._send is None:
            self._send = lambda data, addr: sock.sendto(data, addr)
        threading.Thread(target=self._receive_loop, daemon=True, name="arbitration").start()
        _LOGGER.info("Arbitration listening on UDP %d, peers %s, window %.0f ms, offset %+.1f dB, %d copies every %.0f ms", port, self.peers,
                     self.window_s * 1000, self.offset_db, self.repeats, self.repeat_interval_s * 1000)

    def _receive_loop(self) -> None:
        assert self._sock is not None
        while True:
            try:
                data, addr = self._sock.recvfrom(1024)
            except OSError:
                return
            self.received(data, addr[0])

    def received(self, data: bytes, address: str) -> None:
        """A peer's claim; datagrams from other addresses or not in the claim's shape are dropped."""
        if address not in {a for a, _ in self.peers}:
            return
        try:
            msg = json.loads(data)
            claim = Claim(str(msg["name"]), str(msg["word"]), float(msg["score"]), self._clock(), str(msg.get("id", "")), bool(msg.get("weak", False)))
        except (ValueError, KeyError, TypeError):
            return
        with self._lock:
            if claim.id and any(c.id == claim.id and c.name == claim.name for c in self._claims):
                return  # a copy of a claim already received
            self._claims.append(claim)
        if not claim.weak and self.weak_probe is not None:
            self._probe(claim, 0.0)
        if self.on_peer_only is not None:
            self._schedule(self.window_s, lambda: self._check_answered(claim))

    def _check_answered(self, peer: Claim) -> None:
        """After the window of a peer's claim: tell `on_peer_only` when this satellite made no claim of the same word around it, once per
        word: the claims of the other peers within the window are the same utterance."""
        with self._lock:
            answered = any(c.word == peer.word and abs(c.t - peer.t) <= self.window_s for c in self._own)
            last = self._reported.get(peer.word)
            if answered or (last is not None and abs(peer.t - last) <= self.window_s):
                return
            self._reported[peer.word] = peer.t
        if self.on_peer_only is not None:
            self.on_peer_only(peer)

    def _probe(self, peer: Claim, elapsed: float) -> None:
        """Ask the own model about a word a peer detected; ask again every `repeat_interval_s` until `weak_latest_s` after the claim
        arrived (later, the weak claim could reach the peer after its window). A word with an own claim around the peer's is answered."""
        with self._lock:
            if peer.word in self._open or any(c.word == peer.word and abs(c.t - peer.t) <= self.window_s for c in self._own):
                return
        found = self.weak_probe(peer) if self.weak_probe is not None else None
        if found is not None:
            score, on_win = found
            self.claim(peer.word, score, on_win, weak=True)
            return
        step = self.repeat_interval_s
        if step > 0 and elapsed + step < self.weak_latest_s - 1e-9:
            self._schedule(step, lambda: self._probe(peer, elapsed + step))

    def peer_claimed(self, word: str, since: float, until: float) -> bool:
        """Whether a peer claimed `word` between the local monotonic times `since` and `until`."""
        with self._lock:
            return any(c.word == word and since <= c.t <= until for c in self._claims)

    def claim(self, word: str, score: Optional[float], on_win: Callable[[], None], weak: bool = False) -> None:
        """Tell the peers this satellite heard `word` with this score and decide after the window. No score (too little history) or no
        peers: `on_win` at once, as without arbitration. A weak claim (the model under its threshold) never starts at once."""
        if (score is None or not self.peers) and not weak:
            on_win()
            return
        if score is None:
            return
        with self._lock:
            open_claim = self._open.get(word)
            if open_claim is not None and (weak or not open_claim[0].weak):
                return
            own = Claim(self.name, word, score + self.offset_db, self._clock(), uuid.uuid4().hex[:12], weak)
            self._own.append(own)
            self._open[word] = (own, on_win)
        if open_claim is not None:
            _LOGGER.info("Arbitration: detection of %s score=%.1f replaces the weak claim score=%.1f", word, own.score, open_claim[0].score)
        message = {"name": own.name, "word": own.word, "score": own.score, "id": own.id}
        if weak:
            message["weak"] = True
        packet = json.dumps(message).encode()
        self._send_to_peers(packet)
        for n in range(1, self.repeats):
            self._schedule(n * self.repeat_interval_s, lambda: self._send_to_peers(packet))
        if open_claim is None:
            self._schedule(self.window_s, lambda: self._decide(word))

    def _send_to_peers(self, packet: bytes) -> None:
        for peer in self.peers:
            try:
                if self._send is not None:
                    self._send(packet, peer)
            except OSError as err:
                _LOGGER.debug("Arbitration: could not reach %s: %s", peer, err)

    def _decide(self, word: str) -> None:
        with self._lock:
            open_claim = self._open.pop(word, None)
            if open_claim is None:
                return
            own, on_win = open_claim
            rivals = [c for c in self._claims if c.word == own.word and abs(c.t - own.t) <= self.window_s]
        kind = " (weak)" if own.weak else ""
        if own.weak and not any(not c.weak for c in rivals):
            _LOGGER.info("Arbitration: weak claim of %s score=%.1f found no detection", own.word, own.score)
            return
        pairs = [(self._against(c, own), self._against(own, c)) for c in rivals]
        winner = next((c for c, me in sorted(pairs, key=lambda p: (-p[0].score, p[0].name)) if beats(c, me, self.weak_margin_db)), None)
        if winner is None:
            _LOGGER.info("Arbitration: won %s score=%.1f%s against %s", own.word, own.score, kind,
                         [(c.name, c.score) + (("weak",) if c.weak else ()) for c in rivals])
            on_win()
        else:
            _LOGGER.info("Arbitration: yielded %s score=%.1f%s to %s score=%.1f%s", own.word, own.score, kind, winner.name, winner.score,
                         " (weak)" if winner.weak else "")


    def _against(self, claim: Claim, rival: Claim) -> Claim:
        """`claim` with its score against `rival` (pair_offsets)."""
        db = self.pair_offsets.get((claim.name, rival.name), 0.0)
        return dataclasses.replace(claim, score=claim.score + db) if db else claim


def _timer(delay: float, fn: Callable[[], None]) -> None:
    t = threading.Timer(delay, fn)
    t.daemon = True
    t.start()
