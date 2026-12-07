"""Which satellite answers a wake word that several of them heard: the one that heard it best, not the first to report it.

Home Assistant keeps the first satellite to report a wake word and turns the others away (duplicate_wake_up_detected). In neighbouring
rooms that is close to random: on 2026-11-11 the hallway took 2 of 4 wake words said in the living room, reporting ~50 ms earlier.
Here each satellite that detects a wake word sends its score (wake_metrics.SCORES: the word's level or its SNR, plus its own offset) to its peers over UDP, waits
`window_s`, and starts the conversation only when no peer claimed the same word with a higher score within `window_s` before or after
its own claim. A satellite with no peers, or whose peers are down, starts after the window as before.
Only datagrams from the configured peers' addresses count. A claim goes out `repeats` times (one id, copies `repeat_interval_s` apart),
because over Wi-Fi a single lost datagram made both satellites start (2026-11-17); the copies count once.
A peer's claim this satellite did not answer with its own claim of the word within the window goes to `on_peer_only` after the window,
so the satellite can log how close its own model came (a nearer satellite that missed the word cannot win the arbitration).
"""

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


def parse_peers(text: str, default_port: int) -> List[Tuple[str, int]]:
    """"host[:port],host[:port]" into (address, port); a host is resolved once, at start."""
    peers = []
    for item in (p.strip() for p in text.split(",")):
        if not item:
            continue
        host, _, port = item.partition(":")
        peers.append((socket.gethostbyname(host), int(port) if port else default_port))
    return peers


def beats(a: Claim, b: Claim) -> bool:
    """Whether claim `a` wins over `b`: the higher score; the same score goes to the name first in order, so every satellite agrees."""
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
    ) -> None:
        self.name = name
        self.peers = peers
        self.window_s = window_s
        self.offset_db = offset_db
        self.repeats = max(1, repeats)
        self.repeat_interval_s = repeat_interval_s
        self._clock = clock
        self._send = send
        self._schedule = schedule or _timer
        self._claims: Deque[Claim] = deque(maxlen=_MAX_CLAIMS)
        self._lock = threading.Lock()
        # Words whose window is still open: further detections of the same utterance must not claim again (v2 has no refractory by default)
        self._open: set = set()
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
            claim = Claim(str(msg["name"]), str(msg["word"]), float(msg["score"]), self._clock(), str(msg.get("id", "")))
        except (ValueError, KeyError, TypeError):
            return
        with self._lock:
            if claim.id and any(c.id == claim.id and c.name == claim.name for c in self._claims):
                return  # a copy of a claim already received
            self._claims.append(claim)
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

    def peer_claimed(self, word: str, since: float, until: float) -> bool:
        """Whether a peer claimed `word` between the local monotonic times `since` and `until`."""
        with self._lock:
            return any(c.word == word and since <= c.t <= until for c in self._claims)

    def claim(self, word: str, score: Optional[float], on_win: Callable[[], None]) -> None:
        """Tell the peers this satellite heard `word` with this score and decide after the window. No score (too little history) or no
        peers: `on_win` at once, as without arbitration."""
        if score is None or not self.peers:
            on_win()
            return
        with self._lock:
            if word in self._open:
                return
            self._open.add(word)
        own = Claim(self.name, word, score + self.offset_db, self._clock(), uuid.uuid4().hex[:12])
        with self._lock:
            self._own.append(own)
        packet = json.dumps({"name": own.name, "word": own.word, "score": own.score, "id": own.id}).encode()
        self._send_to_peers(packet)
        for n in range(1, self.repeats):
            self._schedule(n * self.repeat_interval_s, lambda: self._send_to_peers(packet))
        self._schedule(self.window_s, lambda: self._decide(own, on_win))

    def _send_to_peers(self, packet: bytes) -> None:
        for peer in self.peers:
            try:
                if self._send is not None:
                    self._send(packet, peer)
            except OSError as err:
                _LOGGER.debug("Arbitration: could not reach %s: %s", peer, err)

    def _decide(self, own: Claim, on_win: Callable[[], None]) -> None:
        with self._lock:
            self._open.discard(own.word)
            rivals = [c for c in self._claims if c.word == own.word and abs(c.t - own.t) <= self.window_s]
        winner = next((c for c in sorted(rivals, key=lambda c: (-c.score, c.name)) if beats(c, own)), None)
        if winner is None:
            _LOGGER.info("Arbitration: won %s score=%.1f against %s", own.word, own.score, [(c.name, c.score) for c in rivals])
            on_win()
        else:
            _LOGGER.info("Arbitration: yielded %s score=%.1f to %s score=%.1f", own.word, own.score, winner.name, winner.score)


def _timer(delay: float, fn: Callable[[], None]) -> None:
    t = threading.Timer(delay, fn)
    t.daemon = True
    t.start()
