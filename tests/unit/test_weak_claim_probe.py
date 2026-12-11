"""Tests for the probe that turns a peak under the threshold into a weak arbitration claim (__main__._weak_probe)."""

import logging
import time
from types import SimpleNamespace

import numpy as np

from linux_voice_assistant.__main__ import _weak_probe
from linux_voice_assistant.arbitration import Claim
from linux_voice_assistant.models import DetectionResult
from linux_voice_assistant.wake_word.detection import ActiveWakeWord
from linux_voice_assistant.wake_metrics import LevelHistory, WakePeaks

from .conftest import make_state


class _Pipeline:
    def __init__(self):
        self.woken = []

    def wakeup(self, wake_word, detection):
        self.woken.append((wake_word, detection))


def _rig(prob, threshold=0.85, floor=0.6, muted=False, with_source=True):
    pipeline = _Pipeline()
    state = make_state(wake_metrics_frame_ms=20, wake_metrics_seconds=3.0, arbitration_weak_floor=floor, arbitration_score="level")
    state.satellite = SimpleNamespace(pipeline=pipeline)
    state.muted = muted
    levels = LevelHistory(20, 3.0)
    levels.add(np.full(16000 * 2, 10 ** (-50 / 20), dtype=np.float32))
    levels.add(np.full(320 * 10, 10 ** (-33 / 20), dtype=np.float32))  # the word: -33 dBFS
    peaks = WakePeaks(3.0)
    model = SimpleNamespace(wake_word="Alexa")
    now = time.monotonic()
    peaks.add("Alexa", now - 0.1, prob, threshold, ActiveWakeWord("alexa", 1, model) if with_source else None)
    peer = Claim("mirror", "Alexa", -40.0, now)
    return state, levels, peaks, peer, pipeline, model


def test_a_peak_between_the_floor_and_the_threshold_claims_with_the_word_level_and_wakes_the_model(caplog):
    # 2026-12-11 07:57:54 living room: 0.823 under 0.85, the word at -33 dBFS
    state, levels, peaks, peer, pipeline, model = _rig(0.823)
    with caplog.at_level(logging.INFO):
        found = _weak_probe(state, levels, peaks, peer)
    assert found is not None and found[0] == -33.0
    found[1]()
    assert pipeline.woken == [(model, DetectionResult("alexa", 1, 0.823, 0.85))]
    assert any(r.getMessage().startswith("Wake metrics: word=Alexa prob=0.823") for r in caplog.records)  # tools/wake-metrics.py reads it


def test_no_weak_claim_under_the_floor_over_the_threshold_muted_or_without_the_model():
    assert _weak_probe(*_rig(0.55)[:4]) is None
    assert _weak_probe(*_rig(0.9)[:4]) is None         # a detection claims by itself
    assert _weak_probe(*_rig(0.823, muted=True)[:4]) is None
    assert _weak_probe(*_rig(0.823, with_source=False)[:4]) is None


def test_peaks_remember_which_model_scored_a_word():
    peaks = WakePeaks(3.0)
    word = ActiveWakeWord("alexa", 1, SimpleNamespace(wake_word="Alexa"))
    peaks.add("Alexa", 1.0, 0.5, 0.85, word)
    assert peaks.source("Alexa") is word and peaks.source("Okay Nabu") is None
