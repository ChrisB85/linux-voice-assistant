"""Tests for the wake word loudness log (wake_metrics.LevelHistory, wake_metrics.format_metrics)."""

import numpy as np

from linux_voice_assistant.wake_metrics import LevelHistory, format_metrics


def _tone(seconds: float, amplitude: float) -> np.ndarray:
    t = np.arange(int(16000 * seconds)) / 16000
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_levels_follow_loudness_oldest_first():
    h = LevelHistory(frame_ms=20, seconds=1.0)
    h.add(_tone(0.5, 0.01))
    h.add(_tone(0.5, 0.5))
    levels = h.levels()
    assert len(levels) == 50
    assert levels[0] < -40 and levels[-1] > -10          # quiet room first, the loud word last


def test_history_keeps_only_the_last_seconds():
    h = LevelHistory(frame_ms=20, seconds=0.2)
    h.add(_tone(1.0, 0.5))
    h.add(_tone(0.2, 0.01))
    assert len(h.levels()) == 10 and max(h.levels()) < -40


def test_blocks_not_aligned_to_frames_are_carried_over():
    h = LevelHistory(frame_ms=20, seconds=1.0)
    for _ in range(10):
        h.add(_tone(0.03, 0.1))                            # 480 samples, frames are 320
    assert len(h.levels()) == 15


def test_silence_has_a_floor_not_minus_infinity():
    h = LevelHistory(frame_ms=20, seconds=0.1)
    h.add(np.zeros(1600, dtype=np.float32))
    assert h.levels() == [-120] * 5


def test_log_line_carries_word_probability_and_levels():
    line = format_metrics("Alexa", 0.91234, 20, [-60, -12])
    assert line == "Wake metrics: word=Alexa prob=0.912 frame_ms=20 levels=-60,-12"
    assert "prob=-" in format_metrics("Alexa", None, 20, [])


def test_snr_is_the_word_peak_over_the_median_right_before_it():
    from linux_voice_assistant.wake_metrics import wake_snr

    levels = [-94] * 50 + [-64] * 50 + [-30] + [-60] * 49          # silence of the own speaker, the room, then the word
    assert wake_snr(levels, 20) == 34.0                             # the silence 2 s back does not count as the room


def test_snr_needs_history_for_both_windows():
    from linux_voice_assistant.wake_metrics import wake_snr

    assert wake_snr([-30] * 60, 20) is None


def test_level_is_the_word_peak_whatever_the_room():
    # 2026-11-11 bedroom with music: its noise rose 8 dB, the SNR fell, the word's level did not
    from linux_voice_assistant.wake_metrics import SCORES

    quiet = [-64] * 50 + [-32] + [-60] * 49
    loud = [-56] * 50 + [-32] + [-56] * 49
    assert SCORES["level"](quiet, 20) == SCORES["level"](loud, 20) == -32.0
    assert SCORES["snr"](loud, 20) < SCORES["snr"](quiet, 20)
    assert SCORES["level"]([-30] * 10, 20) is None


def test_wake_peaks_give_the_highest_probability_of_a_word_in_a_time_range():
    from linux_voice_assistant.wake_metrics import WakePeaks

    p = WakePeaks(seconds=3.0)
    p.add("Alexa", 10.0, 0.40, 0.92)
    p.add("Alexa", 10.5, 0.88, 0.92)
    p.add("Okay Nabu", 10.5, 0.99, 0.95)
    p.add("Alexa", 11.0, 0.10, 0.92)
    assert p.peak("Alexa", 10.2, 11.0) == (0.88, 0.92)
    assert p.peak("Alexa", 10.6, 11.0) == (0.10, 0.92)
    assert p.peak("Alexa", 12.0, 13.0) is None          # the models were not fed (a pipeline ran)
    assert p.peak("Hey Jarvis", 0.0, 20.0) is None


def test_wake_peaks_keep_only_the_last_seconds():
    from linux_voice_assistant.wake_metrics import WakePeaks

    p = WakePeaks(seconds=1.0)
    p.add("Alexa", 10.0, 0.9, 0.92)
    p.add("Alexa", 11.5, 0.2, 0.92)
    assert p.peak("Alexa", 0.0, 20.0) == (0.2, 0.92)


def test_near_miss_line_has_the_metrics_shape_plus_the_peer():
    from linux_voice_assistant.wake_metrics import format_near_miss

    line = format_near_miss("Alexa", 0.873, 0.92, "mirror", -44.0, 20, [-50, -33])
    assert line == "Wake near miss: word=Alexa prob=0.873 threshold=0.920 peer=mirror peer_score=-44.0 frame_ms=20 levels=-50,-33"
    assert format_near_miss("Alexa", None, None, "mirror", -44.0, 20, []).startswith("Wake near miss: word=Alexa prob=- threshold=- ")
