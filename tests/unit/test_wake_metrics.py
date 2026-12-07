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


def _solo(floor=0.5):
    from linux_voice_assistant.wake_metrics import SoloMisses

    misses = []
    return SoloMisses(floor, lambda word, prob, threshold, t: misses.append((word, prob, threshold, t))), misses


def test_solo_miss_reports_a_peak_above_the_floor_that_stayed_under_the_threshold():
    # 2026-12-07 15:59: "Alexa" twice in the living room, no satellite detected it, nothing in any journal showed how close the model came
    s, misses = _solo()
    s.add("Alexa", 10.00, 0.10, 0.92)
    s.add("Alexa", 10.10, 0.60, 0.92)
    s.add("Alexa", 10.20, 0.87, 0.92)
    s.add("Alexa", 10.30, 0.20, 0.92)
    assert misses == []                                 # the word may still peak: wait the gap out
    s.add("Alexa", 11.00, 0.05, 0.92)
    assert misses == [("Alexa", 0.87, 0.92, 10.20)]
    s.add("Alexa", 12.00, 0.05, 0.92)
    assert len(misses) == 1                             # once per word


def test_solo_miss_is_silent_for_a_detection_and_for_peaks_under_the_floor():
    s, misses = _solo()
    s.add("Alexa", 10.0, 0.60, 0.92)
    s.add("Alexa", 10.1, 0.95, 0.92)                    # detected
    s.add("Alexa", 11.0, 0.05, 0.92)
    s.add("Alexa", 12.0, 0.45, 0.92)                    # under the floor: speech, not the word
    s.add("Alexa", 13.0, 0.05, 0.92)
    assert misses == []


def test_solo_miss_keeps_words_apart_and_closes_after_a_pause_in_scoring():
    s, misses = _solo()
    s.add("Alexa", 10.0, 0.70, 0.92)
    s.add("Okay Nabu", 10.0, 0.90, 0.95)
    s.add("Okay Nabu", 10.1, 0.99, 0.95)                # detected, a pipeline runs and the models are not fed
    s.add("Alexa", 20.0, 0.80, 0.92)                    # a new utterance after the pause: the old one closes first
    assert misses == [("Alexa", 0.70, 0.92, 10.0)]
    s.add("Okay Nabu", 20.0, 0.01, 0.95)
    assert len(misses) == 1


def test_solo_miss_off_with_floor_zero():
    s, misses = _solo(floor=0.0)
    s.add("Alexa", 10.0, 0.80, 0.92)
    s.add("Alexa", 11.0, 0.05, 0.92)
    assert misses == []


def test_wake_peaks_feed_the_solo_misses():
    from linux_voice_assistant.wake_metrics import WakePeaks

    s, misses = _solo()
    p = WakePeaks(seconds=3.0, solo=s)
    p.add("Alexa", 10.0, 0.80, 0.92)
    p.add("Alexa", 11.0, 0.05, 0.92)
    assert misses == [("Alexa", 0.80, 0.92, 10.0)]
    assert p.peak("Alexa", 9.0, 12.0) == (0.80, 0.92)


def test_near_miss_line_without_a_peer():
    from linux_voice_assistant.wake_metrics import format_near_miss

    line = format_near_miss("Alexa", 0.873, 0.92, None, None, 20, [-50, -33])
    assert line == "Wake near miss: word=Alexa prob=0.873 threshold=0.920 peer=- peer_score=- frame_ms=20 levels=-50,-33"
