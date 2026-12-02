"""Unit tests for the stop-word gating in stop_word.py."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from linux_voice_assistant.stop_word import process_stop_word
from tests.unit.conftest import make_state


def make_inputs(count: int = 2):
    return [np.zeros((4, 1), dtype=np.float32) for _ in range(count)]


def activate(state):
    state.active_wake_words = {state.stop_word.id}


def deactivate(state):
    state.active_wake_words = set()


class TestStopWordLifecycle:
    """The inference/reset lifecycle, not only the final cancellation gate."""

    def test_inactive_does_not_infer(self, tmp_path):
        state = make_state(tmp_path)
        state.stop_word.process_streaming_prob.return_value = 0.99
        deactivate(state)

        stopped, running = process_stop_word(state, make_inputs(), running=False)

        assert stopped is False
        assert running is False
        state.stop_word.process_streaming_prob.assert_not_called()
        state.stop_word.reset.assert_not_called()

    def test_activation_resets_once_and_infers(self, tmp_path):
        state = make_state(tmp_path)
        deactivate(state)
        state.stop_word.process_streaming_prob.return_value = 0.0

        activate(state)
        stopped, running = process_stop_word(state, make_inputs(3), running=False)

        assert stopped is False
        assert running is True
        state.stop_word.reset.assert_called_once()
        assert state.stop_word.process_streaming_prob.call_count == 3

    def test_continued_inference_does_not_reset_again(self, tmp_path):
        state = make_state(tmp_path)
        state.stop_word.process_streaming_prob.return_value = 0.0
        activate(state)

        _, running = process_stop_word(state, make_inputs(), running=False)
        _, running = process_stop_word(state, make_inputs(), running=running)
        _, running = process_stop_word(state, make_inputs(), running=running)

        assert running is True
        state.stop_word.reset.assert_called_once()
        assert state.stop_word.process_streaming_prob.call_count == 6

    def test_detection_reports_stopped(self, tmp_path):
        state = make_state(tmp_path)
        state.stop_word.process_streaming_prob.side_effect = [0.0, 0.99]
        activate(state)

        stopped, running = process_stop_word(state, make_inputs(2), running=True)

        assert stopped is True
        assert running is True

    def test_deactivation_stops_inference(self, tmp_path):
        state = make_state(tmp_path)
        state.stop_word.process_streaming_prob.return_value = 0.99
        activate(state)
        _, running = process_stop_word(state, make_inputs(), running=False)
        calls_while_active = state.stop_word.process_streaming_prob.call_count

        deactivate(state)
        stopped, running = process_stop_word(state, make_inputs(), running=running)

        assert stopped is False
        assert running is False
        assert state.stop_word.process_streaming_prob.call_count == calls_while_active

    def test_reactivation_resets_again(self, tmp_path):
        state = make_state(tmp_path)
        state.stop_word.process_streaming_prob.return_value = 0.0
        activate(state)
        _, running = process_stop_word(state, make_inputs(), running=False)

        deactivate(state)
        _, running = process_stop_word(state, make_inputs(), running=running)

        activate(state)
        _, running = process_stop_word(state, make_inputs(), running=running)

        assert running is True
        assert state.stop_word.reset.call_count == 2

    def test_configured_threshold_is_applied(self, tmp_path):
        state = make_state(tmp_path)
        state.stop_word.process_streaming_prob.return_value = 0.0
        state.stop_word_threshold = 0.7
        activate(state)

        process_stop_word(state, make_inputs(), running=False)

        assert state.stop_word.probability_cutoff == pytest.approx(0.7)

    def test_threshold_untouched_when_inactive(self, tmp_path):
        state = make_state(tmp_path)
        state.stop_word.probability_cutoff = 0.5
        state.stop_word_threshold = 0.7
        deactivate(state)

        process_stop_word(state, make_inputs(), running=False)

        assert state.stop_word.probability_cutoff == pytest.approx(0.5)


class TestStopWordSequence:
    def test_full_cycle(self, tmp_path):
        """inactive → active → active → inactive → active, as one sequence."""
        state = make_state(tmp_path)
        state.stop_word.process_streaming_prob.return_value = 0.0
        state.stop_word.reset = MagicMock(wraps=state.stop_word.reset)
        running = False

        # inactive: nothing runs
        _, running = process_stop_word(state, make_inputs(), running=running)
        assert state.stop_word.reset.call_count == 0
        assert state.stop_word.process_streaming_prob.call_count == 0

        # active: one reset, inference starts
        activate(state)
        _, running = process_stop_word(state, make_inputs(), running=running)
        assert state.stop_word.reset.call_count == 1
        assert state.stop_word.process_streaming_prob.call_count == 2

        # still active: inference continues, no second reset
        _, running = process_stop_word(state, make_inputs(), running=running)
        assert state.stop_word.reset.call_count == 1
        assert state.stop_word.process_streaming_prob.call_count == 4

        # inactive again: nothing runs
        deactivate(state)
        _, running = process_stop_word(state, make_inputs(), running=running)
        assert running is False
        assert state.stop_word.process_streaming_prob.call_count == 4

        # active again: one more reset, inference resumes
        activate(state)
        _, running = process_stop_word(state, make_inputs(), running=running)
        assert running is True
        assert state.stop_word.reset.call_count == 2
        assert state.stop_word.process_streaming_prob.call_count == 6


class TestStopWordPeakLog:
    """2026-12-02 20:06: "stop" shouted during a ringing timer did nothing and the log had no trace of how close the model came."""

    def test_peak_below_the_threshold_is_logged_when_the_stop_word_ends(self, tmp_path, caplog):
        state = make_state(tmp_path)
        state.stop_word_threshold = 0.85
        activate(state)
        state.stop_word.process_streaming_prob.side_effect = [0.1, 0.62, 0.3, 0.2]
        _, running = process_stop_word(state, make_inputs(2), running=False)
        _, running = process_stop_word(state, make_inputs(2), running=running)
        deactivate(state)
        with caplog.at_level("INFO", logger="linux_voice_assistant.stop_word"):
            process_stop_word(state, make_inputs(), running=running)
        assert "Stop word not detected, peak probability 0.620 (threshold 0.850)" in caplog.text

    def test_detection_logs_its_probability(self, tmp_path, caplog):
        state = make_state(tmp_path)
        state.stop_word_threshold = 0.85
        activate(state)
        state.stop_word.process_streaming_prob.side_effect = [0.5, 0.91]
        with caplog.at_level("INFO", logger="linux_voice_assistant.stop_word"):
            stopped, _ = process_stop_word(state, make_inputs(2), running=False)
        assert stopped
        assert "Stop word detected, probability 0.910 (threshold 0.850)" in caplog.text

    def test_next_activation_starts_a_new_peak(self, tmp_path, caplog):
        state = make_state(tmp_path)
        state.stop_word_threshold = 0.85
        activate(state)
        state.stop_word.process_streaming_prob.side_effect = [0.7, 0.1]
        _, running = process_stop_word(state, make_inputs(1), running=False)
        deactivate(state)
        _, running = process_stop_word(state, make_inputs(), running=running)
        activate(state)
        _, running = process_stop_word(state, make_inputs(1), running=running)
        deactivate(state)
        with caplog.at_level("INFO", logger="linux_voice_assistant.stop_word"):
            process_stop_word(state, make_inputs(), running=running)
        assert "peak probability 0.100" in caplog.text


class TestStopWordWhileRinging:
    """2026-12-02 20:14: "stop" over the quieter ring peaked at 0.812 against the reply threshold 0.850 (raised against false stops in
    the satellite's own replies); the ring alone stays near 0.02, so a ringing timer gets its own threshold."""

    def _state(self, tmp_path, ringing, ring_threshold=0.6):
        state = make_state(tmp_path)
        state.stop_word_threshold = 0.85
        state.timer_stop_word_threshold = ring_threshold
        state.timer_alarm = MagicMock(ringing=ringing)
        activate(state)
        state.stop_word.process_streaming_prob.return_value = 0.812
        return state

    def test_ringing_uses_the_timer_threshold(self, tmp_path):
        stopped, _ = process_stop_word(self._state(tmp_path, ringing=True), make_inputs(1), running=False)
        assert stopped

    def test_a_reply_keeps_the_stop_word_threshold(self, tmp_path):
        stopped, _ = process_stop_word(self._state(tmp_path, ringing=False), make_inputs(1), running=False)
        assert not stopped

    def test_without_a_timer_threshold_the_stop_word_threshold_counts(self, tmp_path):
        stopped, _ = process_stop_word(self._state(tmp_path, ringing=True, ring_threshold=None), make_inputs(1), running=False)
        assert not stopped
