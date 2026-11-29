"""InternetMonitor: whether the satellite can reach the internet, from TCP connects to fixed hosts."""

import pytest

from linux_voice_assistant.internet import InternetMonitor, parse_targets


def monitor(results, targets=(("1.1.1.1", 443), ("8.8.8.8", 53)), failures=2):
    """A monitor whose connect() answers from `results`: a list of per-check dicts {target: bool}, or one bool for all."""
    calls = iter(results)
    current = {}

    def connect(target, timeout):
        return current["r"] if isinstance(current["r"], bool) else current["r"][target]

    m = InternetMonitor(list(targets), interval_s=30, failures_offline=failures, timeout_s=1, connect=connect)

    def step():
        current["r"] = next(calls)
        m.check_once()

    return m, step


class TestInternetMonitor:
    def test_up_before_the_first_check(self):
        m, _ = monitor([])
        assert m.is_up()

    def test_offline_only_after_consecutive_failures(self):
        m, step = monitor([False, False])
        step()
        assert m.is_up()  # one lost check is not an outage
        step()
        assert not m.is_up()

    def test_one_success_is_online(self):
        m, step = monitor([False, False, True])
        step(); step(); step()
        assert m.is_up()

    def test_failure_streak_resets_on_success(self):
        m, step = monitor([False, True, False])
        step(); step(); step()
        assert m.is_up()

    def test_any_target_reachable_is_online(self):
        m, step = monitor([{("1.1.1.1", 443): False, ("8.8.8.8", 53): True}] * 3)
        step(); step(); step()
        assert m.is_up()

    def test_no_targets_is_always_up(self):
        m, step = monitor([False, False, False], targets=())
        step(); step(); step()
        assert m.is_up()


class TestParseTargets:
    def test_hosts_with_ports(self):
        assert parse_targets("1.1.1.1:443, 8.8.8.8:53") == [("1.1.1.1", 443), ("8.8.8.8", 53)]

    def test_empty_is_off(self):
        assert parse_targets("") == []

    def test_missing_port_is_an_error(self):
        with pytest.raises(ValueError):
            parse_targets("1.1.1.1")
