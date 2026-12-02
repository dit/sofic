"""Tests for bidirectional preflight and retry-ladder builds."""

from __future__ import annotations

import numpy as np
import pytest

from sofic.examples.epsilon_machines import from_symbol_matrices, golden_mean_bidirectional
from sofic.generators.bidirectional_build import preflight_bidir, try_build_bidirectional
from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
from sofic.generators.epsilon_machine import EpsilonMachine


def _rll_forward() -> EpsilonMachine:
    return from_symbol_matrices(
        ("A", "B", "C"),
        (0, 1),
        {0: np.array([[0.5, 0, 0], [0, 0, 1.0], [1.0, 0, 0]]), 1: np.array([[0, 0.5, 0], [0, 0, 0], [0, 0, 0]])},
    )


def test_preflight_golden_mean_is_finite() -> None:
    forward = golden_mean_bidirectional(0.5).forward_machine
    pre = preflight_bidir(forward)
    assert pre.bidir_class == "finite"
    assert pre.reverse_recurrence_finite is True


def test_try_build_matches_from_forward_on_rll() -> None:
    forward = _rll_forward()
    built = try_build_bidirectional(forward)
    assert built.bidir is not None
    assert built.preflight.bidir_class == "finite"
    direct = BidirectionalEpsilonMachine.from_forward(forward)
    j1 = dict(built.bidir.joint_distribution())
    j2 = dict(direct.joint_distribution())
    assert set(j1) == set(j2)
    for k in j1:
        assert j1[k] == pytest.approx(float(j2[k]), rel=1e-9, abs=1e-9)


def test_survey_explosion_code_may_build_with_ladder() -> None:
    """Topology [[0, 1], [0, 2], [1, 0]] often hits MSP explosion at 10k."""
    code = ((0, 1), (0, 2), (1, 0))
    n = 3
    rng = np.random.default_rng(73)
    mats = {x: np.zeros((n, n)) for x in (0, 1)}
    for s, row in enumerate(code):
        live = [x for x in (0, 1) if row[x] is not None]
        probs = [1.0] if len(live) == 1 else list(rng.dirichlet([1, 1]))
        for x, p in zip(live, probs, strict=True):
            mats[x][s, row[x]] += p
    forward = from_symbol_matrices(tuple(range(n)), (0, 1), mats)
    pre_default = preflight_bidir(forward, reverse_max_states=10_000)
    if pre_default.bidir_class == "explosion":
        built = try_build_bidirectional(forward, use_ladder=True, caps=(10_000, 50_000))
        assert built.bidir is not None or built.preflight.bidir_class == "explosion"
    else:
        built = try_build_bidirectional(forward)
        assert built.bidir is not None


def test_ladder_budget_skips_caps_forecast_to_overrun(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cap whose forecast (previous time x cap ratio squared) overruns the budget is not attempted."""
    import sofic.generators.bidirectional_build as bb

    clock = {"now": 0.0}
    attempted: list[int] = []

    def fake_preflight(forward, reverse_max_states, deadline=None):
        attempted.append(reverse_max_states)
        clock["now"] += 10.0 * (reverse_max_states / 10_000) ** 2
        return bb.BidirPreflightResult("explosion", reverse_max_states=reverse_max_states), None

    monkeypatch.setattr(bb, "_preflight", fake_preflight)
    monkeypatch.setattr(bb.time, "monotonic", lambda: clock["now"])
    built = bb.build_bidirectional_with_ladder(None, caps=(10_000, 20_000, 40_000), time_budget=100.0)
    assert attempted == [10_000, 20_000]
    assert built.bidir is None
    assert built.budget_exhausted
    assert built.preflight.reverse_max_states == 20_000

    attempted.clear()
    clock["now"] = 0.0
    built = bb.build_bidirectional_with_ladder(None, caps=(10_000, 20_000, 40_000))
    assert attempted == [10_000, 20_000, 40_000]
    assert not built.budget_exhausted


def test_ladder_treats_an_oversized_reverse_machine_as_an_explosion(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import sofic.generators.bidirectional_build as bb

    huge = SimpleNamespace(reverse_machine=SimpleNamespace(states=lambda: range(5000)))

    def fake_preflight(forward, reverse_max_states, deadline=None):
        return bb.BidirPreflightResult("truncated", reverse_max_states=reverse_max_states), huge

    monkeypatch.setattr(bb, "_preflight", fake_preflight)
    built = bb.build_bidirectional_with_ladder(None, caps=(50_000,), max_reverse_states=1000)
    assert built.bidir is None
    assert built.preflight.bidir_class == "explosion"
    assert "5000 states" in (built.preflight.error or "")


def test_the_ladder_does_not_repeat_an_exploded_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the first build exploded at 10,000 states, the ladder used to build at 10,000 again."""
    import sofic.generators.bidirectional_build as bb

    attempted: list[int] = []

    def fake_preflight(forward, reverse_max_states, deadline=None):
        attempted.append(reverse_max_states)
        return bb.BidirPreflightResult("explosion", reverse_max_states=reverse_max_states), None

    monkeypatch.setattr(bb, "_preflight", fake_preflight)
    built = bb.try_build_bidirectional(None, use_ladder=True, caps=(10_000, 50_000))
    assert attempted == [10_000, 50_000]
    assert built.preflight.reverse_max_states == 50_000


def test_the_first_build_stops_at_half_the_budget_and_gets_no_ladder(monkeypatch: pytest.MonkeyPatch) -> None:
    import sofic.generators.bidirectional_build as bb

    clock = {"now": 100.0}
    calls: list[tuple[int, float | None]] = []

    def fake_preflight(forward, reverse_max_states, deadline=None):
        calls.append((reverse_max_states, deadline))
        clock["now"] = deadline
        return bb.BidirPreflightResult("explosion", reverse_max_states=reverse_max_states, deadline_reached=True), None

    monkeypatch.setattr(bb, "_preflight", fake_preflight)
    monkeypatch.setattr(bb.time, "monotonic", lambda: clock["now"])
    built = bb.try_build_bidirectional(None, use_ladder=True, time_budget=300.0)
    assert calls == [(10_000, 250.0)]
    assert built.bidir is None and built.budget_exhausted
    assert built.preflight.deadline_reached


def test_the_ladder_forecasts_from_the_build_that_exploded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A first build that exploded in 40 s forecasts 1,000 s at 50,000 states, past the 60 s left."""
    import sofic.generators.bidirectional_build as bb

    clock = {"now": 0.0}
    attempted: list[int] = []

    def fake_preflight(forward, reverse_max_states, deadline=None):
        attempted.append(reverse_max_states)
        clock["now"] += 40.0
        return bb.BidirPreflightResult("explosion", reverse_max_states=reverse_max_states), None

    monkeypatch.setattr(bb, "_preflight", fake_preflight)
    monkeypatch.setattr(bb.time, "monotonic", lambda: clock["now"])
    built = bb.try_build_bidirectional(None, use_ladder=True, caps=(10_000, 50_000), time_budget=100.0)
    assert attempted == [10_000]
    assert built.budget_exhausted
    assert built.preflight.reverse_max_states == 10_000


def test_a_build_stopped_at_its_deadline_is_an_explosion() -> None:
    import time

    built = try_build_bidirectional(_exploding_forward(), time_budget=1e-9)
    assert built.bidir is None and built.budget_exhausted
    assert built.preflight.bidir_class == "explosion" and built.preflight.deadline_reached
    start = time.monotonic()
    assert try_build_bidirectional(_exploding_forward(), use_ladder=True, time_budget=1e-9).budget_exhausted
    assert time.monotonic() - start < 5.0


def _exploding_forward() -> EpsilonMachine:
    """n3-t059-d3 of the binary 3-state dataset; its reverse mixed-state presentation passes 1,000 states."""
    mats = {
        0: np.array([[0.6326610218842386, 0.0, 0.0], [0.6594864914964855, 0.0, 0.0], [0.0, 0.04355642859348044, 0.0]]),
        1: np.array([[0.0, 0.3673389781157614, 0.0], [0.0, 0.0, 0.34051350850351453], [0.0, 0.0, 0.9564435714065196]]),
    }
    return from_symbol_matrices((0, 1, 2), (0, 1), mats)


def test_truncated_reverse_machine_prunes_to_complete_rows() -> None:
    """Regression: dropping sub-tolerance joint states left (2, 'CE') with 86% of its outgoing mass."""
    mats = {x: np.zeros((4, 4)) for x in (0, 1)}
    for x, i, j, p in (
        (0, 1, 2, 0.8848986395305858),
        (0, 2, 3, 0.42866489513010786),
        (0, 3, 1, 0.3568362368298324),
        (1, 0, 1, 1.0),
        (1, 1, 0, 0.11510136046941416),
        (1, 2, 1, 0.571335104869892),
        (1, 3, 2, 0.6431637631701677),
    ):
        mats[x][i, j] = p
    forward = from_symbol_matrices(tuple(range(4)), (0, 1), mats)
    built = try_build_bidirectional(forward)
    assert built.preflight.bidir_class == "truncated"
    assert built.bidir is not None
    bidir_pi = built.bidir.forward_machine.stationary_distribution()
    marginal = np.zeros(4)
    for (alpha, _gamma), mass in built.bidir._joint_pi.items():
        marginal[alpha] += float(mass)
    assert np.allclose(marginal, bidir_pi, atol=1e-8)
