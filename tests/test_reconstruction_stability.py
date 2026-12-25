"""Conditional stability reports against the paper's real-arithmetic formulas."""

import math
from decimal import Decimal

import numpy as np
import pytest

from sofic import EpsilonMachine
from sofic.examples import alternating_biased_coins, even_process, golden_mean
from sofic.generators.word_bound import word_bound
from sofic.inference.reconstruction_stability import (
    RecoveryMargins,
    reconstruction_stability,
)


def renamed(machine):
    states = list(machine.states())
    labels = {s: ("renamed", i) for i, s in enumerate(reversed(states))}
    result = EpsilonMachine(observation_alphabet=machine.observation_alphabet)
    for state in reversed(states):
        result.graph.add_state(labels[state])
    for t in machine.transitions():
        result.add_transition(labels[t.source], labels[t.target], t.data["emission"], t.data["prob"])
    return result


def test_exact_pair_uses_shorter_horizon_after_graph_matching():
    p, q = golden_mean(0.5), golden_mean(0.500001)
    report = reconstruction_stability(p, q)
    assert not report.rigorous
    assert report.graph_recovered
    assert report.graph_horizon == 4
    assert report.edge_horizon == 2
    assert report.margins.target_radius == 1
    m = report.margins
    assert report.graph_threshold == pytest.approx(
        m.min_state_mass * m.min_emission**3 * m.min_separation / (1 + m.min_emission)
    )
    assert report.edge_lipschitz == pytest.approx(1 / (2 * m.min_state_mass * m.min_emission**2))
    assert report.edge_lipschitz is not None
    assert report.edge_block_tv is not None
    assert report.edge_error_bound is not None
    assert report.edge_error_bound == pytest.approx(report.edge_lipschitz * report.edge_block_tv)
    assert report.edge_error_bound < 1e-5
    assert len(report.assumptions) >= 3
    assert report.discrepancy_source == "enumeration"


def test_decimal_margins_are_normalized_to_floats():
    margins = RecoveryMargins(2, 1, Decimal("0.4"), Decimal("0.3"), Decimal("0"), 1)
    assert isinstance(margins.min_emission, float)
    report = reconstruction_stability(golden_mean(0.5), golden_mean(0.500001), mode="known_graph", margins=margins)
    assert report.graph_recovered
    assert isinstance(report.edge_error_bound, float)


def test_known_graph_checks_minimality_without_a_prescribed_margin():
    redundant = EpsilonMachine(observation_alphabet=frozenset({"0", "1"}))
    for source in ("A", "B"):
        redundant.add_transition(source, "A", "0", 0.5)
        redundant.add_transition(source, "B", "1", 0.5)
    assert redundant.target_synchronization_radius() == 1
    report = reconstruction_stability(redundant, redundant, mode="known_graph")
    assert not report.graph_recovered
    assert report.edge_error_bound is None
    assert "minimality is inconclusive" in report.reason


def test_known_graph_stops_when_one_step_distinctness_is_established():
    machine = EpsilonMachine(observation_alphabet=frozenset({"0", "1"}))
    for state in range(8):
        probability = (state + 1) / 10
        machine.add_transition(state, 0, "0", probability)
        machine.add_transition(state, (state + 1) % 8, "1", 1 - probability)
    report = reconstruction_stability(
        machine, machine, mode="known_graph", max_words=100, block_tv_upper_bound=lambda _: 0
    )
    assert report.graph_recovered
    assert report.edge_error_bound == 0


def test_underflowed_distinctness_is_inconclusive_not_proof_of_nonminimality():
    machine = EpsilonMachine(observation_alphabet=frozenset({"0", "1"}))
    # This ordering avoids cancellation in the stationary linear solve.
    for state in ("A", "C", "D", "B"):
        machine.graph.add_state(state)
    for source, zero_target, one_target, rare in (
        ("A", "C", "C", 1e-30),
        ("B", "C", "D", 1e-30),
        ("C", "B", "A", 1e-300),
        ("D", "B", "C", 2e-300),
    ):
        machine.add_transition(source, zero_target, "0", 1.0)
        machine.add_transition(source, one_target, "1", rare)
    assert math.isfinite(machine.target_synchronization_radius())
    # A and B differ on word '11' by a mass of order 1e-330, below float64.
    report = reconstruction_stability(machine, machine, mode="known_graph")
    assert not report.graph_recovered
    assert report.edge_error_bound is None
    assert "minimality is inconclusive" in report.reason
    assert "is nonminimal" not in report.reason


def test_target_radius_is_not_reset_threshold():
    m = even_process(0.5)
    assert m.reset_threshold() == 1
    report = reconstruction_stability(m, m)
    assert report.margins.target_radius == 2
    assert report.graph_horizon == 6
    assert report.edge_horizon == 3
    assert report.edge_error_bound == 0


def test_known_graph_isomorphism_ignores_names_and_needs_no_separation():
    p = alternating_biased_coins(0.5, 0.5)  # nonexact, so Theorem 17 is not available
    assert reconstruction_stability(p, p, mode="known_graph").edge_error_bound is None
    p = golden_mean(0.5)
    q = renamed(p)
    report = reconstruction_stability(p, q, mode="known_graph")
    assert report.graph_recovered
    assert report.graph_horizon is None
    assert report.graph_threshold is None
    assert report.margins.min_separation == 0
    assert report.edge_error_bound == pytest.approx(0, abs=1e-14)


def test_known_graph_rejects_structural_mismatch_as_inconclusive():
    report = reconstruction_stability(golden_mean(0.5), even_process(0.5), mode="known_graph")
    assert not report.graph_recovered
    assert report.edge_error_bound is None
    assert "not have isomorphic" in report.reason


def test_nonexact_models_require_asymptotic_mode():
    p = alternating_biased_coins(0.8, 0.2)
    report = reconstruction_stability(p, p)
    assert not report.graph_recovered
    assert report.margins.target_radius is None
    assert "asymptotic mode" in report.reason


def test_zero_margin_means_horizon_inconclusive_not_equivalence():
    p = alternating_biased_coins(0.5, 0.5)
    report = reconstruction_stability(p, p, mode="asymptotic", history_length=10)
    assert not report.graph_recovered
    assert "increase separation_horizon" in report.reason


def test_asymptotic_bound_mode_separates_graph_and_numerical_regimes():
    p = alternating_biased_coins(0.8, 0.2)
    short = reconstruction_stability(p, p, mode="asymptotic", history_length=1, block_tv_upper_bound=lambda _: 0)
    assert not short.graph_recovered
    graph_only = reconstruction_stability(p, p, mode="asymptotic", history_length=25, block_tv_upper_bound=lambda _: 0)
    assert graph_only.graph_recovered
    assert graph_only.numerical_threshold == 0
    assert graph_only.edge_error_bound is None
    long = reconstruction_stability(p, p, mode="asymptotic", history_length=128, block_tv_upper_bound=lambda _: 0)
    assert long.graph_recovered
    assert long.edge_error_bound == 0
    assert long.graph_horizon == 130
    assert long.edge_horizon == 129
    m = long.margins
    theta = min(
        m.min_separation * m.min_emission / (1 + m.min_emission), m.min_emission / (16 * (128 + 2 * m.max_states - 1))
    )
    assert long.uncertainty_bounds is not None
    assert long.numerical_threshold == pytest.approx((m.min_state_mass * theta - 2 * sum(long.uncertainty_bounds)) / 3)
    assert long.edge_lipschitz == pytest.approx(
        (1 + (m.max_states - 1) / (2 * m.min_emission)) * 8 / (3 * m.min_state_mass)
    )


def test_asymptotic_enumeration_and_supplied_word_bound():
    p = golden_mean(0.5)
    report = reconstruction_stability(p, p, mode="asymptotic", history_length=2, uncertainty_method="enumerate")
    assert report.uncertainty_bounds == (0, 0)
    assert report.edge_error_bound == 0
    # Explicit stationary starts: WordBound itself uses each model's initial law.
    p.initial_distribution = dict(zip(p.reindex().states, p.stationary_distribution(), strict=True))
    bound = word_bound(p, p, words=10, at=4)
    supplied = reconstruction_stability(p, p, block_tv_upper_bound=lambda n: bound(n) / 2)
    assert supplied.discrepancy_source == "supplied_upper_bound"
    assert supplied.graph_recovered
    assert not supplied.rigorous
    assert supplied.edge_error_bound is not None
    assert supplied.edge_error_bound < 1e-8
    assert "callable" in supplied.assumptions[-1]


def test_stationary_law_ignores_model_start_and_does_not_mutate():
    p, q = golden_mean(0.5), golden_mean(0.5)
    p.initial_distribution = {p.reindex().states[0]: 1.0}
    q.initial_distribution = {q.reindex().states[1]: 1.0}
    starts = (p.initial_distribution.copy(), q.initial_distribution.copy())
    assert reconstruction_stability(p, q).edge_error_bound == 0
    assert (p.initial_distribution, q.initial_distribution) == starts


def test_prescribed_class_margins_and_contradictions():
    p = golden_mean(0.5)
    valid = RecoveryMargins(3, 1, 0.4, 0.3, 0.4, 2)
    report = reconstruction_stability(p, p, margins=valid)
    assert report.margins is valid
    assert report.graph_horizon == 6
    assert report.graph_recovered
    for invalid in [
        RecoveryMargins(1, 1, 0.4, 0.3, 0.4, 2),
        RecoveryMargins(2, 1, 0.6, 0.3, 0.4, 2),
        RecoveryMargins(2, 1, 0.4, 0.4, 0.4, 2),
        RecoveryMargins(2, 1, 0.4, 0.3, 0.6, 2),
        RecoveryMargins(2, 1, 0.4, 0.3, 0.4, 0),
        RecoveryMargins(2, 1, 0.4, 0.3, 0.4),
    ]:
        with pytest.raises(ValueError):
            reconstruction_stability(p, p, margins=invalid)


def test_threshold_is_strict_and_failure_is_inconclusive():
    p = golden_mean(0.5)
    baseline = reconstruction_stability(p, p)
    equal = reconstruction_stability(p, p, block_tv_upper_bound=lambda _: baseline.graph_threshold)
    assert not equal.graph_recovered
    assert equal.edge_error_bound is None
    assert "does not imply different graphs" in equal.reason
    for upper in [1, 2, math.inf]:
        report = reconstruction_stability(p, p, block_tv_upper_bound=lambda _, value=upper: value)
        assert report.block_tv == 1
        assert not report.graph_recovered


def test_one_state_and_inconclusive_underflowing_threshold():
    p = EpsilonMachine(observation_alphabet=frozenset({"x"}))
    p.add_transition("s", "s", "x", 1)
    report = reconstruction_stability(p, p)
    assert report.margins.target_radius == 0
    assert report.graph_horizon == 2
    assert report.edge_error_bound == 0
    tiny = RecoveryMargins(2, 1, 1e-300, 1e-300, 0.1, 10)
    report = reconstruction_stability(
        golden_mean(0.5), golden_mean(0.5), margins=tiny, block_tv_upper_bound=lambda _: 0
    )
    assert report.graph_threshold == 0
    assert not report.graph_recovered
    assert report.edge_error_bound is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "unknown"},
        {"mode": "asymptotic"},
        {"history_length": 1},
        {"history_length": True},
        {"separation_horizon": False},
        {"max_words": 0},
        {"max_subsets": 0},
        {"uncertainty_method": "monte_carlo"},
    ],
)
def test_invalid_options(kwargs):
    p = golden_mean(0.5)
    with pytest.raises(ValueError):
        reconstruction_stability(p, p, **kwargs)


@pytest.mark.parametrize("bad", [np.nan, -1, True, "0.1"])
def test_invalid_supplied_discrepancies(bad):
    p = golden_mean(0.5)
    with pytest.raises(ValueError):
        reconstruction_stability(p, p, block_tv_upper_bound=lambda _: bad)


def test_invalid_types_and_enumeration_budget():
    p = golden_mean(0.5)
    with pytest.raises(TypeError):
        reconstruction_stability(p, p, margins={})
    with pytest.raises(TypeError):
        reconstruction_stability(p, p, block_tv_upper_bound=0)
    with pytest.raises(ValueError, match="budget|max_words"):
        reconstruction_stability(p, p, max_words=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_states": True},
        {"separation_horizon": 0},
        {"min_emission": 0},
        {"min_state_mass": np.nan},
        {"min_separation": -1},
        {"target_radius": 1.5},
        {"min_emission": "0.2"},
    ],
)
def test_invalid_margin_records(kwargs):
    fields = {
        "max_states": 2,
        "separation_horizon": 1,
        "min_emission": 0.1,
        "min_state_mass": 0.1,
        "min_separation": 0.1,
    }
    fields.update(kwargs)
    with pytest.raises(ValueError):
        RecoveryMargins(**fields)
