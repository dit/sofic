"""Tests for quantitative synchronization diagnostics."""

import itertools
import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import sofic
import sofic.generators as generators
import sofic.generators.synchronization_diagnostics as diagnostics
from sofic.examples.epsilon_machines import alternating_biased_coins, bernoulli, even_process, golden_mean
from sofic.generators.mealy import MealyHMM
from sofic.generators.synchronization_diagnostics import (
    _model,
    predictive_separation,
    predictive_separation_profile,
    synchronization_error,
    synchronization_error_bound,
    synchronizing_words,
    target_synchronization_radius,
)
from sofic.graph import ATTR_EMISSION, ATTR_PROB


def machine(edges, states=()):
    m = MealyHMM()
    for state in states:
        m.graph.add_state(state)
    for source, target, symbol, prob in edges:
        m.graph.add_transition(source, target, **{ATTR_EMISSION: symbol, ATTR_PROB: prob})
    return m


def test_public_exports():
    names = {
        "PredictiveSeparation",
        "SynchronizationError",
        "synchronizing_words",
        "target_synchronization_radius",
        "predictive_separation",
        "predictive_separation_profile",
        "synchronization_error",
        "synchronization_error_bound",
    }
    assert set(diagnostics.__all__) == names
    for name in names:
        assert name in sofic.__all__
        assert name in generators.__all__
        assert getattr(sofic, name) is getattr(generators, name) is getattr(diagnostics, name)


def test_epsilon_machine_wrappers_and_budgets():
    m = even_process()
    assert m.synchronizing_words(max_subsets=10) == synchronizing_words(m, max_subsets=10)
    assert m.target_synchronization_radius(max_subsets=10) == target_synchronization_radius(m, max_subsets=10)
    assert m.predictive_separation(2, max_words=20) == predictive_separation(m, 2, max_words=20)
    assert m.synchronization_error(2, max_words=20) == synchronization_error(m, 2, max_words=20)
    assert m.synchronization_error(2, method="monte_carlo", n_samples=30, rng=37) == synchronization_error(
        m, 2, method="monte_carlo", n_samples=30, rng=37
    )
    for action in (
        lambda: m.synchronizing_words(max_subsets=1),
        lambda: m.target_synchronization_radius(max_subsets=1),
        lambda: m.predictive_separation(2, max_words=1),
        lambda: m.synchronization_error(2, max_words=1),
    ):
        with pytest.raises(ValueError, match="budget"):
            action()


def test_radius_and_witnesses():
    golden = golden_mean()
    assert synchronizing_words(golden) == {"A": ("0",), "B": ("1",)}
    assert target_synchronization_radius(golden) == 1
    even = even_process()
    assert synchronizing_words(even) == {"A": ("0",), "B": ("0", "1")}
    assert target_synchronization_radius(even) == 2
    abc = alternating_biased_coins(0.8, 0.2)
    assert all(w is None for w in synchronizing_words(abc).values())
    assert math.isinf(target_synchronization_radius(abc))
    even.graph.add_transition("B", "B", **{ATTR_EMISSION: "0", ATTR_PROB: 0.0})
    assert target_synchronization_radius(even) == 2


def test_separation_and_delayed_distinguishability():
    abc = alternating_biased_coins(0.8, 0.2)
    assert predictive_separation(abc, 1).margin == pytest.approx(0.6)
    assert predictive_separation(alternating_biased_coins(0.5, 0.5), 3).margin == 0
    delayed = machine([("A", "B", 0, 1), ("B", "C", 0, 1), ("C", "A", 1, 1)])
    profile = predictive_separation_profile(delayed, 2)
    assert [x.margin for x in profile] == [0, 0, 1]
    assert profile[1].pair == ("A", "B")
    with pytest.raises(FrozenInstanceError):
        profile[0].margin = 2  # ty: ignore[invalid-assignment]


def test_saturated_tv_with_positive_overlap():
    m = machine([("A", "B", 0, 1.0), ("A", "B", 1, 1e-20), ("B", "A", 1, 1.0)])
    profile = predictive_separation_profile(m, 2)
    gamma = profile[1].margin
    assert gamma == math.nextafter(1.0, 0.0)
    assert profile[2].margin < 1
    error = synchronization_error(m, 1).value
    assert error == pytest.approx(5e-21, rel=1e-12, abs=0)
    assert error <= synchronization_error_bound(2, 1, separation=gamma)


def test_overlap_support_survives_underflow_and_selects_minimizing_pair():
    rare = machine([("A", "B", 0, 1.0), ("A", "B", 1, 1e-200), ("B", "A", 1, 1.0)])
    assert predictive_separation(rare, 8).margin < 1
    three = machine([("A", "B", "x", 1), ("B", "C", "y", 1), ("C", "A", "x", 1e-20), ("C", "A", "z", 1)])
    result = predictive_separation(three, 1)
    assert result.margin == math.nextafter(1.0, 0.0)
    assert result.pair == ("A", "C")
    disjoint = machine([("A", "B", "x", 1), ("B", "A", "y", 1)])
    assert predictive_separation(disjoint, 1).margin == 1


def test_stationary_tuple_labels_and_one_state():
    a, b = ("x", 1), ("y", 2)
    sym = ("symbol", 1)
    m = machine([(a, b, sym, 1), (b, a, sym, 1)])
    m.initial_distribution = {a: 1}
    model = _model(m)
    assert model.states == tuple(m.reindex().states)
    assert np.allclose(model.pi, [0.5, 0.5])
    assert model.successors[0, sym] == 1
    assert synchronization_error(m, 0).value == pytest.approx(0.5)
    assert synchronization_error(m, 3).value == pytest.approx(0.5)
    one = bernoulli()
    assert list(synchronizing_words(one).values()) == [()]
    assert target_synchronization_radius(one) == 0
    assert predictive_separation(one, 0).margin == 1
    assert predictive_separation(one, 0).pair is None
    assert synchronization_error(one, 0).value == 0
    assert synchronization_error_bound(1, 0, separation=1) == 0


def abc_error(p, q, length):
    result = 0.0
    for word in itertools.product((0, 1), repeat=length):
        laws = []
        for start in (0, 1):
            prob = 1.0
            for i, bit in enumerate(word):
                bias = (p, q)[(start + i) % 2]
                prob *= bias if bit else 1 - bias
            laws.append(prob)
        result += min(laws) / 2
    return result


@pytest.mark.parametrize("length", range(9))
def test_abc_error_and_bound(length):
    m = alternating_biased_coins(0.8, 0.2)
    error = synchronization_error(m, length)
    assert error.value == pytest.approx(abc_error(0.8, 0.2, length), abs=1e-14)
    assert error.n_samples is None and error.standard_error is None
    assert error.value <= synchronization_error_bound(2, length, separation=0.6) + 1e-14


def test_monte_carlo_and_standard_error():
    m = alternating_biased_coins(0.8, 0.2)
    x = synchronization_error(m, 6, method="monte_carlo", n_samples=5000, rng=7)
    assert x == synchronization_error(m, 6, method="monte_carlo", n_samples=5000, rng=7)
    assert x.standard_error is not None
    assert x.n_samples == 5000 and x.standard_error > 0
    assert abs(x.value - abc_error(0.8, 0.2, 6)) < 5 * x.standard_error
    assert synchronization_error(m, 0, method="monte_carlo", n_samples=1, rng=1).standard_error is None


def test_monte_carlo_standard_error_matches_independent_samples():
    p, q, count, seed = 0.8, 0.2, 100, 42
    generator = np.random.default_rng(seed)
    errors = []
    for _ in range(count):
        state = int(generator.choice(2, p=[0.5, 0.5]))
        word = []
        for _ in range(2):
            bias = (p, q)[state]
            word.append(int(generator.choice(2, p=[1 - bias, bias])))
            state = 1 - state
        laws = []
        for initial in (0, 1):
            law = 1.0
            for i, bit in enumerate(word):
                bias = (p, q)[(initial + i) % 2]
                law *= bias if bit else 1 - bias
            laws.append(law)
        errors.append(min(laws) / sum(laws))
    result = synchronization_error(alternating_biased_coins(p, q), 2, method="monte_carlo", n_samples=count, rng=seed)
    assert result.value == pytest.approx(np.mean(errors))
    assert result.standard_error == pytest.approx(np.std(errors, ddof=1) / math.sqrt(count))


def test_bounds_and_budgets():
    assert synchronization_error_bound(2, 0, separation=1, horizon=2) == 0.5
    assert synchronization_error_bound(2, 1, separation=1, horizon=2) == 0.5
    assert synchronization_error_bound(2, 2, separation=1, horizon=2) == 0
    assert synchronization_error_bound(10, 0, separation=0) == 1
    with pytest.raises(ValueError, match="max_subsets"):
        synchronizing_words(even_process(), max_subsets=1)
    for f in (predictive_separation, synchronization_error):
        with pytest.raises(ValueError, match="max_words"):
            f(golden_mean(), 10, max_words=3)
    # A single live word still incurs prefix work.
    periodic = machine([(0, 1, "a", 1), (1, 0, "a", 1)])
    with pytest.raises(ValueError, match="max_words"):
        synchronization_error(periodic, 5, max_words=5)


@pytest.mark.parametrize("bad", [True, -1, 1.1, float("nan")])
def test_invalid_integers(bad):
    with pytest.raises(ValueError):
        predictive_separation(golden_mean(), bad)
    with pytest.raises(ValueError):
        synchronization_error(golden_mean(), bad)
    with pytest.raises(ValueError):
        target_synchronization_radius(golden_mean(), max_subsets=bad)


@pytest.mark.parametrize("gamma", [True, -0.1, 1.1, float("nan"), float("inf"), "0.5"])
def test_invalid_separation(gamma):
    with pytest.raises(ValueError):
        synchronization_error_bound(2, 1, separation=gamma)


def test_invalid_models():
    cases = [
        machine([], states=[0]),
        machine([(0, 0, "x", float("nan"))]),
        machine([(0, 0, "x", -0.5), (0, 0, "x", 1.5)]),
        machine([(0, 0, "x", 0.5)]),
        machine([(0, 0, None, 1)]),
        machine([(0, 0, "x", 1), (1, 1, "x", 1)]),
        machine([(0, 0, "x", 0.5), (0, 1, "x", 0.5), (1, 0, "x", 1)]),
    ]
    for m in cases:
        with pytest.raises(ValueError):
            _model(m)
    with pytest.raises(TypeError):
        _model(object())


def test_nonstationary_initial_distribution_is_ignored_and_not_changed():
    m = golden_mean()
    expected = synchronization_error(m, 0).value
    m.initial_distribution = {"A": 1.0}
    assert synchronization_error(m, 0).value == pytest.approx(expected)
    assert m.initial_distribution == {"A": 1.0}


def test_rare_word_and_parallel_edges():
    m = machine([(0, 0, "a", 1 - 1e-12), (0, 1, "b", 1e-12), (1, 0, "a", 1)])
    assert predictive_separation(m, 1).margin == pytest.approx(1e-12, rel=1e-4)
    parallel = machine([(0, 0, "x", 0.25), (0, 0, "x", 0.75)])
    assert _model(parallel).matrices["x"][0, 0] == 1
