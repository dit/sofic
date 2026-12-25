"""Regression tests for the stationary edge metric."""

from dataclasses import FrozenInstanceError
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from sofic.examples import bernoulli, even_process, golden_mean
from sofic.generators.mealy import MealyHMM
from sofic.inference import machine_distance as md


def _machine(states, edges, initial=None):
    machine = MealyHMM(initial_distribution=initial)
    for state in states:
        machine.graph.add_state(state)
    for source, symbol, target, probability in edges:
        machine.add_transition(source, target, symbol, probability)
    return machine


def _reference(left, right):
    """Independent dictionary calculation of the padded permutation minimum."""

    def distribution(machine):
        states = tuple(machine.states())
        index = {s: i for i, s in enumerate(states)}
        transition = np.zeros((len(states), len(states)))
        edges = list(machine.transitions())
        for edge in edges:
            transition[index[edge.source], index[edge.target]] += float(edge.data["prob"])
        system = transition.T - np.eye(len(states))
        system[-1] = 1
        rhs = np.zeros(len(states))
        rhs[-1] = 1
        pi = np.linalg.solve(system, rhs)
        return states, {
            (index[e.source], e.data["emission"], index[e.target]): pi[index[e.source]] * float(e.data["prob"])
            for e in edges
        }

    a, da = distribution(left)
    b, db = distribution(right)
    n = max(len(a), len(b))
    values = []
    for perm in permutations(range(n)):
        inverse = {v: i for i, v in enumerate(perm)}
        aligned = {(inverse[i], x, inverse[j]): p for (i, x, j), p in db.items()}
        values.append(sum(abs(da.get(k, 0) - aligned.get(k, 0)) for k in da.keys() | aligned.keys()) / 2)
    return min(values)


def test_golden_mean_paper_example_and_factory_parameter():
    a, b = golden_mean(0.5), golden_mean(1 / 3)
    assert sorted(md.stationary_edge_distribution(a).values()) == pytest.approx([1 / 3] * 3)
    assert sorted(md.stationary_edge_distribution(b).values()) == pytest.approx([1 / 5, 2 / 5, 2 / 5])
    assert md.stationary_edge_distance(a, b).value == pytest.approx(2 / 15)
    assert sorted(md.stationary_edge_distribution(golden_mean(0.25)).values()) == pytest.approx([1 / 7, 3 / 7, 3 / 7])


def test_invariant_to_relabeling_and_insertion_order():
    model = golden_mean(0.5)
    renamed = _machine(
        [("tuple", 1), 42], [(42, "0", 42, 0.5), (42, "1", ("tuple", 1), 0.5), (("tuple", 1), "0", 42, 1)]
    )
    result = md.stationary_edge_distance(model, renamed)
    assert result.value == pytest.approx(0)
    assert dict(result.matching) == {"A": 42, "B": ("tuple", 1)}
    assert result.unmatched_left == result.unmatched_right == ()
    assert result.permutations_evaluated == 2
    with pytest.raises(FrozenInstanceError):
        result.value = 2  # ty: ignore[invalid-assignment]


def test_constant_source_and_different_state_counts():
    constant = _machine(["only"], [("only", "0", "only", 1)])
    gm = golden_mean()
    result = md.stationary_edge_distance(constant, gm)
    reverse = md.stationary_edge_distance(gm, constant)
    assert result.value == pytest.approx(2 / 3)
    assert reverse.value == pytest.approx(result.value)
    assert len(result.unmatched_right) == len(reverse.unmatched_left) == 1
    assert result.unmatched_left == reverse.unmatched_right == ()
    assert result.permutations_evaluated == 2


def test_fixed_symbols_and_one_state():
    a = _machine([1], [(1, "a", 1, 1)])
    b = _machine([("b",)], [(("b",), "b", ("b",), 1)])
    assert md.stationary_edge_distance(a, b).value == pytest.approx(1)
    assert md.stationary_edge_distance(a, a).value == 0
    assert md.stationary_edge_distance(a, b).permutations_evaluated == 1
    assert md.stationary_edge_distribution(a) == {(1, "a", 1): 1}


def test_symbol_alignment_uses_equality_with_mixed_labels():
    a = _machine(["a"], [("a", 1, "a", 0.25), ("a", ("x", 2), "a", 0.75)])
    b = _machine(["b"], [("b", 1.0, "b", 0.5), ("b", "x", "b", 0.5)])
    assert md.stationary_edge_distance(a, b).value == pytest.approx(0.75)
    assert md.stationary_edge_distance(a, a, max_permutations=1).value == 0


def test_optimum_need_not_preserve_topology():
    # Their symbol edge counts differ: no labeled graph isomorphism exists.
    gm, even = golden_mean(), even_process()
    result = md.stationary_edge_distance(gm, even)
    assert result.value < 1
    assert result.value == pytest.approx(_reference(gm, even))
    assert len(result.matching) == 2


def test_reference_on_small_presentations():
    three = _machine(["x", 3, ("z",)], [("x", 0, 3, 1), (3, 0, ("z",), 1), (("z",), 0, "x", 1)])
    models = [bernoulli(0.3), golden_mean(), even_process(0.3), three]
    for a in models:
        for b in models:
            result = md.stationary_edge_distance(a, b)
            assert result.value == pytest.approx(_reference(a, b), abs=1e-12)
            assert result.value == pytest.approx(md.stationary_edge_distance(b, a).value, abs=1e-12)
            assert 0 <= result.value <= 1


@pytest.mark.parametrize("budget", [0, -1, True, False, 1.5, float("inf"), None, "2"])
def test_invalid_budgets(budget):
    with pytest.raises(ValueError, match="max_permutations"):
        md.stationary_edge_distance(golden_mean(), golden_mean(), max_permutations=budget)


def test_budget_precedes_enumeration(monkeypatch):
    def fail(*args):
        raise AssertionError("must not enumerate")

    monkeypatch.setattr(md, "permutations", fail)
    with pytest.raises(ValueError, match="max_permutations"):
        md.stationary_edge_distance(golden_mean(), golden_mean(), max_permutations=1)


def test_invalid_models_rejected():
    empty = MealyHMM()
    nonstochastic = _machine(["a"], [("a", "x", "a", 0.5)])
    negative = _machine(["a"], [("a", "x", "a", 1.1), ("a", "x", "a", -0.1)])
    nonfinite = _machine(["a"], [("a", "x", "a", float("nan"))])
    reducible = _machine(["a", "b"], [("a", "x", "a", 1), ("b", "x", "b", 1)])
    nonunifilar = _machine(["a", "b"], [("a", "x", "a", 0.5), ("a", "x", "b", 0.5), ("b", "x", "a", 1)])
    for invalid in (empty, nonstochastic, negative, nonfinite, reducible, nonunifilar):
        with pytest.raises(ValueError):
            md.stationary_edge_distribution(invalid)
        with pytest.raises(ValueError):
            md.stationary_edge_distance(golden_mean(), invalid)


def test_initial_distribution_ignored_and_no_mutation():
    a = golden_mean()
    b = golden_mean()
    a.initial_distribution = {"A": 1.0}
    b.initial_distribution = {"B": 1.0}
    before = [(tuple(m.states()), list(m.transitions()), dict(m.initial_distribution)) for m in (a, b)]
    assert md.stationary_edge_distance(a, b).value == pytest.approx(0)
    md.stationary_edge_distribution(a)
    assert before == [(tuple(m.states()), list(m.transitions()), dict(m.initial_distribution)) for m in (a, b)]


def test_none_actual_state_is_not_padding(monkeypatch):
    # NetworkX disallows None nodes, so exercise the model boundary directly.
    left = SimpleNamespace(states=(None,), matrices={"x": np.array([[1.0]])}, pi=np.array([1.0]))
    right = SimpleNamespace(
        states=(None, "other"), matrices={"x": np.array([[0.0, 1.0], [1.0, 0.0]])}, pi=np.array([0.5, 0.5])
    )
    monkeypatch.setattr(md, "_model", lambda value: value)
    result = md.stationary_edge_distance(left, right)
    assert len(result.matching) == 1
    assert result.matching[0][0] is None
    assert len(result.unmatched_right) == 1
    assert result.unmatched_left == ()
    assert md.stationary_edge_distribution(left) == {(None, "x", None): 1.0}

    other = SimpleNamespace(
        states=(None, "other"), matrices={"x": np.array([[0.0, 1.0], [0.0, 1.0]])}, pi=np.array([0.5, 0.5])
    )
    single = SimpleNamespace(states=("single",), matrices={"x": np.array([[1.0]])}, pi=np.array([1.0]))
    assert md.stationary_edge_distance(single, other).unmatched_right == (None,)
    assert md.stationary_edge_distance(other, single).unmatched_left == (None,)
