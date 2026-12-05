"""Edge cases of the Eq. (15) helpers in :mod:`sofic.generators.bidirectional_construction`."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sofic.examples import alternating_biased_coins, even_process, golden_mean
from sofic.exceptions import StochasticValidationError
from sofic.generators import bidirectional_construction as bc
from sofic.generators.bidirectional_construction import infer_reverse_epsilon_machine
from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
from sofic.generators.epsilon_machine import EpsilonMachine
from sofic.generators.reversal import time_reverse_stochastic
from sofic.graph import ATTR_EMISSION, ATTR_FUTURE_SYMBOL, ATTR_PROB, TransitionGraph


def _graph(edges) -> TransitionGraph:
    graph = TransitionGraph()
    for source, target, symbol, prob in edges:
        graph.add_state(source)
        graph.add_state(target)
        graph.add_transition(source, target, **{ATTR_EMISSION: symbol, ATTR_PROB: prob})
    return graph


def test_mismatched_alphabets_are_rejected():
    forward = golden_mean()
    other = EpsilonMachine.from_hmm(even_process())
    other.observation_alphabet = frozenset({"0", "1", "2"})
    with pytest.raises(StochasticValidationError, match="alphabets must match"):
        bc.build_bidirectional_epsilon_machine(forward, other)


def test_graph_from_raw_aggregates_and_skips_massless_rows():
    a, b, c = ("a", "x"), ("b", "x"), ("c", "x")
    raw = {a: [(b, "0", 0.25), (b, "0", 0.25), (a, "1", 0.5)], b: [], c: [(a, "0", 0.0)]}
    graph = bc._graph_from_raw(raw)
    assert not list(graph.out_transitions(b))
    assert not list(graph.out_transitions(c))
    probs = {(t.target, t.data[ATTR_EMISSION]): t.data[ATTR_PROB] for t in graph.out_transitions(a)}
    assert probs == {(b, "0"): 0.5, (a, "1"): 0.5}


def test_graph_from_raw_keeps_symbolic_weights_exact():
    sp = pytest.importorskip("sympy")
    p = sp.Symbol("p", positive=True)
    a, b = ("a", "x"), ("b", "x")
    graph = bc._graph_from_raw({a: [(a, "0", p), (b, "1", 1 - p)]})
    probs = {t.target: t.data[ATTR_PROB] for t in graph.out_transitions(a)}
    assert sp.simplify(probs[a] - p) == 0
    assert sp.simplify(probs[b] - (1 - p)) == 0


def test_clean_probability_rounds_only_float_noise():
    sp = pytest.importorskip("sympy")
    assert bc._clean_probability(0.1 + 0.2) == 0.3
    x = sp.Symbol("x")
    assert bc._clean_probability(x * 2 / 2) == x


def test_prune_of_an_empty_graph_is_empty():
    graph, initial = bc._prune_to_stationary_support(TransitionGraph(), golden_mean(), golden_mean())
    assert initial == {}
    assert not list(graph.states())


def test_future_symbol_annotations_filter_compatible_pairs():
    forward = golden_mean()
    reverse = infer_reverse_epsilon_machine(forward)
    states = sorted(reverse.states(), key=repr)
    reverse.graph.nx.nodes[states[0]][ATTR_FUTURE_SYMBOL] = "1"
    reverse.graph.nx.nodes[states[1]][ATTR_FUTURE_SYMBOL] = "9"
    mapping = bc._infer_future_symbols(reverse)
    assert mapping[states[0]] == "1"
    pairs = bc._compatible_pairs(forward, reverse)
    assert all(gamma != states[1] for _alpha, gamma in pairs)
    assert all(bc._forward_emits(forward, alpha, "1") for alpha, gamma in pairs if gamma == states[0])


def test_states_named_by_symbols_carry_their_future_symbol():
    machine = EpsilonMachine(observation_alphabet=frozenset({"0", "1"}))
    for state in ("0", "1", "z"):
        machine.graph.add_state(state)
    assert bc._infer_future_symbols(machine) == {"0": "0", "1": "1"}


def test_joint_pi_on_pair_subset_rejects_leaky_or_empty_components():
    a, b = ("a", "x"), ("b", "x")
    graph = _graph([(a, a, "0", 0.5), (a, b, "1", 0.5), (b, a, "0", 1.0)])
    assert bc._joint_pi_on_pair_subset(graph, []) is None
    assert bc._joint_pi_on_pair_subset(graph, [a]) is None
    joint = bc._joint_pi_on_pair_subset(graph, [a, b])
    assert joint == {a: pytest.approx(2 / 3), b: pytest.approx(1 / 3)}


def test_joint_pi_on_pair_subset_with_symbolic_rows():
    sp = pytest.importorskip("sympy")
    p = sp.Symbol("p", positive=True)
    a, b = ("a", "x"), ("b", "x")
    graph = _graph([(a, a, "0", p), (a, b, "1", 1 - p), (b, a, "0", sp.Integer(1))])
    joint = bc._joint_pi_on_pair_subset(graph, [a, b])
    assert joint is not None
    assert sp.simplify(joint[a] - 1 / (2 - p)) == 0
    leaky = _graph([(a, a, "0", p), (b, a, "0", sp.Integer(1))])
    assert bc._joint_pi_on_pair_subset(leaky, [a, b]) is None


def test_symbolic_marginal_errors():
    sp = pytest.importorskip("sympy")
    p = sp.Symbol("p", positive=True)
    assert bc._abs_marginal_error(0.25, 0.25) == 0.0
    assert bc._abs_marginal_error(0.25, 0.5) == 0.25
    assert bc._abs_marginal_error(sp.Rational(1, 2), sp.Rational(1, 4)) == 0.25
    assert bc._abs_marginal_error(p, sp.Rational(1, 4)) == math.inf


def test_symbolic_stationary_state_probabilities():
    sp = pytest.importorskip("sympy")
    from sofic.examples.epsilon_machines import from_symbol_matrices

    p = sp.Symbol("p", positive=True)
    one, zero = sp.Integer(1), sp.Integer(0)
    machine = from_symbol_matrices(
        ["A", "B"],
        ("0", "1"),
        {"0": [[1 - p, zero], [one, zero]], "1": [[zero, p], [zero, zero]]},
    )
    probs = bc._stationary_state_probabilities(machine)
    assert sp.simplify(probs["A"] - 1 / (1 + p)) == 0


def _forward_word_error(length: int) -> float:
    """Largest gap, over words of ``length``, between ``Pr(w | S⁺ = α)`` from the forward
    machine and from the bidirectional machine started in ``π(α, ·) / π⁺(α)``."""
    forward = alternating_biased_coins(0.5, 0.2)
    bidir = BidirectionalEpsilonMachine.from_forward(forward)
    joint = bidir.joint_distribution()
    error = 0.0
    for alpha in forward.states():
        mass = {state: p for state, p in joint.items() if state[0] == alpha}
        start = {state: p / sum(mass.values()) for state, p in mass.items()}
        expected = forward.word_probabilities(length, start=alpha)
        actual = bidir.word_probabilities(length, start=start)
        for word in expected.keys() | actual.keys():
            error = max(error, abs(expected.get(word, 0.0) - actual.get(word, 0.0)))
    return error


def test_forward_emission_mismatch_rejects_the_out_of_phase_component():
    """The alternating biased coins have two closed Eq. (15) components with the right
    marginals; in the out-of-phase one, each forward state emits with the other coin."""
    forward = alternating_biased_coins(0.5, 0.2)
    reverse = bc._relabel_collision_free(infer_reverse_epsilon_machine(forward), forward)
    graph = bc._build_eq15_graph(
        forward, time_reverse_stochastic(reverse), sources=bc._compatible_pairs(forward, reverse)
    )
    pi_plus = bc._stationary_state_probabilities(forward)
    joints = [
        bc._joint_pi_on_pair_subset(graph, sorted(component, key=repr))
        for component in bc._undirected_components(graph)
    ]
    errors = sorted(bc._forward_emission_mismatch(graph, joint, forward, pi_plus) for joint in joints if joint)
    assert errors == [pytest.approx(0.0, abs=1e-12), pytest.approx(0.15)]


def test_bidirectional_machine_reproduces_forward_words():
    assert _forward_word_error(6) < 1e-12


def test_bidirectional_pairing_does_not_depend_on_the_hash_seed():
    """The out-of-phase component used to win on the ``repr`` of the reverse state labels,
    which depend on ``PYTHONHASHSEED``."""
    script = f"import runpy; print(runpy.run_path({str(Path(__file__))!r})['_forward_word_error'](6))"
    for seed in range(8):
        out = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        )
        assert float(out.stdout.strip()) < 1e-12, f"PYTHONHASHSEED={seed}"
