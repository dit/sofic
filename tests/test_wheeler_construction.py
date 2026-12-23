"""Tests for the general minimum Wheeler DFA construction."""

import itertools
import random
from collections import deque

import pytest

from sofic.automata.dfa import DFA
from sofic.automata.wheeler import is_wheeler
from sofic.automata.wheeler_construction import WheelerConstructionLimitError, minimum_wheeler_dfa


def machine(states, initial, accepting, edges, alphabet=("a", "b")):
    dfa = DFA(
        input_alphabet=frozenset(alphabet), initial_states=frozenset(initial), accepting_states=frozenset(accepting)
    )
    for s in states:
        dfa.graph.add_state(s)
    for s, a, t in edges:
        dfa.add_transition(s, t, a)
    return dfa


def same_language(a, b):
    """Exact product search, including missing transitions as a dead state."""
    missing = object()
    initial = (next(iter(a.initial_states), missing), next(iter(b.initial_states), missing))
    queue = deque([initial])
    seen = {initial}
    alphabet = a.input_alphabet | b.input_alphabet
    while queue:
        x, y = queue.popleft()
        if (x in a.accepting_states) != (y in b.accepting_states):
            return False
        for symbol in alphabet:
            p = next(iter(a.delta(x, symbol)), missing) if x is not missing else missing
            q = next(iter(b.delta(y, symbol)), missing) if y is not missing else missing
            if (p, q) not in seen:
                seen.add((p, q))
                queue.append((p, q))
    return True


def assert_strong_wheeler(dfa, order, key=repr):
    states = list(dfa.states())
    assert len(order.states) == len(states)
    assert set(order.states) == set(states)
    rank = order.rank
    symbol_rank = {a: i for i, a in enumerate(sorted(dfa.input_alphabet, key=key))}
    edges = [(t.source, t.data["symbol"], t.target) for t in dfa.transitions()]
    targets = {t for _, _, t in edges}
    for s in set(states) - targets:
        assert all(rank[s] < rank[t] for t in targets)
    for u, a, v in edges:
        for x, b, y in edges:
            if symbol_rank[a] < symbol_rank[b]:
                assert rank[v] < rank[y]
            if a == b and rank[u] < rank[x]:
                assert rank[v] <= rank[y]


def test_unary_loop_minimum_uses_the_papers_initial_source_convention():
    dfa = machine([0], [0], [0], [(0, "a", 0)], alphabet=("a",))
    assert is_wheeler(dfa)
    result, order = minimum_wheeler_dfa(dfa, return_order=True)
    assert same_language(dfa, result)
    assert_strong_wheeler(result, order)
    assert len(list(result.states())) == 2
    assert all(t.target not in result.initial_states for t in result.transitions())


def test_full_language_requires_splitting_initial_and_incoming_labels():
    dfa = machine([0], [0], [0], [(0, "a", 0), (0, "b", 0)])
    result, order = minimum_wheeler_dfa(dfa, return_order=True)
    assert same_language(dfa, result)
    assert_strong_wheeler(result, order)
    assert len(list(result.states())) == 3


def test_cycles_and_trimmed_dead_states():
    dfa = machine(
        range(5),
        [0],
        [1, 2],
        [(0, "a", 1), (1, "a", 1), (1, "b", 2), (2, "b", 2), (0, "b", 3), (3, "b", 3), (4, "a", 4)],
    )
    result = minimum_wheeler_dfa(dfa)
    assert is_wheeler(result)
    assert same_language(dfa, result)
    assert len(list(result.states())) == 3


def test_empty_and_epsilon_languages():
    for initial, accepting in [([0], []), ([], [0])]:
        dfa = machine([0], initial, accepting, [(0, "a", 0)])
        result = minimum_wheeler_dfa(dfa)
        assert same_language(dfa, result)
        assert len(list(result.states())) == 1
        assert is_wheeler(result)
    dfa = machine([0], [0], [0], [])
    result = minimum_wheeler_dfa(dfa)
    assert same_language(dfa, result)
    assert len(list(result.states())) == 1


def test_mixed_labels_and_explicit_symbol_order():
    dfa = machine(
        ["start", 42, ("end",)],
        ["start"],
        [42, ("end",)],
        [("start", 7, 42), ("start", "a", ("end",)), (42, "a", ("end",))],
        alphabet=(7, "a"),
    )
    for key in (None, lambda x: (isinstance(x, int), repr(x))):
        result, order = minimum_wheeler_dfa(dfa, symbol_key=key, return_order=True)
        assert same_language(dfa, result)
        assert_strong_wheeler(result, order, key=repr if key is None else key)
    with pytest.raises(ValueError, match="strict total order"):
        minimum_wheeler_dfa(dfa, symbol_key=lambda _: 0)


def test_limits_are_not_nonexistence_claims():
    parity = machine([0, 1], [0], [0], [(0, "a", 1), (1, "a", 0)], alphabet=("a",))
    with pytest.raises(WheelerConstructionLimitError, match="undecided"):
        minimum_wheeler_dfa(parity, max_states=12)
    universal = machine([0], [0], [0], [(0, "a", 0), (0, "b", 0)])
    with pytest.raises(WheelerConstructionLimitError, match="undecided"):
        minimum_wheeler_dfa(universal, max_states=2)
    with pytest.raises(WheelerConstructionLimitError, match="max_steps"):
        minimum_wheeler_dfa(universal, max_steps=1)
    with pytest.raises(WheelerConstructionLimitError, match="max_input_transitions"):
        minimum_wheeler_dfa(universal, max_input_transitions=1)


def test_random_cyclic_dfas_exact_language_and_order():
    rng = random.Random(141)
    completed = 0
    for _ in range(200):
        edges = [(s, a, rng.randrange(3)) for s in range(3) for a in "ab" if rng.random() < 0.7]
        dfa = machine(range(3), [0], [s for s in range(3) if rng.random() < 0.5], edges)
        try:
            result, order = minimum_wheeler_dfa(
                dfa, max_states=40, max_transitions=100, max_steps=200, return_order=True
            )
        except WheelerConstructionLimitError:
            continue
        assert same_language(dfa, result), edges
        assert_strong_wheeler(result, order)
        completed += 1
    assert completed > 100


def test_incoming_edges_to_initial_and_self_loops():
    # Initial state is both revisited and entered by different letters.
    dfa = machine([0, 1], [0], [0], [(0, "a", 0), (0, "b", 1), (1, "a", 0), (1, "b", 1)])
    result, order = minimum_wheeler_dfa(dfa, return_order=True)
    assert same_language(dfa, result)
    assert_strong_wheeler(result, order)
    assert len(list(result.states())) == 3
    assert all(t.target not in result.initial_states for t in result.transitions())


def test_empty_language_order_witness_and_key_collision():
    dfa = machine([0], [0], [], [])
    result, order = minimum_wheeler_dfa(dfa, return_order=True)
    assert same_language(dfa, result)
    assert_strong_wheeler(result, order)

    class Symbol:
        def __repr__(self):
            return "collision"

    a, b = Symbol(), Symbol()
    dfa = machine([0], [0], [0], [(0, a, 0), (0, b, 0)], alphabet=(a, b))
    with pytest.raises(ValueError, match="strict total order"):
        minimum_wheeler_dfa(dfa)
    result, order = minimum_wheeler_dfa(dfa, symbol_key=lambda s: s is b, return_order=True)
    assert same_language(dfa, result)
    assert_strong_wheeler(result, order, key=lambda s: s is b)


def test_resource_validation_and_input_limits():
    dfa = machine([0, 1], [0], [1], [(0, "a", 1)])
    with pytest.raises(WheelerConstructionLimitError, match="max_input_states"):
        minimum_wheeler_dfa(dfa, max_input_states=1)
    with pytest.raises(ValueError, match="positive integer"):
        minimum_wheeler_dfa(dfa, max_steps=0)
    with pytest.raises(WheelerConstructionLimitError, match="max_transitions"):
        minimum_wheeler_dfa(machine([0], [0], [0], [(0, "a", 0), (0, "b", 0)]), max_transitions=1)


def test_minimal_against_all_small_source_wheeler_dfas():
    # Enumerate every binary partial DFA with at most three states and a source.
    for n in (1, 2, 3):
        for targets in itertools.product(range(-1, n), repeat=2 * n):
            edges = [
                (s, a, targets[2 * s + j]) for s in range(n) for j, a in enumerate("ab") if targets[2 * s + j] >= 0
            ]
            if any(t == 0 for _, _, t in edges):
                continue
            for bits in range(1 << n):
                dfa = machine(range(n), [0], [s for s in range(n) if bits & (1 << s)], edges)
                if not is_wheeler(dfa):
                    continue
                result = minimum_wheeler_dfa(dfa)
                assert same_language(dfa, result)
                assert is_wheeler(result)
                assert len(list(result.states())) <= n
