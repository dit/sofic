"""Independent checks of Cotumaccio's ordered-autobisimulation quotient."""

import random
from collections import deque

import pytest

from sofic.automata.dfa import DFA
from sofic.automata.nfa import NFA
from sofic.automata.wheeler import WheelerError, WheelerOrder, is_wheeler, minimize_wheeler
from sofic.automata.wheeler_bisimulation import minimize_wheeler_bisimulation, wheeler_bisimulation
from sofic.graph import EPSILON


def make_machine(n, edges, final=(), initial=(0,), cls=NFA, alphabet="ab"):
    m = cls(input_alphabet=frozenset(alphabet), initial_states=frozenset(initial), accepting_states=frozenset(final))
    for i in range(n):
        m.graph.add_state(i)
    for u, a, v in edges:
        m.add_transition(u, v, a)
    return m


def paper_order(edges, order, alphabet="ab"):
    rank = {u: i for i, u in enumerate(order)}
    return all(
        not (rank[v] < rank[y]) or (alphabet.index(a) <= alphabet.index(b) and (a != b or rank[u] <= rank[x]))
        for u, a, v in edges
        for x, b, y in edges
    )


def brute_partition(n, edges, final):
    """Enumerate all 2**(n-1) interval partitions; select the largest relation."""
    candidates = []
    for mask in range(1 << max(0, n - 1)):
        blocks = []
        for i in range(n):
            if i == 0 or mask & (1 << (i - 1)):
                blocks.append([])
            blocks[-1].append(i)
        cls = {v: i for i, block in enumerate(blocks) for v in block}
        if any(len({v in final for v in block}) > 1 for block in blocks):
            continue
        signatures = {v: {(a, cls[t]) for u, a, t in edges if u == v} for v in range(n)}
        if any(any(signatures[v] != signatures[block[0]] for v in block) for block in blocks):
            continue
        candidates.append(tuple(tuple(block) for block in blocks))
    if not candidates:
        return ()
    best = min(candidates, key=len)
    # Verify maximum, not merely minimum cardinality.
    pairs = {(u, v) for block in best for u in block for v in block}
    assert all((u, v) in pairs for partition in candidates for block in partition for u in block for v in block)
    return best


def refinement_oracle(n, edges, final):
    """Independently iterate adjacent signature splits to a fixed point."""
    blocks = []
    for state in range(n):
        if not blocks or ((blocks[-1][-1] in final) != (state in final)):
            blocks.append([state])
        else:
            blocks[-1].append(state)
    while True:
        index = {state: i for i, block in enumerate(blocks) for state in block}
        signatures = [{(a, index[v]) for u, a, v in edges if u == state} for state in range(n)]
        new = []
        for block in blocks:
            for pos, state in enumerate(block):
                if not pos or signatures[state] != signatures[block[pos - 1]]:
                    new.append([])
                new[-1].append(state)
        if len(new) == len(blocks):
            return tuple(tuple(block) for block in new)
        blocks = new


def same_language(a, b):
    """Exact language equality via a product of NFA subset constructions."""
    pending = deque([(frozenset(a.initial_states), frozenset(b.initial_states))])
    seen = set(pending)
    while pending:
        x, y = pending.popleft()
        if bool(x & a.accepting_states) != bool(y & b.accepting_states):
            return False
        for symbol in a.input_alphabet | b.input_alphabet:
            nxt = (
                frozenset(t for s in x for t in a.delta(s, symbol)),
                frozenset(t for s in y for t in b.delta(s, symbol)),
            )
            if nxt not in seen:
                seen.add(nxt)
                pending.append(nxt)
    return True


def test_exhaustive_single_label_three_states():
    possible = [(u, "a", v) for u in range(3) for v in range(3)]
    for edge_mask in range(1 << len(possible)):
        edges = [e for i, e in enumerate(possible) if edge_mask & (1 << i)]
        if not paper_order(edges, range(3)):
            continue
        for final_mask in range(8):
            final = {i for i in range(3) if final_mask & (1 << i)}
            m = make_machine(3, edges, final, alphabet="a")
            expected = brute_partition(3, edges, final)
            assert expected == refinement_oracle(3, edges, final)
            assert wheeler_bisimulation(m, order=(0, 1, 2)) == expected
            q = minimize_wheeler_bisimulation(m, order=(0, 1, 2))
            q_order = tuple(block[0] for block in expected)
            q_edges = [(t.source, t.data["symbol"], t.target) for t in q.transitions()]
            assert paper_order(q_edges, q_order, "a")
            assert same_language(m, q)
            assert len(wheeler_bisimulation(q, order=q_order)) == len(expected)


def test_exhaustive_binary_acyclic_graphs():
    possible = [(u, a, v) for u in range(3) for v in range(u, 3) for a in "ab"]
    for mask in range(1 << len(possible)):
        edges = [edge for i, edge in enumerate(possible) if mask & (1 << i)]
        if not paper_order(edges, range(3)):
            continue
        for final_mask in range(8):
            final = {i for i in range(3) if final_mask & (1 << i)}
            m = make_machine(3, edges, final)
            expected = brute_partition(3, edges, final)
            assert expected == refinement_oracle(3, edges, final)
            assert wheeler_bisimulation(m, order=(0, 1, 2)) == expected


def test_all_two_state_binary_graphs():
    possible = [(u, a, v) for u in range(2) for v in range(2) for a in "ab"]
    for mask in range(1 << len(possible)):
        edges = [edge for i, edge in enumerate(possible) if mask & (1 << i)]
        if not paper_order(edges, range(2)):
            continue
        for final_mask in range(4):
            final = {i for i in range(2) if final_mask & (1 << i)}
            m = make_machine(2, edges, final)
            expected = brute_partition(2, edges, final)
            assert wheeler_bisimulation(m, order=(0, 1)) == expected
            q = minimize_wheeler_bisimulation(m, order=(0, 1))
            assert same_language(m, q)
            assert paper_order(
                [(t.source, t.data["symbol"], t.target) for t in q.transitions()],
                tuple(block[0] for block in expected),
            )


def test_boundary_propagation_back_through_chain():
    edges = [(0, "a", 1), (1, "a", 2), (2, "a", 3)]
    m = make_machine(4, edges, {3}, alphabet="a")
    assert wheeler_bisimulation(m, order=(0, 1, 2, 3)) == ((0,), (1,), (2,), (3,))


def test_four_state_trimmed_wheeler_nfas_against_oracles():
    rng = random.Random(260207964)
    # Base chain guarantees reachability; final state guarantees co-reachability.
    # Sample extra edges, retaining only graphs satisfying the paper's axioms.
    possible = [(u, a, v) for u in range(4) for v in range(4) for a in "ab"]
    chain = {(0, "a", 1), (1, "a", 2), (2, "a", 3)}
    checked = 0
    for _ in range(5000):
        edges = list(chain | {edge for edge in possible if rng.random() < 0.08})
        if not paper_order(edges, range(4)):
            continue
        final = {3} | {i for i in range(3) if rng.randrange(2)}
        m = make_machine(4, edges, final)
        expected = brute_partition(4, edges, final)
        assert expected == refinement_oracle(4, edges, final)
        assert wheeler_bisimulation(m, order=tuple(range(4))) == expected
        q = minimize_wheeler_bisimulation(m, order=tuple(range(4)))
        assert same_language(m, q)
        checked += 1
    assert checked > 100


def test_paper_convention_is_not_repository_wheeler_convention():
    # Paper Def. 3 compares distinct target states, so their merger may have
    # incoming 'a' and 'b'. The repository's graph convention forbids this.
    m = make_machine(3, [(0, "a", 1), (0, "b", 2)], {1, 2}, cls=DFA)
    assert is_wheeler(m)
    assert wheeler_bisimulation(m, order=(0, 1, 2)) == ((0,), (1, 2))
    q = minimize_wheeler_bisimulation(m, order=(0, 1, 2))
    assert not is_wheeler(q)
    assert paper_order([(t.source, t.data["symbol"], t.target) for t in q.transitions()], (0, 1))
    assert len(list(minimize_wheeler(m).states())) == 3
    assert same_language(m, q)


def test_paper_allows_multi_labeled_initial_loop():
    m = make_machine(1, [(0, "a", 0), (0, "b", 0)], {0})
    assert not is_wheeler(m)
    assert wheeler_bisimulation(m, order=(0,)) == ((0,),)
    q = minimize_wheeler_bisimulation(m, order=(0,))
    assert same_language(m, q)


def test_single_label_dfa_agrees_with_existing_minimizer():
    m = make_machine(4, [(0, "a", 1), (1, "a", 2), (2, "a", 3), (3, "a", 3)], {1, 2, 3}, cls=DFA, alphabet="a")
    q = minimize_wheeler_bisimulation(m, order=(0, 1, 2, 3))
    old = minimize_wheeler(m)
    assert len(list(q.states())) == len(list(old.states())) == 2
    assert is_wheeler(q) and same_language(q, old)


def test_initial_states_are_mapped_not_colored():
    m = make_machine(2, [(0, "a", 1), (1, "a", 1)], {0, 1}, alphabet="a")
    assert wheeler_bisimulation(m, order=(0, 1)) == ((0, 1),)
    q = minimize_wheeler_bisimulation(m, order=(0, 1))
    assert q.initial_states == {0} and q.accepting_states == {0}
    assert same_language(m, q)
    m.initial_states = frozenset({1})
    with pytest.raises(WheelerError):
        wheeler_bisimulation(m, order=(0, 1))
    m.initial_states = frozenset({0, 1})
    assert same_language(m, minimize_wheeler_bisimulation(m, order=(0, 1)))


def test_order_validation_and_search():
    m = make_machine(3, [(0, "a", 1), (0, "b", 2)], {1, 2})
    assert wheeler_bisimulation(m) == ((0,), (1, 2))
    for invalid in [(0, 1), (0, 1, 1), (1, 0, 2), (0, 2, 1)]:
        with pytest.raises(WheelerError):
            wheeler_bisimulation(m, order=invalid)
    with pytest.raises(WheelerError):
        wheeler_bisimulation(m, order=WheelerOrder((0, 1, 2), {0: 0}))
    with pytest.raises(WheelerError):
        wheeler_bisimulation(m, order=(0, 1, 2), symbol_key=lambda _: 0)
    with pytest.raises(WheelerError):
        wheeler_bisimulation(m, order=(0, 1, 2), symbol_key=lambda a: 1 if a == "a" else "b")
    with pytest.raises(TypeError):
        wheeler_bisimulation(m, order=(0, 1, 2), symbol_key=42)
    with pytest.raises(WheelerError):
        wheeler_bisimulation(m, order=(0, 1, 2), symbol_key=lambda a: -ord(a))
    assert wheeler_bisimulation(m, order=(0, 2, 1), symbol_key=lambda a: -ord(a)) == ((0,), (2, 1))
    for bad in (-1, 1.5, True):
        with pytest.raises((ValueError, TypeError)):
            wheeler_bisimulation(m, order=(0, 1, 2), max_order_permutations=bad)


def test_paper_only_order_and_bounded_search():
    m = make_machine(2, [(0, "a", 1), (0, "b", 1)], {1})
    assert wheeler_bisimulation(m, order=(0, 1)) == ((0,), (1,))
    assert wheeler_bisimulation(m) == ((0,), (1,))
    with pytest.raises(WheelerError, match="limit"):
        wheeler_bisimulation(m, max_order_permutations=0)


def test_dfa_rejects_nondeterminism():
    m = make_machine(3, [(0, "a", 1)], {1}, cls=DFA)
    m.graph.add_transition(0, 2, symbol="a")
    with pytest.raises(WheelerError, match="nondeterministic"):
        wheeler_bisimulation(m, order=(0, 1, 2))


def test_epsilon_missing_marks_and_empty():
    m = make_machine(1, [], {0}, alphabet="a")
    m.add_transition(0, 0, EPSILON)
    with pytest.raises(WheelerError):
        wheeler_bisimulation(m, order=(0,))
    empty = make_machine(0, [], initial=(), alphabet="a")
    assert wheeler_bisimulation(empty, order=()) == ()
    assert list(minimize_wheeler_bisimulation(empty, order=()).states()) == []
    empty.initial_states = frozenset({1})
    with pytest.raises(WheelerError):
        wheeler_bisimulation(empty, order=())
