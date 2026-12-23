"""Convex forward bisimulation quotients of ordered Wheeler automata.

Cotumaccio, *Wheeler Bisimulations* (arXiv:2602.07964v2), Definitions 7,
9 and 11 and Theorem 12.  The paper's Wheeler axioms compare edges with
*distinct* targets; unlike :mod:`sofic.automata.wheeler`, they permit a state
with several incoming labels.  Consequently its quotient need not be Wheeler
under the more restrictive graph convention used by that module.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Callable, Hashable, Sequence
from typing import Any

from sofic.automata.dfa import DFA
from sofic.automata.nfa import NFA
from sofic.automata.wheeler import WheelerError, WheelerOrder, labeled_graph, wheeler_order_of_graph
from sofic.graph import ATTR_SYMBOL, EPSILON


def _prepare(
    machine: NFA | DFA,
    order: WheelerOrder | Sequence[Hashable] | None,
    symbol_key: Callable[[Any], Any] | None,
    max_order_permutations: int,
) -> tuple[Any, tuple[Hashable, ...]]:
    if not isinstance(machine, (NFA, DFA)):
        raise TypeError("expected an NFA or DFA")
    if isinstance(max_order_permutations, bool) or not isinstance(max_order_permutations, int):
        raise TypeError("max_order_permutations must be an integer")
    if max_order_permutations < 0:
        raise ValueError("max_order_permutations must be nonnegative")
    if symbol_key is not None and not callable(symbol_key):
        raise TypeError("symbol_key must be callable")
    states = tuple(machine.states())
    state_set = set(states)
    if not (machine.initial_states | machine.accepting_states) <= state_set:
        raise WheelerError("initial and accepting states must belong to the graph")
    deterministic_edges: dict[tuple[Hashable, Any], Hashable] = {}
    if isinstance(machine, DFA) and len(machine.initial_states) > 1:
        raise WheelerError("a DFA cannot have multiple initial states")
    for edge in machine.transitions():
        symbol = edge.data.get(ATTR_SYMBOL)
        if symbol is EPSILON or symbol is None:
            raise WheelerError("every transition must have a non-epsilon symbol")
        if symbol not in machine.input_alphabet:
            raise WheelerError(f"transition symbol {symbol!r} is not in the alphabet")
        if isinstance(machine, DFA):
            edge_key = (edge.source, symbol)
            if edge_key in deterministic_edges and deterministic_edges[edge_key] != edge.target:
                raise WheelerError("DFA has nondeterministic transitions")
            deterministic_edges[edge_key] = edge.target
    key = repr if symbol_key is None else symbol_key
    try:
        keys = {symbol: key(symbol) for symbol in machine.input_alphabet}
        sorted_symbols = sorted(keys, key=keys.__getitem__)
        if any(not (keys[a] < keys[b]) for a, b in zip(sorted_symbols, sorted_symbols[1:], strict=False)):
            raise WheelerError("symbol_key must induce a strict total order on distinct symbols")
        graph = labeled_graph(machine, symbol_key=keys.__getitem__)
    except TypeError as exc:
        raise WheelerError("symbol_key values must be mutually comparable") from exc
    symbol_rank = graph.symbol_rank()

    def valid(candidate: tuple[Hashable, ...]) -> bool:
        if len(candidate) != len(states) or set(candidate) != state_set:
            return False
        rank = {state: i for i, state in enumerate(candidate)}
        # The paper has one initial state, which is required to be least.
        # For multiple initials there is no distinguished least start.
        if len(machine.initial_states) == 1 and candidate and candidate[0] not in machine.initial_states:
            return False
        for u, a, v in graph.edges:
            for x, b, y in graph.edges:
                if rank[v] < rank[y] and (symbol_rank[a] > symbol_rank[b] or (a == b and rank[u] > rank[x])):
                    return False
        return True

    if order is not None:
        candidate = tuple(order.states if isinstance(order, WheelerOrder) else order)
        if isinstance(order, WheelerOrder) and order.rank != {s: i for i, s in enumerate(candidate)}:
            raise WheelerError("WheelerOrder rank does not match its states")
        if not valid(candidate):
            raise WheelerError("order is not a permutation satisfying the Wheeler axioms")
        return graph, candidate

    # The existing search is fast on many standard Wheeler graphs but is more
    # restrictive than the paper.  Never treat its failure as a disproof.
    try:
        witness = wheeler_order_of_graph(graph, max_tie_permutations=max_order_permutations)
    except WheelerError:
        witness = None
    if witness is not None and valid(witness.states):
        return graph, witness.states

    if len(machine.initial_states) == 1:
        start = next(iter(machine.initial_states))
        prefix = (start,)
        rest = tuple(state for state in states if state != start)
    else:
        prefix, rest = (), states
    total = math.factorial(len(rest))
    for permutation in itertools.islice(itertools.permutations(rest), max_order_permutations):
        candidate = prefix + permutation
        if valid(candidate):
            return graph, candidate
    if total > max_order_permutations:
        raise WheelerError("order search limit exceeded; supply a Wheeler order")
    raise WheelerError("automaton does not admit a Wheeler order")


def wheeler_bisimulation(
    machine: NFA | DFA,
    *,
    order: WheelerOrder | Sequence[Hashable] | None = None,
    symbol_key: Callable[[Any], Any] | None = None,
    max_order_permutations: int = 20_000,
) -> tuple[tuple[Hashable, ...], ...]:
    """Return the coarsest convex forward-bisimulation partition, in order.

    For a paper-style NFA (one least initial state, all states reachable and
    co-reachable) this is its maximum Wheeler autobisimulation, represented
    by its ordered equivalence classes.
    A fixed order matters: different witnesses can produce different results.
    The start is not a state color in the paper; it may merge with other
    states. Multiple or no initial states are a language-preserving extension,
    not a claim about the paper's single-start theorem. Unreachable and
    non-co-reachable states are retained as an extension. Epsilon and missing-label
    edges are rejected. ``symbol_key`` must induce a strict total alphabet order.

    For the paper's reachable, co-reachable, single-start inputs, implements
    Algorithm 1 and Lemmas 24–25 of :cite:`Cotumaccio2026Bisimulations`:
    seed boundaries by finality and outgoing label sets, then propagate each
    boundary using extremal labeled incoming edges. Other inputs use stable
    convex refinement: the boundary algorithm assumes reachability. With a
    supplied order, expected time is O(m² + k log k + n+m) on paper inputs,
    and O(m² + k log k + n(n+m)) otherwise; space O(n+m+k), for n states,
    m edges and k symbols. The O(m²) term is order validation. Without an
    order, search may be factorial and is bounded; a limit error means
    undecided, not non-Wheeler.
    """
    graph, states = _prepare(machine, order, symbol_key, max_order_permutations)
    n = len(states)
    successors: dict[Hashable, set[Hashable]] = {s: set() for s in states}
    predecessors: dict[Hashable, set[Hashable]] = {s: set() for s in states}
    for source, _, target in graph.edges:
        successors[source].add(target)
        predecessors[target].add(source)

    def closure(seeds: frozenset[Hashable], adjacency: dict[Hashable, set[Hashable]]) -> set[Hashable]:
        reached = set(seeds)
        stack = list(seeds)
        while stack:
            for nxt in adjacency[stack.pop()] - reached:
                reached.add(nxt)
                stack.append(nxt)
        return reached

    paper_input = (
        len(machine.initial_states) == 1
        and len(closure(machine.initial_states, successors)) == n
        and len(closure(machine.accepting_states, predecessors)) == n
    )
    if not paper_input:
        # Greatest stable convex refinement; needed when the paper's trim
        # assumption does not hold (in particular, gaps without incoming edges).
        blocks: list[list[Hashable]] = []
        for state in states:
            if not blocks or ((blocks[-1][-1] in machine.accepting_states) != (state in machine.accepting_states)):
                blocks.append([state])
            else:
                blocks[-1].append(state)
        while True:
            block_of = {state: i for i, block in enumerate(blocks) for state in block}
            signatures: dict[Hashable, set[tuple[Any, int]]] = {state: set() for state in states}
            for source, symbol, target in graph.edges:
                signatures[source].add((symbol, block_of[target]))
            refined: list[list[Hashable]] = []
            for block in blocks:
                previous: set[tuple[Any, int]] | None = None
                for state in block:
                    signature = signatures[state]
                    if previous is None or signature != previous:
                        refined.append([state])
                    else:
                        refined[-1].append(state)
                    previous = signature
            if len(refined) == len(blocks):
                return tuple(tuple(block) for block in refined)
            blocks = refined

    rank = {state: i for i, state in enumerate(states)}
    labels = graph.symbol_rank()
    outgoing: list[set[Any]] = [set() for _ in states]
    incoming_min: list[tuple[int, int] | None] = [None] * n
    incoming_max: list[tuple[int, int] | None] = [None] * n
    for source, symbol, target in graph.edges:
        u, v = rank[source], rank[target]
        outgoing[u].add(symbol)
        pair = (labels[symbol], u)
        least, greatest = incoming_min[v], incoming_max[v]
        if least is None or pair < least:
            incoming_min[v] = pair
        if greatest is None or pair > greatest:
            incoming_max[v] = pair

    boundary = [False] * n
    queue: deque[int] = deque()

    def mark(i: int) -> None:
        if 0 < i < n and not boundary[i]:
            boundary[i] = True
            queue.append(i)

    for i in range(1, n):
        if (states[i - 1] in machine.accepting_states) != (states[i] in machine.accepting_states):
            mark(i)
        if outgoing[i - 1] != outgoing[i]:
            mark(i)
    while queue:
        i = queue.popleft()
        least, greatest = incoming_min[i], incoming_max[i - 1]
        if least is not None:
            mark(least[1])
        if greatest is not None:
            mark(greatest[1] + 1)

    blocks: list[list[Hashable]] = []
    for i, state in enumerate(states):
        if i == 0 or boundary[i]:
            blocks.append([])
        blocks[-1].append(state)
    return tuple(tuple(block) for block in blocks)


def minimize_wheeler_bisimulation(
    machine: NFA | DFA,
    *,
    order: WheelerOrder | Sequence[Hashable] | None = None,
    symbol_key: Callable[[Any], Any] | None = None,
    max_order_permutations: int = 20_000,
) -> NFA | DFA:
    """Return the bisimulation quotient, using each block's first state as ID.

    The output keeps the input's NFA/DFA type, alphabet and mapped initial and
    accepting sets. Parallel duplicate edges are collapsed; other transition
    and graph attributes are not copied. This is not minimum-NFA language
    minimization and can differ from ``minimize_wheeler`` on partial DFAs.
    """
    blocks = wheeler_bisimulation(
        machine, order=order, symbol_key=symbol_key, max_order_permutations=max_order_permutations
    )
    representative = {state: block[0] for block in blocks for state in block}
    cls = DFA if isinstance(machine, DFA) else NFA
    result = cls(
        input_alphabet=frozenset(machine.input_alphabet),
        initial_states=frozenset(representative[s] for s in machine.initial_states),
        accepting_states=frozenset(representative[s] for s in machine.accepting_states),
    )
    for block in blocks:
        result.graph.add_state(block[0])
    seen: set[tuple[Hashable, Any, Hashable]] = set()
    for transition in machine.transitions():
        edge = (representative[transition.source], transition.data[ATTR_SYMBOL], representative[transition.target])
        if edge not in seen:
            seen.add(edge)
            result.add_transition(edge[0], edge[2], edge[1])
    return result
