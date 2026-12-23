"""Construct the minimum Wheeler DFA of a DFA's language.

This implements Algorithm 1 of :cite:`Becker2026Wheeler` using explicit
lists and transition dictionaries rather than the paper's dynamic indexes.
It does not have the paper's output-sensitive running-time guarantee.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from itertools import islice
from typing import Any

from sofic.automata.dfa import DFA
from sofic.automata.wheeler import LabeledGraph, WheelerOrder
from sofic.graph import ATTR_SYMBOL, EPSILON


class WheelerConstructionLimitError(RuntimeError):
    """A construction budget was exhausted; existence remains undecided."""


def minimum_wheeler_dfa(
    dfa: DFA,
    *,
    symbol_key: Callable[[Any], Any] | None = None,
    max_input_states: int = 1000,
    max_input_transitions: int = 10000,
    max_states: int = 5000,
    max_transitions: int = 20000,
    max_steps: int = 100000,
    return_order: bool = False,
) -> DFA | tuple[DFA, WheelerOrder]:
    """Return the minimum source-initial partial Wheeler DFA of the language.

    Minimum is among Wheeler DFAs whose unique initial state has no incoming
    edges, as in the paper. The repository's general graph Wheeler predicate
    does not impose that condition: for example, a one-state accepting unary
    loop is Wheeler as a graph, but this constructor returns a source and a
    separate loop state for the same language.

    Symbols are ordered by ``symbol_key`` (``repr`` by default); distinct
    symbols must have distinct, mutually comparable keys. Output states are
    integers. With ``return_order=True``, return ``(dfa, WheelerOrder)``;
    the witness is validated directly without searching for an order. Dead
    and unreachable input states are discarded. An empty
    language returns a single nonaccepting source. The input may have no
    initial state, but must otherwise be deterministic and epsilon-free.

    Budgets bound input size, intermediate states, intermediate transitions
    (including queued transitions), and queue iterations. Exceeding one raises
    :class:`WheelerConstructionLimitError`, not a nonexistence conclusion.
    Non-Wheeler languages need not terminate without these bounds; no separate
    language-level Wheelerness decision procedure is implemented. Ordinary
    scans, sorting and refinement make this implementation slower than the
    output-sensitive algorithm in the paper.
    """
    if not isinstance(dfa, DFA):
        raise TypeError("minimum_wheeler_dfa requires a DFA")
    for name, value in (
        ("max_input_states", max_input_states),
        ("max_input_transitions", max_input_transitions),
        ("max_states", max_states),
        ("max_transitions", max_transitions),
        ("max_steps", max_steps),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    states = list(islice(dfa.states(), max_input_states + 1))
    if len(states) > max_input_states:
        raise WheelerConstructionLimitError("max_input_states exceeded; existence undecided")
    transitions = list(islice(dfa.transitions(), max_input_transitions + 1))
    if len(transitions) > max_input_transitions:
        raise WheelerConstructionLimitError("max_input_transitions exceeded; existence undecided")
    if len(dfa.initial_states) > 1:
        raise ValueError("DFA must have at most one initial state")
    if not (dfa.initial_states | dfa.accepting_states) <= set(states):
        raise ValueError("initial and accepting states must belong to the DFA")
    symbols = set(dfa.input_alphabet)
    delta: dict[tuple[Any, Any], Any] = {}
    reverse: dict[Any, set[Any]] = {s: set() for s in states}
    for edge in transitions:
        a = edge.data.get(ATTR_SYMBOL)
        if a is None or a is EPSILON:
            raise ValueError("transitions must have non-epsilon symbols")
        symbols.add(a)
        key = (edge.source, a)
        if key in delta and delta[key] != edge.target:
            raise ValueError("input is not deterministic")
        delta[key] = edge.target
        reverse[edge.target].add(edge.source)
    if None in symbols or EPSILON in symbols:
        raise ValueError("alphabet must contain only non-epsilon symbols")
    key_fn = repr if symbol_key is None else symbol_key
    try:
        alphabet = sorted(symbols, key=key_fn)
        keys = [key_fn(a) for a in alphabet]
        if any(not keys[i] < keys[i + 1] for i in range(len(keys) - 1)):
            raise ValueError("symbol_key must induce a strict total order on distinct symbols")
    except TypeError as exc:
        raise ValueError("symbol_key values must be mutually comparable") from exc
    ranks = {a: i for i, a in enumerate(alphabet)}

    def empty() -> DFA | tuple[DFA, WheelerOrder]:
        result = DFA(input_alphabet=frozenset(symbols), initial_states=frozenset({0}))
        result.graph.add_state(0)
        witness = WheelerOrder.from_sequence((0,))
        return (result, witness) if return_order else result

    if not dfa.initial_states:
        return empty()
    start = next(iter(dfa.initial_states))
    live = set(dfa.accepting_states)
    queue = deque(live)
    while queue:
        for prev in reverse[queue.popleft()]:
            if prev not in live:
                live.add(prev)
                queue.append(prev)
    if start not in live:
        return empty()
    outgoing: dict[Any, list[tuple[Any, Any]]] = {s: [] for s in live}
    for (s, a), t in delta.items():
        if s in live and t in live:
            outgoing[s].append((a, t))
    for edges in outgoing.values():
        edges.sort(key=lambda edge: ranks[edge[0]])
    reachable = [start]
    seen = {start}
    for s in reachable:
        for _, t in outgoing[s]:
            if t not in seen:
                seen.add(t)
                reachable.append(t)

    # Minimize the trimmed partial DFA by repeated right-language refinement.
    block = {s: int(s in dfa.accepting_states) for s in reachable}
    while True:
        ids: dict[tuple[Any, ...], int] = {}
        refined = {}
        for s in reachable:
            signature = (block[s], tuple((ranks[a], block[t]) for a, t in outgoing[s]))
            refined[s] = ids.setdefault(signature, len(ids))
        if len(set(refined.values())) == len(set(block.values())):
            block = refined
            break
        block = refined
    origin = block[start]
    accepting = {block[s] for s in reachable if s in dfa.accepting_states}
    base: dict[int, dict[Any, int]] = {b: {} for b in block.values()}
    for s in reachable:
        base[block[s]] = {a: block[t] for a, t in outgoing[s]}

    # Sorted spanning tree: keep reversed path labels as rank tuples.
    words: dict[int, tuple[int, ...]] = {origin: ()}
    tree: dict[tuple[int, Any], int] = {}
    visit = [origin]
    for s in visit:
        for a, t in base[s].items():
            if t not in words:
                words[t] = (ranks[a],) + words[s]
                tree[s, a] = t
                visit.append(t)
    order = sorted(visit, key=words.__getitem__)
    classes = {s: s for s in visit}
    built = dict(tree)
    pending = {(s, a): t for s in visit for a, t in base[s].items() if (s, a) not in tree}
    todo = deque(pending)
    next_id = max(visit) + 1

    def guard() -> None:
        if len(order) > max_states:
            raise WheelerConstructionLimitError("max_states exceeded; existence undecided")
        if len(built) + len(pending) > max_transitions:
            raise WheelerConstructionLimitError("max_transitions exceeded; existence undecided")

    guard()

    def copy_state(q: int, index: int, direct: bool) -> int:
        nonlocal next_id
        new = next_id
        next_id += 1
        order.insert(index, new)
        classes[new] = classes[q]
        if q in accepting:
            accepting.add(new)
        # The currently processed edge remains pending until insertion; this
        # matters when a state is copied while processing its own self-loop.
        for (s, a), t in list(pending.items()):
            if s == q:
                pending[new, a] = t
                todo.append((new, a))
        for (s, a), t in list(built.items()):
            if s == q:
                if direct:
                    built[new, a] = t
                else:
                    pending[new, a] = t
                    todo.append((new, a))
        guard()
        return new

    steps = 0
    while todo:
        steps += 1
        if steps > max_steps:
            raise WheelerConstructionLimitError("max_steps exceeded; existence undecided")
        u, a = todo.popleft()
        v = pending[u, a]
        pos = {s: i for i, s in enumerate(order)}
        previous = next((built[x, a] for x in reversed(order[: pos[u]]) if (x, a) in built), None)
        following = next((built[x, a] for x in order[pos[u] + 1 :] if (x, a) in built), None)
        target = next((x for x in (previous, following) if x is not None and classes[x] == classes[v]), None)
        if target is None:
            if previous is not None and previous == following:
                split = copy_state(previous, pos[previous] + 1, True)
                pos = {s: i for i, s in enumerate(order)}
                for (s, c), t in list(built.items()):
                    if c == a and t == previous and pos[s] > pos[u]:
                        built[s, c] = split
            incoming = {t: c for (_, c), t in built.items()}
            # Initial source has the special label smaller than every symbol.
            lower = [i for i, s in enumerate(order) if s not in incoming or ranks[incoming[s]] < ranks[a]]
            index = max(lower, default=-1) + 1
            if previous is not None:
                index = max(index, order.index(previous) + 1)
            target = copy_state(v, index, False)
        del pending[u, a]
        built[u, a] = target
        guard()

    result = DFA(
        input_alphabet=frozenset(symbols), initial_states=frozenset({origin}), accepting_states=frozenset(accepting)
    )
    for state in order:
        result.graph.add_state(state)
    for (s, a), t in built.items():
        result.graph.add_transition(s, t, **{ATTR_SYMBOL: a})
    witness = WheelerOrder.from_sequence(order)
    witness.validate(LabeledGraph(tuple(order), tuple(alphabet), tuple((s, a, t) for (s, a), t in built.items())))
    return (result, witness) if return_order else result
