"""Build mixed-state presentations via belief-state enumeration."""

from __future__ import annotations

import bisect
import time
from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np

from sofic.exceptions import MixedStateDeadlineError, MixedStateExplosionError
from sofic.generators.base import HiddenMarkovModel
from sofic.generators.matrices import start_vector, symbol_matrices
from sofic.generators.mealy import MealyHMM
from sofic.generators.mixed_state import (
    MixedState,
    MixedStatePresentation,
    is_pure_mixed_state,
)
from sofic.generators.prob import (
    PROBS_EQUAL_ATOL,
    PROBS_EQUAL_RTOL,
    as_prob,
    is_positive_mass,
    is_symbolic,
    matvec,
    simplify_prob,
    sum_probs,
)
from sofic.graph import ATTR_EMISSION, ATTR_PROB, TransitionGraph

# Covers the numeric tolerance of :func:`~sofic.generators.prob.probs_equal`
# (``PROBS_EQUAL_ATOL``, ``PROBS_EQUAL_RTOL``) on the projected belief key.
_NUMERIC_WINDOW = 1e-9


def _check_build_deadline(deadline: float | None, what: str) -> None:
    """Raise :class:`~sofic.exceptions.MixedStateDeadlineError` once ``deadline`` (a :func:`time.monotonic` value)
    has passed."""
    if deadline is not None and time.monotonic() > deadline:
        raise MixedStateDeadlineError(f"{what} reached its deadline")


def _terminal_recurrent_states(graph: TransitionGraph) -> frozenset[Any]:
    return graph.terminal_recurrent_states()


def _resolve_initial_belief(
    hmm: HiddenMarkovModel,
    basis: tuple[Hashable, ...],
    initial_mixed_state: MixedState | Mapping[Hashable, Any] | Sequence[Any] | None,
) -> MixedState:
    if initial_mixed_state is None:
        vector = hmm.stationary_distribution()
    elif isinstance(initial_mixed_state, MixedState):
        vector = initial_mixed_state.as_array()
    else:
        vector = start_vector(hmm, initial_mixed_state)

    if len(np.asarray(vector).ravel()) != len(basis):
        raise ValueError(f"initial belief has length {len(np.asarray(vector).ravel())}, expected {len(basis)}")
    mixed = MixedState.from_vector(vector)
    if mixed is None:
        raise ValueError("initial mixed state has zero total mass")
    return mixed


def build_mixed_state_presentation(
    hmm: HiddenMarkovModel,
    *,
    initial_mixed_state: MixedState | Mapping[Hashable, Any] | Sequence[Any] | None = None,
    max_states: int = 10_000,
    deadline: float | None = None,
) -> MixedStatePresentation:
    """Enumerate the mixed-state presentation of ``hmm``.

    States are reachable belief distributions over the source presentation's hidden
    states, updated by Bayes' rule on emitted symbols.  The construction follows
    Ellison, Mahoney & Crutchfield (J. Stat. Phys. 2009), Sec. VIII.2.

    Any Mealy-style HMM (joint edge emissions) is accepted; unifilarity is not required.
    Probabilities may be floats or exact sympy expressions.

    Parameters
    ----------
    max_states
        Safety cap on enumerated beliefs (symbolic machines can otherwise grow
        without bound when successor beliefs fail to identify).
    deadline
        A :func:`time.monotonic` value, checked before each belief is expanded; past it the
        enumeration stops with :class:`~sofic.exceptions.MixedStateDeadlineError`, a
        :class:`~sofic.exceptions.MixedStateExplosionError`.
    """
    if isinstance(hmm, MixedStatePresentation):
        raise TypeError("cannot build a mixed-state presentation from another mixed-state presentation")
    if not isinstance(hmm, MealyHMM):
        raise TypeError(f"mixed-state presentation requires a MealyHMM, not {type(hmm)!r}")

    constraints = getattr(hmm, "symbol_constraints", None)

    idx = hmm.reindex()
    basis = idx.states
    joint = symbol_matrices(hmm)
    symbols = tuple(sorted(joint, key=str))
    eta0 = _resolve_initial_belief(hmm, basis, initial_mixed_state)

    graph = TransitionGraph()
    discovered: dict[MixedState, MixedState] = {}
    unique: list[MixedState] = []
    symbolic_unique: list[MixedState] = []
    # Numeric beliefs sorted by key, with their rows in numeric_beliefs (in discovery order).
    numeric_keys: list[float] = []
    numeric_unique: list[MixedState] = []
    numeric_rows: list[int] = []
    numeric_beliefs = np.empty((16, len(basis)))
    # Index numeric beliefs by a projection onto fixed positive weights summing to one. Beliefs equal
    # coordinatewise to within _NUMERIC_WINDOW project to within it too, and unlike a single
    # coordinate the projection rarely ties, so a lookup scans few candidates.
    weights = np.array([0.5 + (index * 0.6180339887498949) % 1.0 for index in range(len(basis))])
    weights = weights / weights.sum()

    queue: deque[MixedState] = deque()

    def find_numeric(vector: np.ndarray, lead: float) -> MixedState | None:
        """The first known numeric belief in key order equal to ``vector`` under :func:`probs_equal`."""
        window = _NUMERIC_WINDOW * (1.0 + abs(lead))
        low = bisect.bisect_left(numeric_keys, lead - window)
        high = bisect.bisect_right(numeric_keys, lead + window)
        if low == high:
            return None
        rows = numeric_beliefs[numeric_rows[low:high]]
        close = np.abs(rows - vector) <= PROBS_EQUAL_ATOL + PROBS_EQUAL_RTOL * np.abs(vector)
        hits = np.flatnonzero(close.all(axis=1))
        return numeric_unique[low + int(hits[0])] if hits.size else None

    def add(state: MixedState, numeric: tuple[np.ndarray, float] | None) -> MixedState:
        """Record a new belief; ``numeric`` is its vector and key, or ``None`` for a symbolic belief."""
        nonlocal numeric_beliefs
        if len(unique) >= max_states:
            raise MixedStateExplosionError(
                f"mixed-state presentation exceeded max_states={max_states}; the reachable belief set may be infinite"
            )
        discovered[state] = state
        unique.append(state)
        if numeric is None:
            symbolic_unique.append(state)
        else:
            vector, lead = numeric
            row = len(numeric_unique)
            if row == len(numeric_beliefs):
                numeric_beliefs = np.concatenate([numeric_beliefs, np.empty_like(numeric_beliefs)])
            numeric_beliefs[row] = vector
            position = bisect.bisect_right(numeric_keys, lead)
            numeric_keys.insert(position, lead)
            numeric_unique.insert(position, state)
            numeric_rows.insert(position, row)
        graph.add_state(state)
        queue.append(state)
        return state

    def register(state: MixedState) -> MixedState:
        existing = discovered.get(state)
        if existing is not None:
            return existing
        numeric = None
        if any(is_symbolic(b) for b in state.belief):
            match = next((known for known in unique if _beliefs_equal(known, state, constraints=constraints)), None)
        else:
            vector = np.asarray(state.belief, dtype=float)
            numeric = (vector, float(weights @ vector))
            match = find_numeric(*numeric)
            if match is None:
                match = next(
                    (known for known in symbolic_unique if _beliefs_equal(known, state, constraints=constraints)),
                    None,
                )
        if match is None:
            return add(state, numeric)
        discovered[state] = match
        return match

    register(eta0)

    while queue:
        if deadline is not None and time.monotonic() > deadline:
            raise MixedStateDeadlineError(
                f"mixed-state presentation reached its deadline with {len(unique)} beliefs and {len(queue)} unexpanded"
            )
        eta = queue.popleft()
        row = eta.as_array()
        for symbol in symbols:
            matrix = joint[symbol]
            mass = matvec(row, matrix)
            probability = simplify_prob(sum_probs(mass.tolist()))
            if not is_positive_mass(probability):
                continue
            successor = MixedState.from_vector(mass)
            if successor is None:
                continue
            successor = register(successor)
            graph.add_transition(
                eta,
                successor,
                **{ATTR_PROB: as_prob(probability), ATTR_EMISSION: symbol},
            )

    pure_states = frozenset(state for state in discovered.values() if is_pure_mixed_state(state))
    unique_states = frozenset(discovered.values())
    recurrent_states = _terminal_recurrent_states(graph) & unique_states
    if not recurrent_states:
        recurrent_states = _terminal_recurrent_states(graph)
    reachable = frozenset(discovered.values())
    transient_states = reachable - recurrent_states

    return MixedStatePresentation(
        graph=graph,
        basis_states=basis,
        initial_mixed_state=eta0,
        pure_states=pure_states,
        recurrent_states=frozenset(recurrent_states),
        transient_states=frozenset(transient_states),
        initial_distribution={eta0: as_prob(1)},
        observation_alphabet=hmm.observation_alphabet,
        symbol_constraints=constraints,
    )


def _beliefs_equal(left: MixedState, right: MixedState, *, constraints: Any = None) -> bool:
    from sofic.generators.prob import probs_equal

    if len(left.belief) != len(right.belief):
        return False
    return all(probs_equal(a, b, constraints=constraints) for a, b in zip(left.belief, right.belief, strict=True))
