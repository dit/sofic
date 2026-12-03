"""Epsilon machine construction via causal-state merging.

For a unifilar finite predictive model, merge probabilistically equivalent
states by Hopcroft-style partition refinement on ``(symbol, probability,
successor_block)`` labels (Loomis & Crutchfield, arXiv:1808.08639, Cor. 1).
Non-unifilar inputs are first converted to a unifilar mixed-state presentation
(Ellison, Mahoney & Crutchfield, J. Stat. Phys. 2009).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sofic.exceptions import MixedStateDeadlineError, MixedStateExplosionError, StochasticValidationError
from sofic.generators.base import HiddenMarkovModel
from sofic.generators.epsilon_machine import EpsilonMachine
from sofic.generators.mealy import MealyHMM
from sofic.generators.mixed_state import MixedState, MixedStatePresentation
from sofic.generators.mixed_state_construction import _check_build_deadline
from sofic.generators.prob import (
    array_sum,
    as_prob,
    canonical_prob_key,
    has_symbolic,
    is_positive_mass,
    is_zero,
    probs_equal,
    simplify_prob,
    sum_probs,
)
from sofic.graph import ATTR_EMISSION, ATTR_PROB, TransitionGraph
from sofic.states import sequential_labels

TransitionSignature = tuple[tuple[Any, int, Any], ...]

_SUPPORT_ATOL = 1e-8
_LIMIT_VERIFY_ATOL = 1e-9


def build_epsilon_machine(
    hmm: HiddenMarkovModel, *, max_states: int = 10_000, deadline: float | None = None
) -> EpsilonMachine:
    """The ε-machine of ``hmm``'s process; past ``deadline`` (a :func:`time.monotonic` value) every step stops with
    :class:`~sofic.exceptions.MixedStateDeadlineError`."""
    hmm = hmm.to_mealy()
    try:
        presentation = _unifilar_presentation(hmm, max_states=max_states, deadline=deadline)
    except MixedStateDeadlineError:
        raise
    except MixedStateExplosionError:
        limit = _limit_machine(hmm, _filtered_belief(hmm), max_states=max(64, max_states // 10), deadline=deadline)
        if limit is None:
            raise
        return limit
    machine = _minimize(presentation, constraints=getattr(hmm, "symbol_constraints", None), deadline=deadline)
    _check_build_deadline(deadline, "ε-machine construction")
    seed = _boundary_belief(presentation)
    if seed is None:
        return machine
    limit = _limit_machine(hmm, seed, max_states=len(list(presentation.states())) - 1, deadline=deadline)
    if limit is None or len(list(limit.states())) >= len(list(machine.states())):
        return machine
    return limit


def _minimize(presentation: MealyHMM, *, constraints: Any = None, deadline: float | None = None) -> EpsilonMachine:
    _check_build_deadline(deadline, "ε-machine minimization")
    stationary = presentation.stationary_distribution()
    if is_zero(array_sum(stationary)):
        raise StochasticValidationError("generator must have a stationary distribution")

    constraints = getattr(presentation, "symbol_constraints", None) or constraints
    partitions = _refine_probabilistic_partitions(presentation, constraints=constraints, deadline=deadline)
    return _quotient_machine(presentation, partitions, stationary, constraints=constraints)


def _boundary_belief(presentation: MealyHMM) -> np.ndarray | None:
    """The heaviest recurrent belief, if the recurrent beliefs sit within round-off of the simplex boundary.

    When no finite word reveals the hidden state (e.g. the phase of a period-2 process), beliefs
    converge to the causal states without reaching them. Rounding then closes the mixed-state
    presentation on a reflecting boundary: a large recurrent class of beliefs with positive entries
    below ``_SUPPORT_ATOL``, carrying geometrically decaying mass. Returns ``None`` for any other
    presentation.
    """
    states = [state for state in presentation.states() if isinstance(state, MixedState)]
    if not states or any(state.is_symbolic() for state in states):
        return None
    beliefs = np.array([state.as_array() for state in states])
    if not ((beliefs > 0.0) & (beliefs < _SUPPORT_ATOL)).any():
        return None
    stationary = np.asarray(presentation.stationary_distribution(), dtype=float)
    mass = dict(zip(presentation.reindex().states, stationary, strict=True))
    return max(states, key=lambda state: mass[state]).as_array()


def _filtered_belief(hmm: MealyHMM, *, length: int = 4096) -> np.ndarray | None:
    """Belief over ``hmm``'s states after Bayes-filtering a sampled word of ``length`` symbols."""
    from sofic.generators.matrices import symbol_matrices

    if has_symbolic(hmm.stationary_distribution().ravel()):
        return None
    matrices = {symbol: np.asarray(matrix, dtype=float) for symbol, matrix in symbol_matrices(hmm).items()}
    symbols, _ = hmm.sample(length, rng=np.random.default_rng(0))
    belief = np.asarray(hmm.stationary_distribution(), dtype=float)
    for symbol in symbols:
        belief = belief @ matrices[symbol]
        belief /= belief.sum()
    return belief


def _limit_machine(
    hmm: MealyHMM, seed: np.ndarray | None, *, max_states: int, deadline: float | None = None
) -> EpsilonMachine | None:
    """The ε-machine generated from a limit belief, if it is finite and generates ``hmm``'s process.

    ``seed`` approximates a causal state of a process that synchronizes only asymptotically; entries
    below ``_SUPPORT_ATOL`` are set to zero, and the mixed-state presentation it generates under exact
    Bayes updates (at most ``max_states`` beliefs) is minimized. The result is accepted only if it
    generates the same process as ``hmm``
    (:func:`~sofic.generators.minimal_generative_model._equivalence_error`): a finite unifilar
    presentation of the process minimizes to its ε-machine.
    """
    if seed is None:
        return None
    seed = np.where(seed < _SUPPORT_ATOL, 0.0, seed)
    from sofic.generators.minimal_generative_model import _equivalence_error
    from sofic.generators.mixed_state_construction import build_mixed_state_presentation

    try:
        limit = build_mixed_state_presentation(
            hmm, initial_mixed_state=MixedState.from_vector(seed), max_states=max(1, max_states), deadline=deadline
        )
    except MixedStateDeadlineError:
        raise
    except MixedStateExplosionError:
        return None
    candidate = _minimize(_unifilar_presentation(limit, deadline=deadline), deadline=deadline)
    _check_build_deadline(deadline, "ε-machine construction")
    if _equivalence_error(candidate, hmm) > _LIMIT_VERIFY_ATOL:
        return None
    return candidate


def _unifilar_presentation(hmm: MealyHMM, *, max_states: int = 10_000, deadline: float | None = None) -> MealyHMM:
    """Return a row-unifilar presentation generating the same process."""
    if not hmm.is_unifilar():
        hmm = hmm.mixed_state_presentation(max_states=max_states, deadline=deadline)
    if isinstance(hmm, MixedStatePresentation) and hmm.recurrent_states:
        _check_build_deadline(deadline, "mixed-state presentation")
        return hmm.to_recurrent()
    return hmm


def _refine_probabilistic_partitions(
    hmm: MealyHMM,
    *,
    constraints: Any = None,
    deadline: float | None = None,
) -> list[set[Any]]:
    """Hopcroft-style refinement on probabilistic transition signatures."""
    partitions: list[set[Any]] = [set(hmm.states())]
    changed = True
    while changed:
        changed = False
        state_to_block = _state_to_block_index(partitions)
        new_partitions: list[set[Any]] = []
        for block in partitions:
            _check_build_deadline(deadline, "ε-machine minimization")
            subblocks = _split_block(hmm, block, state_to_block, constraints=constraints)
            if len(subblocks) > 1:
                changed = True
            new_partitions.extend(subblocks)
        partitions = new_partitions
    return partitions


def _state_to_block_index(partitions: list[set[Any]]) -> dict[Any, int]:
    mapping: dict[Any, int] = {}
    for index, block in enumerate(partitions):
        for state in block:
            mapping[state] = index
    return mapping


def _split_block(
    hmm: MealyHMM,
    block: set[Any],
    state_to_block: dict[Any, int],
    *,
    constraints: Any = None,
) -> list[set[Any]]:
    """Split a block when states disagree on labeled successor blocks.

    Numeric probabilities are compared within the tolerance the mixed-state
    construction uses to merge beliefs; float round-off from belief updates
    would otherwise split states with identical futures.
    """
    groups: list[tuple[TransitionSignature, set[Any]]] = []
    for state in block:  # block order, as before: the partition order fixes the quotient's state labels
        signature = _transition_signature(hmm, state, state_to_block, constraints=constraints)
        for representative, members in groups:
            if _signatures_match(representative, signature):
                members.add(state)
                break
        else:
            groups.append((signature, {state}))
    return [members for _, members in groups]


def _signatures_match(left: TransitionSignature, right: TransitionSignature) -> bool:
    if len(left) != len(right):
        return False
    for (symbol_a, block_a, prob_a), (symbol_b, block_b, prob_b) in zip(left, right, strict=True):
        if symbol_a != symbol_b or block_a != block_b:
            return False
        if isinstance(prob_a, float) and isinstance(prob_b, float):
            if not probs_equal(prob_a, prob_b):
                return False
        elif prob_a != prob_b:
            return False
    return True


def _transition_signature(
    hmm: MealyHMM,
    state: Any,
    state_to_block: dict[Any, int],
    *,
    constraints: Any = None,
) -> TransitionSignature:
    triples: list[tuple[Any, int, Any]] = []
    for transition in hmm.graph.out_transitions(state):
        emission = transition.data.get(ATTR_EMISSION)
        if emission is None:
            continue
        prob = as_prob(transition.data.get(ATTR_PROB, 0.0))
        triples.append(
            (
                emission,
                state_to_block[transition.target],
                canonical_prob_key(prob, constraints),
            )
        )
    return tuple(sorted(triples, key=lambda triple: (repr(triple[0]), triple[1])))


def _quotient_machine(
    hmm: MealyHMM,
    partitions: list[set[Any]],
    stationary: np.ndarray,
    *,
    constraints: Any = None,
) -> EpsilonMachine:
    state_map: dict[Any, int] = {}
    for index, block in enumerate(partitions):
        for state in block:
            state_map[state] = index

    graph = TransitionGraph()
    count = len(partitions)
    labels = sequential_labels(count)
    for label in labels:
        graph.add_state(label)
    label_for_index = {index: labels[index] for index in range(len(partitions))}

    for block_index, block in enumerate(partitions):
        representative = next(iter(block))
        source = label_for_index[block_index]
        for transition in hmm.graph.out_transitions(representative):
            emission = transition.data.get(ATTR_EMISSION)
            if emission is None:
                continue
            target = label_for_index[state_map[transition.target]]
            prob = as_prob(transition.data.get(ATTR_PROB, 0.0))
            graph.add_transition(
                source,
                target,
                **{ATTR_PROB: prob, ATTR_EMISSION: emission},
            )

    symbolic = stationary.dtype == object or has_symbolic(stationary.ravel())
    if symbolic:
        import sympy as sp

        initial = [sp.Integer(0)] * len(partitions)
        for state, mass in hmm.initial_distribution.items():
            initial[state_map[state]] = simplify_prob(as_prob(initial[state_map[state]]) + as_prob(mass))
        if is_zero(sum_probs(initial)):
            idx = hmm.reindex()
            for state, mass in zip(idx.states, stationary, strict=False):
                initial[state_map[state]] = simplify_prob(as_prob(initial[state_map[state]]) + as_prob(mass))
        total = sum_probs(initial)
        initial_dist = {
            label_for_index[i]: simplify_prob(as_prob(initial[i]) / total)
            for i in range(len(partitions))
            if is_positive_mass(initial[i])
        }
    else:
        initial = np.zeros(len(partitions), dtype=float)
        for state, mass in hmm.initial_distribution.items():
            initial[state_map[state]] += float(mass)
        if initial.sum() <= 0.0:
            idx = hmm.reindex()
            for state, mass in zip(idx.states, stationary, strict=False):
                initial[state_map[state]] += float(mass)
        initial /= initial.sum()
        initial_dist = {label_for_index[i]: float(initial[i]) for i in range(len(partitions)) if initial[i] > 0.0}

    eps = EpsilonMachine(
        graph=graph,
        initial_distribution=initial_dist,
        observation_alphabet=hmm.observation_alphabet,
        symbol_constraints=constraints,
    )
    eps.validate()
    return eps
