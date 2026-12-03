"""Tests for mixed-state presentation enumeration limits."""

from __future__ import annotations

import time

import pytest
from hypothesis import given, settings

from sofic.examples import golden_mean, sns
from sofic.exceptions import MixedStateExplosionError
from sofic.generators.epsilon_machine import EpsilonMachine
from sofic.generators.mixed_state_construction import build_mixed_state_presentation
from sofic.testing.strategies import mealy_hmms


def test_infinite_belief_set_hits_max_states_promptly():
    hmm = sns()
    start = time.perf_counter()
    with pytest.raises(MixedStateExplosionError, match="max_states=10000"):
        hmm.mixed_state_presentation()
    with pytest.raises(MixedStateExplosionError, match="max_states=10000"):
        EpsilonMachine.from_hmm(hmm)
    assert time.perf_counter() - start < 20.0


def test_max_states_counts_distinct_beliefs():
    with pytest.raises(MixedStateExplosionError, match="max_states=50"):
        build_mixed_state_presentation(sns(), max_states=50)
    assert len(list(build_mixed_state_presentation(golden_mean(), max_states=3).states())) == 3


def test_a_deadline_stops_the_enumeration_as_an_explosion():
    from sofic.exceptions import MixedStateDeadlineError

    past = time.monotonic() - 1.0
    with pytest.raises(MixedStateDeadlineError, match="deadline"):
        build_mixed_state_presentation(sns(), deadline=past)
    with pytest.raises(MixedStateExplosionError):
        EpsilonMachine.from_hmm(sns(), deadline=past)
    assert len(list(build_mixed_state_presentation(golden_mean(), deadline=time.monotonic() + 60.0).states())) == 3


def test_infinite_reverse_presentation_reaches_its_cap_quickly() -> None:
    """Regression: indexing beliefs by their first coordinate made every lookup scan all states when
    many beliefs share it, so this 4-state reverse inference ran for many minutes before its cap."""
    import numpy as np

    from sofic.examples.epsilon_machines import from_symbol_matrices
    from sofic.generators.bidirectional_construction import infer_reverse_epsilon_machine

    mats = {x: np.zeros((4, 4)) for x in (0, 1)}
    for x, i, j, p in (
        (0, 1, 2, 0.903832833130349),
        (0, 2, 3, 0.9529570928839382),
        (0, 3, 0, 0.0202046632250718),
        (1, 0, 1, 1.0),
        (1, 1, 0, 0.0961671668696509),
        (1, 2, 2, 0.0470429071160618),
        (1, 3, 1, 0.9797953367749282),
    ):
        mats[x][i, j] = p
    forward = from_symbol_matrices(tuple(range(4)), (0, 1), mats)
    start = time.monotonic()
    with pytest.raises(MixedStateExplosionError):
        infer_reverse_epsilon_machine(forward, max_states=5_000)
    assert time.monotonic() - start < 60


@settings(max_examples=40, deadline=None)
@given(mealy_hmms(max_states=3))
def test_mixed_states_are_distinct_and_closed_under_bayes_updates(hmm) -> None:
    import itertools

    import numpy as np

    from sofic.generators.prob import probs_equal

    try:
        msp = build_mixed_state_presentation(hmm, max_states=60)
    except MixedStateExplosionError:
        return
    states = list(msp.states())
    for left, right in itertools.combinations(states, 2):
        assert not all(probs_equal(a, b) for a, b in zip(left.belief, right.belief, strict=True))
    registered = set(states)
    for transition in msp.transitions():
        assert transition.target in registered
    vectors = np.array([np.asarray(state.belief, dtype=float) for state in states])
    np.testing.assert_allclose(vectors.sum(axis=1), 1.0)
