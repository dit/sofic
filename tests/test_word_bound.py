"""The sound bound on the word-probability deviation of two HMMs at every word length."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import sofic.generators.word_bound as word_bound_module
from sofic.examples import golden_mean
from sofic.generators.generative_search import generative_model
from sofic.generators.matrices import start_vector, symbol_matrices
from sofic.generators.mealy import MealyHMM
from sofic.generators.minimal_generative_model import _difference_automaton, _equivalence_error
from sofic.generators.word_bound import (
    _adjugate,
    _bases,
    _directions,
    _dyadic,
    _matrix,
    _projector,
    _singular_spans,
    _span_bound,
    _word_rows,
    word_bound,
)


def _hmm(initial, transitions, alphabet=("0", "1")):
    hmm = MealyHMM(observation_alphabet=frozenset(alphabet), initial_distribution=initial)
    for state in initial:
        hmm.graph.add_state(state)
    for source, target, symbol, p in transitions:
        hmm.add_transition(source, target, symbol, p)
    return hmm


def _l1(model, reference, n):
    """The sum over words of length ``n`` of ``|P_1(w) - P_2(w)|``."""
    start, blocks = _difference_automaton(model, reference)
    layer = [start]
    for _ in range(n):
        layer = [v @ M for v in layer for M in blocks.values()]
    return sum(abs(float(v.sum())) for v in layer)


def _coin():
    return _hmm({"c": 1.0}, [("c", "c", "0", 0.5), ("c", "c", "1", 0.5)])


def _echo(eta):
    # a fair coin that, with probability eta, repeats its last symbol once from a hidden state; every symbol
    # still has probability 1/2, and words of length 2 differ from the coin's by eta / 4
    pi_b = eta / (2 * (1 + eta))
    return _hmm(
        {"a": 1 / (1 + eta), "b0": pi_b, "b1": pi_b},
        [
            ("a", "a", "0", (1 - eta) / 2),
            ("a", "b0", "0", eta / 2),
            ("a", "a", "1", (1 - eta) / 2),
            ("a", "b1", "1", eta / 2),
            ("b0", "a", "0", 1.0),
            ("b1", "a", "1", 1.0),
        ],
    )


def _random_hmm(rng, k, symbols=("0", "1")):
    hmm = MealyHMM(
        initial_distribution=dict(enumerate(rng.dirichlet(np.ones(k)))), observation_alphabet=frozenset(symbols)
    )
    for w in range(k):
        hmm.graph.add_state(w)
    for w in range(k):
        mask = rng.random((len(symbols), k)) < 0.5
        mask[rng.integers(len(symbols)), rng.integers(k)] = True
        weights = np.where(mask, rng.random(mask.shape), 0.0)
        weights /= weights.sum()
        for (xi, v), p in np.ndenumerate(weights):
            if p > 0:
                hmm.add_transition(w, v, symbols[xi], float(p))
    return hmm


def _coupled_cone_point():
    """A 6-state generator from the coupled cone of a 3-state process, and the process's ε-machine. The words of a
    Tzeng basis agree to 1.1e-12, while a word of length 6 is off by 9.7e-9."""
    pi = (
        4.1865127436850657e-05,
        4.1865127436841475e-05,
        0.9920966998443109,
        0.0028518939004296045,
        0.004931652836983705,
        3.602316340200235e-05,
    )
    model = _hmm(
        dict(enumerate(pi)),
        [
            (0, 1, "0", 1.0),
            (1, 0, "0", 0.13721565283138676),
            (1, 3, "0", 0.8627843471686133),
            (2, 0, "0", 9.818926194829918e-08),
            (2, 2, "0", 0.014852755399208956),
            (2, 3, "0", 0.0022459962995205643),
            (2, 4, "0", 0.002096326836769526),
            (3, 4, "0", 1.0),
            (4, 2, "0", 0.8808659436118497),
            (4, 3, "0", 0.11913405638815032),
            (5, 0, "0", 1.0),
            (2, 2, "1", 0.980768513141955),
            (2, 5, "1", 3.631013328405049e-05),
        ],
    )
    machine = _hmm(
        {0: 0.9730532283616027, 1: 0.021686874159820298, 2: 0.005259897478577032},
        [
            (0, 1, "0", 0.019231486858733167),
            (1, 2, "0", 0.242538294814388),
            (2, 1, "0", 0.565336833626026),
            (0, 0, "1", 0.9807685131412668),
            (1, 0, "1", 0.7574617051856121),
            (2, 0, "1", 0.43466316637397406),
        ],
    )
    return model, machine


def _split(hmm, share):
    """The same process, with state 0 split into two copies that share its incoming mass."""
    mealy = hmm.to_mealy()
    mats = {x: np.asarray(M, float) for x, M in symbol_matrices(mealy).items()}
    start = np.asarray(start_vector(mealy, None), float)
    copies = {0: (("0a", share), ("0b", 1 - share))}
    initial = {name: start[i] * f for i in range(len(start)) for name, f in copies.get(i, ((i, 1.0),))}
    out = MealyHMM(observation_alphabet=frozenset(mats), initial_distribution=initial)
    for state in initial:
        out.graph.add_state(state)
    for x, M in mats.items():
        for (i, j), p in np.ndenumerate(M):
            if p > 0:
                for source, _ in copies.get(i, ((i, 1.0),)):
                    for target, f in copies.get(j, ((j, 1.0),)):
                        out.add_transition(source, target, x, p * f)
    return out


def _seeded_bound():
    """A bound that follows the order of the difference automaton's symbols: a split presentation of a ternary
    process, at the span its search keeps at rank tolerance 1e-9."""
    reference = _random_hmm(np.random.default_rng(5), 4, ("0", "1", "2"))
    return word_bound(_split(reference, 0.3), reference, rank_tols=(1e-9,), words=0, stride=1)(100)


def test_presentations_of_one_process_are_bounded_by_zero() -> None:
    g = golden_mean(0.5)
    split = _hmm(
        {"A1": 1 / 3, "A2": 1 / 3, "B": 1 / 3},
        [
            *((source, target, "0", 0.25) for source in ("A1", "A2") for target in ("A1", "A2")),
            ("A1", "B", "1", 0.5),
            ("A2", "B", "1", 0.5),
            ("B", "A1", "0", 0.5),
            ("B", "A2", "0", 0.5),
        ],
    )
    for model in (g, split):
        bound = word_bound(model, g)
        assert [bound(n) for n in (0, 1, 10, 1000)] == [0.0] * 4


def test_processes_that_differ_on_pairs() -> None:
    alternating = _hmm({"A": 0.5, "B": 0.5}, [("A", "B", "0", 1.0), ("B", "A", "1", 1.0)])
    bound = word_bound(_coin(), alternating)
    assert bound(2) >= _l1(_coin(), alternating, 2) == 1.0


def test_a_deviation_the_search_prunes_is_bounded() -> None:
    # the hidden state is visited with weight 1e-8, below the search's tolerance, so the old check sees nothing
    echo, coin = _echo(1e-8), _coin()
    assert _equivalence_error(echo, coin) < 1e-15
    assert _l1(echo, coin, 2) > 0.99e-8
    bound = word_bound(echo, coin)
    for n in (1, 2, 4, 8):
        assert _l1(echo, coin, n) <= bound(n) <= 10 * max(_l1(echo, coin, n), 1e-8)
    assert bound(100) > 1e-8


def test_a_deviation_beyond_a_tzeng_basis_is_bounded_closely() -> None:
    model, machine = _coupled_cone_point()
    assert _equivalence_error(model, machine) < 1e-11
    bound = word_bound(model, machine)
    for n in (6, 17):
        assert _l1(model, machine, n) <= bound(n) <= 4 * _l1(model, machine, n)
    # charging every direction at the worst rate, and projecting after every symbol
    assert replace(bound, directions=None, alternatives=())(17) > 100 * bound(17)
    assert word_bound(model, machine, stride=1)(17) > 2 * bound(17)
    assert bound(100) > 1e-6


def test_the_search_reports_the_bound() -> None:
    result = generative_model(golden_mean(0.5), hmm_search=False, rng=np.random.default_rng(0))
    assert result.word_bound is not None and result.word_bound(100) <= 1e-10
    assert result.stages[-1]["word_bound_100"] == result.word_bound(100)


def test_the_bound_does_not_follow_the_hash_seed() -> None:
    """The difference automaton took its symbols in the order of a set, which follows ``PYTHONHASHSEED``, and the
    span search and the bound followed it."""
    script = f"import runpy; print(repr(runpy.run_path({str(Path(__file__))!r})['_seeded_bound']()))"
    bounds = {
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in range(4)
    }
    assert len(bounds) == 1, bounds


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 2**31 - 1), st.sampled_from([("0", "1"), ("0", "1", "2")]))
def test_bound_holds_for_random_pairs(seed, symbols) -> None:
    rng = np.random.default_rng(seed)
    model, reference = (_random_hmm(rng, int(rng.integers(1, 4)), symbols) for _ in range(2))
    bound = word_bound(model, reference)
    for n in range(6):
        assert bound(n) >= _l1(model, reference, n) - 1e-12


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 2**31 - 1), st.integers(2, 4), st.sampled_from([("0", "1"), ("0", "1", "2")]))
def test_the_strided_bound_holds_in_every_basis(seed, stride, symbols) -> None:
    rng = np.random.default_rng(seed)
    model, reference = (_random_hmm(rng, int(rng.integers(1, 4)), symbols) for _ in range(2))
    start, blocks = _difference_automaton(model, reference)
    rows = _word_rows(start, blocks, 256)
    direct = np.array([_l1(model, reference, n) for n in range(7)])
    for span, basis in _singular_spans(rows, len(start)).items():
        growth = _span_bound(start, blocks, basis, span).growth
        for name, b in _bases(blocks, np.asarray(basis), rows, stride).items():
            directions = _directions(start, blocks, b, name, stride)
            assert directions is not None and directions.stride == stride
            assert (directions.trajectory(6, growth) >= direct - 1e-15).all()


def test_flint_and_bareiss_give_the_same_projector_and_bound(monkeypatch) -> None:
    pytest.importorskip("flint")
    rng = np.random.default_rng(3)
    model, reference = _random_hmm(rng, 4), _random_hmm(rng, 3)
    m = len(_difference_automaton(model, reference)[0])
    for r in (1, 3, m - 1):
        Vn, _ = _dyadic(rng.normal(size=(r, m)))
        gram = np.array(Vn, dtype=object) @ np.array(Vn, dtype=object).T
        adjugate, det = _adjugate(gram.tolist())
        assert (gram @ np.array(adjugate, dtype=object) == det * np.identity(r, dtype=int).astype(object)).all()
        fast = _projector(_matrix(Vn), m)
        with monkeypatch.context() as patch:
            patch.setattr(word_bound_module, "_flint", lambda: None)
            slow = _projector(_matrix(Vn), m)
        for a, b in zip(fast[:3], slow[:3], strict=True):  # G^-1 V, P and I - P, as rationals
            assert [[Fraction(int(c), fast[3]) for c in row] for row in a.tolist()] == [
                [Fraction(c, slow[3]) for c in row] for row in b.tolist()
            ]
    bound = word_bound(model, reference)
    monkeypatch.setattr(word_bound_module, "_flint", lambda: None)
    assert word_bound(model, reference) == bound


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 2**31 - 1), st.floats(1e-9, 1e-3))
def test_the_weighted_bound_holds_in_every_basis(seed, eta) -> None:
    rng = np.random.default_rng(seed)
    for model, reference in (
        tuple(_random_hmm(rng, int(rng.integers(1, 4))) for _ in range(2)),
        (_echo(eta), _coin()),
    ):
        start, blocks = _difference_automaton(model, reference)
        rows = _word_rows(start, blocks, 256)
        direct = np.array([_l1(model, reference, n) for n in range(7)])
        for span, basis in _singular_spans(rows, len(start)).items():
            growth = _span_bound(start, blocks, basis, span).growth
            for name, b in _bases(blocks, np.asarray(basis), rows).items():
                directions = _directions(start, blocks, b, name)
                assert directions is not None
                assert (directions.trajectory(6, growth) >= direct - 1e-15).all()


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 2**31 - 1), st.floats(1e-9, 1e-3), st.integers(1, 8))
def test_the_bound_is_nondecreasing(seed, eta, stride) -> None:
    rng = np.random.default_rng(seed)
    for model, reference in ((_random_hmm(rng, 3), _random_hmm(rng, 2)), (_echo(eta), _coin())):
        bound = word_bound(model, reference, stride=stride)
        values = [bound(n) for n in range(40)]
        assert values == sorted(values)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 2**31 - 1), st.floats(0.2, 0.8))
def test_split_presentations_stay_at_rounding(seed, share) -> None:
    hmm = _random_hmm(np.random.default_rng(seed), 3)
    bound = word_bound(_split(hmm, share), hmm)
    for n in (1, 10, 100):
        assert bound(n) <= 1e-10 * n
