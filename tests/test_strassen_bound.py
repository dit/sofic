"""Tests for the Strassen bound on one-sided generators with any number of states."""

from __future__ import annotations

import functools
import math
import types

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from sofic.examples import golden_mean, golden_mean_bidirectional
from sofic.examples.epsilon_machines import from_symbol_matrices
from sofic.generators import generative_search as gs
from sofic.generators import simplex_chains as sc
from sofic.generators import strassen_bound as sb
from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
from sofic.generators.coupled_generators import _GeneratorProblem

_SETTINGS = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])

# Least entropy of the event-set chains of the two-state process at (0.836, 0.788): atoms at the two vertices and at
# y_0 = 0.13388698261099127 of the reverse segment, each target split between its neighbouring atoms.
_EVENT_ATOM, _EVENT_VALUE = 0.13388698261099127, 0.15570758855065991


@pytest.fixture
def scip():
    return pytest.importorskip("pyscipopt")


@functools.cache
def _two_state(p: float, q: float) -> _GeneratorProblem:
    """Symbol 0 leads to state 0 (with probability p from state 0, q from state 1); symbol 1 swaps the states."""
    mats = {0: np.array([[p, 0.0], [q, 0.0]]), 1: np.array([[0.0, 1 - p], [1 - q, 0.0]])}
    return _GeneratorProblem(BidirectionalEpsilonMachine.from_forward(from_symbol_matrices((0, 1), (0, 1), mats)))


@functools.cache
def _triangle() -> _GeneratorProblem:
    """Binary, cryptic order 2, three causal states on each side (as in test_simplex_chains)."""
    a, b = 0.9253177336700834, 0.9575640890108456
    mats = {
        0: np.array([[0.0, 0.0, 0.0], [0.0, 0.0, a], [0.0, 0.0, b]]),
        1: np.array([[0.0, 1.0, 0.0], [0.0, 1 - a, 0.0], [1 - b, 0.0, 0.0]]),
    }
    return _GeneratorProblem(BidirectionalEpsilonMachine.from_forward(from_symbol_matrices((0, 1, 2), (0, 1), mats)))


@functools.cache
def _census_triangle() -> _GeneratorProblem:
    """Binary, three causal states on each side: a census process on whose reverse side SCIP's spatial branch and
    bound on the logarithm proved masters above the causal states' entropy."""
    a, b = 0.20432169731535188, 0.6090977215034284
    mats = {
        0: np.array([[0.0, 0.0, 0.0], [0.0, 0.0, a], [0.0, b, 0.0]]),
        1: np.array([[0.0, 1.0, 0.0], [1 - a, 0.0, 0.0], [1 - b, 0.0, 0.0]]),
    }
    return _GeneratorProblem(BidirectionalEpsilonMachine.from_forward(from_symbol_matrices((0, 1, 2), (0, 1), mats)))


@functools.cache
def _period_four(q: float = 1.0) -> _GeneratorProblem:
    """Four phases in a cycle, each emitting 0 except the last, which emits 1 with probability ``q``. Unifilar and
    counifilar, so the causal states are the phases on both sides and the cryptic order is 0: the ε-machine is a
    reverse-sufficient minimal generator, and the reverse one-sided value is ``C_g = log2 4``."""
    mats = {0: np.zeros((4, 4)), 1: np.zeros((4, 4))}
    for i in range(3):
        mats[0][i, i + 1] = 1.0
    mats[0][3, 0], mats[1][3, 0] = 1.0 - q, q
    return _GeneratorProblem(
        BidirectionalEpsilonMachine.from_forward(from_symbol_matrices(tuple(range(4)), (0, 1), mats))
    )


def _side(which: str, p: float = 0.836, q: float = 0.788) -> tuple[sc._Side, np.ndarray]:
    """A side (``"segment"``: the reverse side of the two-state process; ``"reverse"``, ``"forward"``: the triangle's)
    and the law of its causal states."""
    problem = _two_state(round(p, 3), round(q, 3)) if which == "segment" else _triangle()
    name = "forward" if which == "forward" else "reverse"
    lifted = problem.lifted
    return sc._sides(problem, math.inf)[name], (lifted.minus if name == "reverse" else lifted.plus).T @ lifted.p


def _random_cut(rng: np.random.Generator, m: int, K: int) -> sb._Cut:
    return sb._Cut(rng.normal(size=(K, m)), rng.normal(size=K))


def _chain_law(side: sc._Side, rng: np.random.Generator, extra: int) -> tuple[np.ndarray, np.ndarray]:
    """A generator law: the vertices and random atoms, each target split onto them by an LP with a random objective."""
    S = np.vstack([np.eye(side.n), rng.dirichlet(np.ones(side.n), size=extra)])
    T = np.zeros((side.n_sym, len(S), len(S)))
    for i, s in enumerate(S):
        for x in range(side.n_sym):
            z = s @ side.P[x]
            if z.sum() <= 1e-12:
                continue
            res = linprog(rng.random(len(S)), A_eq=S.T, b_eq=z / z.sum(), bounds=(0, None), method="highs")
            T[x, i] = z.sum() * np.clip(res.x, 0, None)
    pi = max(sc._stationaries(T), key=lambda v: np.count_nonzero(v > 1e-12))
    keep = pi > 1e-12
    return S[keep], pi[keep] / pi[keep].sum()


def _random_law(side: sc._Side, p_own: np.ndarray, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """A law with the causal states' mean on the vertices and ``n`` random atoms."""
    S = np.vstack([np.eye(side.n), rng.dirichlet(np.ones(side.n), size=n)])
    res = linprog(
        rng.random(len(S)),
        A_eq=np.vstack([S.T, np.ones(len(S))]),
        b_eq=np.concatenate([p_own, [1.0]]),
        bounds=(0, None),
        method="highs",
    )
    w = np.clip(res.x, 0, None)
    keep = w > 1e-12
    return S[keep], w[keep] / w[keep].sum()


def _event_chain() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The event-set chain at (0.836, 0.788) on the reverse segment: (atoms, pi, T)."""
    side, _ = _side("segment")
    y = np.array([1.0, _EVENT_ATOM, 0.0])
    S = np.column_stack([y, 1 - y])
    T = np.zeros((side.n_sym, 3, 3))
    for i, s in enumerate(S):
        for x in range(side.n_sym):
            z = s @ side.P[x]
            if z.sum() <= 1e-14:
                continue
            t = z[0] / z.sum()
            j = 0 if t >= _EVENT_ATOM else 1  # the target lies between atoms j and j + 1 (y_0 decreasing)
            lam = (t - y[j + 1]) / (y[j] - y[j + 1])
            T[x, i, j], T[x, i, j + 1] = z.sum() * lam, z.sum() * (1 - lam)
    (pi,) = sc._stationaries(T)
    return S, pi, T


_sides_st = st.sampled_from(["segment", "reverse", "forward"])
_pq = st.floats(0.05, 0.95)


@_SETTINGS
@given(_sides_st, _pq, _pq, st.integers(0, 2**31 - 1), st.integers(1, 4))
def test_BU_is_the_pushforward(which, p, q, seed, K):
    if which == "segment" and abs(p - q) < 0.02:
        return
    side, _ = _side(which, p, q)
    rng = np.random.default_rng(seed)
    cut = _random_cut(rng, side.n, K)
    for y in rng.dirichlet(np.ones(side.n), size=5):
        direct = 0.0
        for x in range(side.n_sym):
            z = y @ side.P[x]
            if z.sum() > 1e-12:
                direct += z.sum() * cut.U(z / z.sum())[0]
        assert cut.BU(side.P, y)[0] == pytest.approx(direct, abs=1e-10)


@_SETTINGS
@given(_sides_st, _pq, _pq, st.integers(0, 2**31 - 1), st.integers(0, 4))
def test_generator_laws_pass_every_cut(which, p, q, seed, extra):
    """Jensen on each target's split for a concave cut."""
    if which == "segment" and abs(p - q) < 0.02:
        return
    side, p_own = _side(which, p, q)
    rng = np.random.default_rng(seed)
    S, pi = _chain_law(side, rng, extra)
    assert np.abs(pi @ S - p_own).max() < 1e-8
    for _ in range(10):
        assert _random_cut(rng, side.n, int(rng.integers(1, 6))).gain(side.P, S, pi) >= -1e-9
    assert sb._separate(side.P, S, pi) is None
    assert sb._coupling_feasible(side.P, S, pi)


@_SETTINGS
@given(_sides_st, _pq, _pq, st.integers(0, 2**31 - 1), st.integers(1, 5))
def test_separation_finds_a_cut_exactly_when_no_coupling_exists(which, p, q, seed, n):
    if which == "segment" and abs(p - q) < 0.02:
        return
    side, p_own = _side(which, p, q)
    S, w = _random_law(side, p_own, np.random.default_rng(seed), n)
    feasible = sb._coupling_feasible(side.P, S, w)
    cut = sb._separate(side.P, S, w)
    if cut is not None:
        assert cut.gain(side.P, S, w) < 0
        assert not feasible or cut.gain(side.P, S, w) > -1e-6
    lp = sb._separate_lp(side.P, S, w)
    if lp is not None:
        assert lp.gain(side.P, S, w) < 0
    if side.n == 2:  # Strassen on the line: convex order is the hinge test
        assert (cut is None) == feasible or abs(_hinge_test(side, S, w)) < 1e-6


def _hinge_test(side: sc._Side, S: np.ndarray, w: np.ndarray) -> float:
    Y, nu = sb._push(side.P, S, w)
    return sb._projected_test(S[:, 0], w, Y[:, 0], nu)[0]


@_SETTINGS
@given(_sides_st, _pq, _pq, st.integers(0, 2**31 - 1))
def test_merging_the_atoms_of_a_cell_keeps_every_cut(which, p, q, seed):
    """On a cell every cut is affine and its pushforward superadditive, so a merged atom passes at least as well."""
    if which == "segment" and abs(p - q) < 0.02:
        return
    side, _ = _side(which, p, q)
    rng = np.random.default_rng(seed)
    cuts = [_random_cut(rng, side.n, int(rng.integers(2, 4))) for _ in range(2)]
    cells = sb._cells(side.n, cuts)
    V, _ = cells[int(rng.integers(len(cells)))]
    a, b = rng.dirichlet(np.ones(len(V)), size=2) @ V
    wa, wb = rng.random(2) + 0.1
    merged = (wa * a + wb * b) / (wa + wb)
    for cut in cuts:
        before = wa * (cut.BU(side.P, a)[0] - cut.U(a)[0]) + wb * (cut.BU(side.P, b)[0] - cut.U(b)[0])
        assert (wa + wb) * (cut.BU(side.P, merged)[0] - cut.U(merged)[0]) >= before - 1e-10


@_SETTINGS
@given(_sides_st, _pq, _pq, st.integers(0, 2**31 - 1))
def test_the_cells_are_the_affine_pieces_of_the_cuts(which, p, q, seed):
    if which == "segment" and abs(p - q) < 0.02:
        return
    side, _ = _side(which, p, q)
    rng = np.random.default_rng(seed)
    cuts = [_random_cut(rng, side.n, int(rng.integers(1, 4))) for _ in range(3)]
    cells = sb._cells(side.n, cuts)
    for y in rng.dirichlet(np.ones(side.n), size=20):
        for V, active in cells:
            res = linprog(
                np.zeros(len(V)),
                A_eq=np.vstack([V.T, np.ones(len(V))]),
                b_eq=np.concatenate([y, [1.0]]),
                bounds=(0, None),
                method="highs",
            )
            if res.status == 0:
                for j, cut in enumerate(cuts):
                    assert cut.A[active[j]] @ y + cut.b[active[j]] <= cut.U(y)[0] + 1e-9
                break
        else:
            pytest.fail(f"no cell holds {y}")


@_SETTINGS
@given(st.integers(0, 2**31 - 1), st.integers(1, 3))
def test_the_polytope_cells_are_the_polygon_cells_on_the_triangle(seed, n_cuts):
    rng = np.random.default_rng(seed)
    cuts = [_random_cut(rng, 3, int(rng.integers(1, 4))) for _ in range(n_cuts)]
    polygons = {tuple(sorted(active.items())): V for V, active in sb._cells(3, cuts, polytopes=False)}
    polytopes = {tuple(sorted(active.items())): V for V, active in sb._cells(3, cuts, polytopes=True)}
    assert polygons.keys() == polytopes.keys()
    for key, V in polygons.items():
        W = polytopes[key]
        D = np.abs(V[:, None, :] - W[None, :, :]).max(axis=2)
        assert len(V) == len(W) and D.min(axis=1).max() < 1e-12 and D.min(axis=0).max() < 1e-12


@_SETTINGS
@given(st.sampled_from([4, 5]), st.integers(0, 2**31 - 1), st.integers(1, 3))
def test_the_polytope_cells_partition_the_simplex_and_every_cut_is_affine_on_them(m, seed, n_cuts):
    """The volumes sum to the simplex's, a random point lies in exactly one cell, and on each cell the piece the cell
    records is the least."""
    rng = np.random.default_rng(seed)
    cuts = [_random_cut(rng, m, int(rng.integers(1, 4))) for _ in range(n_cuts)]
    cells = sb._cells(m, cuts)
    basis = sb._tangent(m)
    hulls = [ConvexHull((V - 1.0 / m) @ basis) for V, _ in cells]
    assert sum(h.volume for h in hulls) == pytest.approx(ConvexHull((np.eye(m) - 1.0 / m) @ basis).volume, rel=1e-9)
    for y in rng.dirichlet(np.ones(m), size=20):
        z = np.append((y - 1.0 / m) @ basis, 1.0)
        assert sum(bool((h.equations @ z <= 1e-12).all()) for h in hulls) == 1
    for V, active in cells:
        Y = rng.dirichlet(np.ones(len(V)), size=10) @ V
        for j, cut in enumerate(cuts):
            assert (Y @ cut.A[active[j]] + cut.b[active[j]] <= cut.U(Y) + 1e-9).all()


@pytest.mark.parametrize("gap", [1e-5, 1e-7, 1e-9])
def test_a_crease_near_a_vertex_keeps_the_sliver_at_the_vertex(gap):
    """The corner a crease cuts off near a vertex is a cell however thin: it holds the vertex atom."""
    cells = sb._cells(3, [sb._ridge(np.array([0.0, 1.0, 0.0]), 1 - gap)])
    vertex = np.array([0.0, 1.0, 0.0])
    assert any(active[0] == 1 and np.abs(V - vertex).sum(axis=1).min() == 0.0 for V, active in cells)


def test_a_cell_with_a_vertex_on_more_facets_than_the_dimension():
    """Cutting the corner ``e_0`` off the face opposite ``e_3`` leaves a square pyramid, whose apex ``e_3`` lies on
    four of its five facets."""
    H = np.vstack([-np.eye(4), [[1.0, -1.0, -1.0, 0.0]]])
    part = sb._polytope(H)
    assert part is not None
    V, rows = part
    pyramid = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0.5, 0.5, 0, 0], [0.5, 0, 0.5, 0]])
    D = np.abs(V[:, None, :] - pyramid[None, :, :]).max(axis=2)
    assert len(V) == 5 and D.min(axis=0).max() < 1e-12
    assert np.array_equal(rows, H)


@_SETTINGS
@given(_pq, _pq, st.integers(0, 2**31 - 1), st.floats(0.01, 0.99))
def test_a_hinge_is_the_same_constraint_from_either_end(p, q, seed, t):
    if abs(p - q) < 0.02:
        return
    side, p_own = _side("segment", p, q)
    S, w = _random_law(side, p_own, np.random.default_rng(seed), 3)
    plain = sb._ridge(np.array([1.0, 0.0]), t)
    assert sb._hinge(t).gain(side.P, S, w) == pytest.approx(plain.gain(side.P, S, w), abs=1e-9)


def test_the_heights_cut_is_tight_at_a_minimal_chain():
    side, p_own = _side("segment")
    S, pi, T = _event_chain()
    assert sc._entropy(pi) == pytest.approx(_EVENT_VALUE, abs=1e-9)
    assert pi @ S == pytest.approx(p_own, abs=1e-12)
    cut = sb._heights_cut(side.P, S, pi, T)
    assert cut is not None
    assert abs(cut.gain(side.P, S, pi)) < 1e-9
    rng = np.random.default_rng(0)
    for _ in range(20):
        law = _chain_law(side, rng, 3)
        assert cut.gain(side.P, *law) >= -1e-9


def test_the_bound_stays_below_the_value_and_rises():
    (res,) = sb.strassen_lower_bound(_two_state(0.836, 0.788), sides=("reverse",), max_cuts=4, seconds=60.0)
    lowers = [entry["lower"] for entry in res.log]
    assert lowers == sorted(lowers)
    assert res.lower <= _EVENT_VALUE + 1e-7
    assert res.cuts == 4 and res.stop == "cut cap" and not res.certified


def test_the_seeded_bound_certifies_the_two_state_value():
    problem = _two_state(0.26, 0.308)
    chains = sc.simplex_chain_search(problem, sides=("reverse",), seconds=2.0, rng=np.random.default_rng(0))
    (res,) = sb.strassen_lower_bound(problem, sides=("reverse",), chains=chains, max_cuts=30, seconds=120.0)
    assert res.certified and res.stop == "passes separation"
    assert res.lower <= chains[0].entropy + 1e-6 and res.value is not None
    assert res.value - res.lower <= 1e-6
    assert res.lower == pytest.approx(0.563239272, abs=5e-7)


def test_the_bound_stays_below_the_causal_states_entropy_on_a_census_triangle():
    """The causal states' own law is a generator on their side, so no bound passes its entropy, and each master's
    minimizer is at least the bound before it (the masters' minima rise with the cuts)."""
    problem = _census_triangle()
    lifted = problem.lifted
    entropy = sc._entropy(lifted.minus.T @ lifted.p)
    chains = sc.simplex_chain_search(problem, sides=("reverse",), seconds=2.0, rng=np.random.default_rng(0))
    (res,) = sb.strassen_lower_bound(problem, sides=("reverse",), chains=chains, max_cuts=14, seconds=600.0)
    assert -math.inf < res.lower <= min(entropy, chains[0].entropy) + 1e-7
    for before, entry in zip(res.log, res.log[1:], strict=False):
        if "value" in entry:
            assert entry["value"] >= before["lower"] - 1e-6


def test_the_bound_certifies_a_four_state_side():
    """The reverse side of the period-4 process has four causal states; the bound certifies its value, log2 4."""
    problem = _period_four()
    chains = sc.simplex_chain_search(problem, sides=("reverse",), seconds=2.0, rng=np.random.default_rng(0))
    (res,) = sb.strassen_lower_bound(problem, sides=("reverse",), chains=chains, max_cuts=30, seconds=60.0)
    assert res.certified and res.stop == "passes separation" and res.lower == pytest.approx(2.0, abs=1e-6)
    assert all(entry["corners"] >= 4 * entry["cells"] for entry in res.log)


def test_the_bound_certifies_a_noisy_four_state_side():
    problem = _period_four(0.6)
    chains = sc.simplex_chain_search(problem, sides=("reverse",), seconds=2.0, rng=np.random.default_rng(0))
    (res,) = sb.strassen_lower_bound(problem, sides=("reverse",), chains=chains, max_cuts=30, seconds=900.0)
    assert res.certified and res.lower == pytest.approx(2.0, abs=1e-6)


def test_the_size_budget_stops_the_loop():
    """On the segment every cell has two corners: a cut past the budget ends the loop, and a seed past it is dropped."""
    problem = _two_state(0.836, 0.788)
    (res,) = sb.strassen_lower_bound(problem, sides=("reverse",), max_cuts=4, seconds=60.0, max_corners=6)
    assert (res.stop, res.cuts) == ("size budget", 2) and res.lower > 0.0
    assert [entry["corners"] for entry in res.log] == [2, 4, 6]
    chains = sc.simplex_chain_search(problem, sides=("reverse",), seconds=2.0, rng=np.random.default_rng(0))
    (res,) = sb.strassen_lower_bound(
        problem, sides=("reverse",), chains=chains, max_cuts=4, seconds=60.0, max_corners=2
    )
    assert (res.stop, res.cuts, len(res.log)) == ("size budget", 0, 1)


@pytest.mark.parametrize("master", ["concave", "sos2"])
def test_a_master_at_its_time_limit_certifies_nothing(monkeypatch, master):
    """A minimizer that passes separation is no certificate when the master stopped early (its dual may be far
    below)."""
    name = "_master_concave" if master == "concave" else "_master"
    side, p_own = _side("segment")
    S, pi, _ = _event_chain()
    stopped = {"status": "timelimit", "dual": 0.1, "cells": 1, "seconds": 0.0, "atoms": S, "weights": pi}
    stopped["primal"] = sc._entropy(pi)
    monkeypatch.setattr(sb, name, lambda *args, **kwargs: stopped)
    res = sb._bound_side(side, p_own, None, max_cuts=5, deadline=math.inf, master=master)
    assert res.stop == "passes separation" and not res.certified and res.lower == 0.1
    monkeypatch.setattr(sb, name, lambda *args, **kwargs: {**stopped, "status": "optimal"})
    assert not sb._bound_side(side, p_own, None, max_cuts=5, deadline=math.inf, master=master).certified
    monkeypatch.setattr(sb, name, lambda *args, **kwargs: {**stopped, "status": "optimal", "dual": _EVENT_VALUE})
    assert sb._bound_side(side, p_own, None, max_cuts=5, deadline=math.inf, master=master).certified


def test_a_master_error_keeps_the_best_bound(monkeypatch):
    side, p_own = _side("segment")
    S, w = np.eye(2), p_own
    first = {"status": "optimal", "dual": 0.05, "cells": 1, "seconds": 0.0, "atoms": S, "weights": w, "primal": 0.6}
    replies = iter([first])
    error = {"status": "error: an LP failed", "dual": -math.inf, "cells": 1, "seconds": 0.0}
    monkeypatch.setattr(sb, "_master_concave", lambda *args, **kwargs: next(replies, error))
    monkeypatch.setattr(sb, "_separate", lambda *args: sb._hinge(0.5))
    res = sb._bound_side(side, p_own, None, max_cuts=5, deadline=math.inf)
    assert (res.stop, res.lower, res.certified, res.cuts) == ("master error", 0.05, False, 1)


def _flaky(scip, tried: list[float], fails, verdict: str = "error"):
    """A PySCIPOpt whose solves fail when ``fails(n)`` holds for the solve's number ``n`` (from 1): with an LP error,
    or (``verdict="infeasible"``) with an infeasible status."""

    class Model(scip.Model):
        def optimize(self):
            tried.append(self.getParam("numerics/feastol"))
            if fails(len(tried)) and verdict == "error":
                raise Exception("SCIP: error in LP solver!")
            super().optimize()

        def getStatus(self):
            return "infeasible" if fails(len(tried)) else super().getStatus()

    return types.SimpleNamespace(
        Model=Model, quicksum=scip.quicksum, log=scip.log, SCIP_PARAMEMPHASIS=scip.SCIP_PARAMEMPHASIS
    )


@pytest.mark.parametrize("verdict", ["error", "infeasible"])
def test_a_failed_master_is_solved_again_with_looser_settings(scip, monkeypatch, verdict):
    """An LP error, or an infeasible verdict (the ε-machine's law passes every cut), moves down the ladder."""
    side, p_own = _side("segment")
    tried: list[float] = []
    monkeypatch.setattr(sb, "_pyscipopt", lambda: _flaky(scip, tried, lambda n: n <= 2, verdict))
    res = sb._master(side.P, p_own, [sb._hinge(0.5)], time_limit=30.0)
    assert tried[:3] == [1e-9, 1e-9, 1e-8] and set(tried[2:]) == {1e-8}
    assert res["status"] == "optimal" and "atoms" in res
    tried.clear()
    monkeypatch.setattr(sb, "_pyscipopt", lambda: _flaky(scip, tried, lambda n: True, verdict))
    res = sb._master(side.P, p_own, [sb._hinge(0.5)], time_limit=30.0)
    assert tried == [1e-9, 1e-9, 1e-8, 1e-7] and res["status"].startswith("error") and res["dual"] == -math.inf


# The first hinge the loop adds on the segment, whose master's minimizer (two atoms) takes two rounds of chords.
_FIRST_HINGE = 0.14089347079


def test_a_failed_round_moves_down_the_ladder_and_then_keeps_the_last_solved_round(scip, monkeypatch):
    side, p_own = _side("segment")
    tried: list[float] = []
    monkeypatch.setattr(sb, "_pyscipopt", lambda: _flaky(scip, tried, lambda n: n == 2))
    res = sb._master(side.P, p_own, [sb._hinge(_FIRST_HINGE)], time_limit=30.0)
    assert tried == [1e-9, 1e-9, 1e-9] and res["status"] == "optimal" and len(res["weights"]) == 2
    assert res["dual"] - 1e-12 <= res["primal"] <= res["dual"] + 1e-6
    tried.clear()
    monkeypatch.setattr(sb, "_pyscipopt", lambda: _flaky(scip, tried, lambda n: n >= 2))
    res = sb._master(side.P, p_own, [sb._hinge(_FIRST_HINGE)], time_limit=30.0)
    assert tried == [1e-9, 1e-9, 1e-9, 1e-8, 1e-7] and res["status"] == "optimal" and len(res["weights"]) == 2
    assert 0.0 < res["dual"] <= res["primal"] + 1e-9


def test_the_chords_close_on_the_minimizer(scip):
    """The rounds stop when the chords meet the entropy at the minimizer, so its entropy is the bound."""
    side, p_own = _side("segment")
    res = sb._master(side.P, p_own, [sb._hinge(_FIRST_HINGE)], time_limit=30.0)
    assert res["status"] in sb._SOLVED and len(res["weights"]) == 2
    assert res["dual"] - 1e-12 <= res["primal"] <= res["dual"] + 1e-6


_LOOP_SIDES = {
    "segment": (lambda: _two_state(0.836, 0.788), "reverse"),
    "triangle reverse": (_triangle, "reverse"),
    "triangle forward": (_triangle, "forward"),
    "census triangle": (_census_triangle, "reverse"),
    "period four": (_period_four, "reverse"),
}


@pytest.mark.parametrize("which", sorted(_LOOP_SIDES))
def test_the_concave_master_matches_the_sos2_master_on_the_loops_masters(scip, monkeypatch, which):
    """Each master of an SOS2 run, solved again by the concave master: the same bound to ``1e-9``."""
    problem, side = _LOOP_SIDES[which][0](), _LOOP_SIDES[which][1]
    seen = []
    master = sb._master

    def recorded(P, p, cuts, **kwargs):
        res = master(P, p, cuts, **kwargs)
        seen.append((P, p, list(cuts), kwargs["cells"], res))
        return res

    monkeypatch.setattr(sb, "_master", recorded)
    chains = sc.simplex_chain_search(problem, sides=(side,), seconds=2.0, rng=np.random.default_rng(0))
    sb.strassen_lower_bound(problem, sides=(side,), chains=chains, max_cuts=4, seconds=120.0, master="sos2")
    solved = [entry for entry in seen if entry[4]["status"] == "optimal"]
    assert solved
    for P, p, cuts, cells, res in solved:
        mine = sb._master_concave(P, p, cuts, time_limit=60.0, cells=cells)
        assert mine["status"] in sb._SOLVED and mine["cells"] == res["cells"]
        assert mine["dual"] == pytest.approx(res["dual"], abs=1e-9)
        assert mine["dual"] <= res["primal"] + 1e-9 and res["dual"] <= mine["primal"] + 1e-9


@_SETTINGS
@given(_sides_st, _pq, _pq, st.integers(0, 2**31 - 1), st.integers(0, 3), st.integers(0, 3))
def test_the_concave_master_is_a_lower_bound_that_rises_with_the_cuts(which, p, q, seed, n_cuts, extra):
    """A generator law passes every cut (each a concave function), so no master's bound passes its entropy; a further
    cut can only raise the master's minimum."""
    side, p_own = _side(which, p, q)
    rng = np.random.default_rng(seed)
    S, w = _chain_law(side, rng, extra)
    assert np.allclose(w @ S, p_own, atol=1e-8)
    cuts = [_random_cut(rng, side.n, int(rng.integers(1, 4))) for _ in range(n_cuts + 1)]
    fewer = sb._master_concave(side.P, p_own, cuts[:-1], time_limit=60.0)
    more = sb._master_concave(side.P, p_own, cuts, time_limit=60.0)
    for res in (fewer, more):
        assert res["status"] in sb._SOLVED
        assert res["dual"] <= sc._entropy(w) + 1e-9
        assert res["dual"] <= res["primal"] + 1e-12
    assert more["dual"] >= fewer["dual"] - 1e-8
    assert more["primal"] >= fewer["dual"] - 1e-9


def test_a_failed_lp_keeps_the_concave_master_a_lower_bound(monkeypatch):
    """Every third LP fails in both of HiGHS's methods: the failed nodes keep their parents' bounds, and the bound
    stays below the master's minimum."""
    side, p_own = _side("segment")
    cuts = [sb._hinge(_FIRST_HINGE), sb._hinge(0.5)]
    exact = sb._master_concave(side.P, p_own, cuts, time_limit=30.0)
    calls = {"n": 0}
    real = sb.linprog

    def flaky(*args, **kwargs):
        calls["n"] += 1
        res = real(*args, **kwargs)
        if calls["n"] % 3 == 0:
            res.status = 4
        return res

    monkeypatch.setattr(sb, "linprog", flaky)
    res = sb._master_concave(side.P, p_own, cuts, time_limit=30.0)
    assert res["status"] in sb._SOLVED and res["nodes"] > 0
    assert res["dual"] <= exact["primal"] + 1e-9


def test_an_infeasible_concave_master_is_an_error(monkeypatch):
    """The side's ε-machine law passes every valid cut, so an infeasible LP is a numerical failure."""
    side, p_own = _side("segment")
    monkeypatch.setattr(sb, "linprog", lambda *args, **kwargs: types.SimpleNamespace(status=2, x=None, fun=None))
    res = sb._master_concave(side.P, p_own, [sb._hinge(0.5)], time_limit=30.0)
    assert res["status"].startswith("error") and res["dual"] == -math.inf and "atoms" not in res


def test_the_concave_minimizer_stops_at_its_time_limit_and_closes_on_a_capped_simplex():
    lp = sb._MasterLP(
        A_eq=np.ones((1, 3)),
        b_eq=np.ones(1),
        A_ub=np.eye(3),
        b_ub=np.full(3, 0.6),
        bounds=np.array([[0.0, 1.0]] * 3),
        mass=np.arange(3),
        corners=[],
    )
    stopped = sb._concave_minimize(lp, time_limit=0.0)
    assert stopped["status"] == "timelimit" and stopped["nodes"] == 0
    assert 0.0 < stopped["dual"] < stopped["value"] - 0.1
    solved = sb._concave_minimize(lp, time_limit=60.0)
    assert solved["status"] in ("optimal", "gaplimit")
    assert solved["dual"] == pytest.approx(sb._entropy(np.array([0.6, 0.4])), abs=1e-9)
    assert solved["value"] == pytest.approx(solved["dual"], abs=1e-9)


def test_a_side_out_of_time_reports_no_bound():
    (res,) = sb.strassen_lower_bound(_two_state(0.836, 0.788), sides=("reverse",), deadline=0.0)
    assert (res.stop, res.lower, res.certified) == ("time", -math.inf, False)


def test_the_pipeline_reports_the_bound_per_side(monkeypatch):
    monkeypatch.setattr(gs, "_STRASSEN_SECONDS", 3.0)
    kwargs = {"stages": ("machines", "chains"), "coverage": "off", "generator_heaviest_term": False}
    bidir = _two_state(0.26, 0.308).bidir
    result = gs.generative_model_from_bidirectional(bidir, strassen_bound=True, rng=np.random.default_rng(0), **kwargs)
    assert result.strassen_lower is not None and result.strassen_certified is not None
    assert set(result.strassen_lower) == {"reverse", "forward"}
    for side, value in result.strassen_lower.items():
        assert value <= result.upper + 1e-6
        assert isinstance(result.strassen_certified[side], bool)
    summary = result.stages[-1]
    assert summary["stage"] == "reliability summary"
    assert summary["strassen_lower"] == result.strassen_lower
    assert result.lower_source != "Strassen bound"
    (stage,) = [s for s in result.stages if s["stage"] == "Strassen bound"]
    assert stage["skipped sides"] == []
    off = gs.generative_model_from_bidirectional(bidir, rng=np.random.default_rng(0), **kwargs)
    assert off.strassen_lower is None and "Strassen bound" not in {s["stage"] for s in off.stages}


def test_the_stage_is_skipped_on_a_truncation_and_for_the_wyner_objective():
    for objective, window, reason in (
        ("entropy", (0.5, "a bound"), "the bidirectional machine is a truncation"),
        ("wyner", None, "it bounds the state entropy"),
    ):
        result = gs._bracket_search(
            golden_mean_bidirectional(),
            objective=objective,
            stages=("machines",),
            strassen_bound=True,
            window_lower=window,
            rng=np.random.default_rng(0),
        )
        (stage,) = [s for s in result.stages if s["stage"] == "Strassen bound"]
        assert stage["skipped"] == reason and result.strassen_lower is None


def test_the_stage_runs_without_pyscipopt(monkeypatch):
    """The concave master needs only SciPy; the SOS2 master still needs PySCIPOpt."""

    def missing():
        raise ImportError("strassen_lower_bound needs PySCIPOpt")

    monkeypatch.setattr(sb, "_pyscipopt", missing)
    monkeypatch.setattr(gs, "_STRASSEN_SECONDS", 3.0)
    result = gs._bracket_search(
        _two_state(0.26, 0.308).bidir,
        objective="entropy",
        stages=("machines",),
        coverage="off",
        generator_heaviest_term=False,
        strassen_bound=True,
        rng=np.random.default_rng(0),
    )
    (stage,) = [s for s in result.stages if s["stage"] == "Strassen bound"]
    assert "skipped" not in stage and set(result.strassen_lower) == {"reverse", "forward"}
    with pytest.raises(ImportError, match="PySCIPOpt"):
        sb.strassen_lower_bound(_two_state(0.26, 0.308), sides=("reverse",), master="sos2")
    with pytest.raises(ValueError, match="master must be one of"):
        sb.strassen_lower_bound(_two_state(0.26, 0.308), sides=("reverse",), master="simplex")


def test_the_stage_is_skipped_on_an_exploding_build(monkeypatch):
    from sofic.generators import bidirectional_build as bb

    failed = bb.BidirBuildResult(None, bb.BidirPreflightResult("explosion", reverse_max_states=10_000, error="test"))
    monkeypatch.setattr(bb, "try_build_bidirectional", lambda forward, **kwargs: failed)
    monkeypatch.setattr(gs, "_future_window_bound", lambda forward, **kwargs: (0.5, "a bound", [], {}))
    result = gs.generative_model(golden_mean(0.5), hmm_search=False, strassen_bound=True, rng=np.random.default_rng(0))
    skipped = [s["stage"] for s in result.stages if s.get("skipped") == "needs the reverse ε-machine"]
    assert skipped[-1] == "Strassen bound" and result.strassen_lower is None
