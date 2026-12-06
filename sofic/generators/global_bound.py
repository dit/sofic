r"""Restricted global lower bound: the least state entropy of generators with at most ``k`` states.

Every generator with states :math:`w`, weights :math:`\pi_w`, causal-state beliefs :math:`Q_w` (over
:math:`S^+`) and :math:`R_w` (over :math:`S^-`) and kernel :math:`K(x, v \mid w)` satisfies the one-step coupled
generator equations of :mod:`~sofic.generators.coupled_generators`. In terms of the flows
:math:`F(w, x, v) = \pi_w K(x, v \mid w)` they read

.. math::

   \sum_{x, v} F(w, x, v) = \pi_w = \sum_{u, x} F(u, x, w), \qquad
   \sum_w \pi_w Q_w R_w^\top = P, \qquad
   \sum_{w, v} F(w, x, v)\, Q_w(a) R_v(b) = \Pr(S^+_0 = a, X_0 = x, S^-_1 = b),

together with forward stationarity of :math:`\pi_w Q_w` and reverse consistency of :math:`\pi_w R_w`. When the
problem carries the bidirectional edge chain, two-step path flows
:math:`V(w, x, v, y, u) = \pi_w K(x, v \mid w) K(y, u \mid v)` add :math:`V \pi_v = F(w, x, v) F(v, y, u)`, their
marginals, and the two-step edge law :math:`\sum V\, Q_w(a) R_u(b) = \Pr(S^+_0 = a, X_0 X_1 = x y, S^-_2 = b)`.
All of these are necessary for a generator, not sufficient. :func:`generator_global_bound` minimizes
:math:`\H{\pi}` over them with SCIP's spatial branch and bound :cite:`Achterberg2009,Vigerske2018` through
PySCIPOpt :cite:`Maher2016`. By default (``entropy="log"``) each term :math:`-\pi_w \log_2 \pi_w` is SCIP's own
entropy expression, evaluated at :math:`\max(\pi_w, \text{pi\_min})`. With ``entropy="chords"`` each term is
replaced by its chords on a grid of masses, an SOS2 constraint :cite:`Beale1970`, and the model is solved again with
each weight of the minimizer added to its grid until the chords meet the entropy there to ``1e-9`` in all. The
chords lie below the entropy, so every round's dual bound, and an "infeasible" verdict under an objective limit,
holds for the entropy itself; spatial branching is left to the bilinear terms. SCIP takes several times longer on
the chords, so they are the second opinion (below) rather than the default. Either way the dual bound bounds the
state entropy of every generator with at most ``k`` states from below; it says nothing about larger generators, so it is a lower bound on the generative
complexity :math:`C_g` only once a bound on the number of states of a minimal generator is known. No general bound
is known, and :math:`\min(|S^+|, |S^-|) + 1` is not one: a Markov chain on six symbols with
:math:`|S^+| = |S^-| = 6` needs 8 states (see
:func:`~sofic.generators.generator_bounds.one_wide_exact_common_information`). When both persistent crypticities
vanish (cryptic order at most 1), every separating variable is a generator state, and some optimal one has at most
:math:`K(P) = \lfloor (|\mathrm{supp}\, P| + \min(|S^+|, |S^-|)) / 2 \rfloor` values
(:func:`~sofic.generators.separating_generators.support_bound_states`; Kumar, Li and El Gamal's argument
:cite:`Kumar2014`, restricted to the support, gives the support size), so ``k = K(P)`` suffices. The two-step flows,
the support bound and this restricted use are not from the literature.

The bound is numerical, not a certificate: the data are floats, the equations with data on the right-hand side
are relaxed to ``|lhs - rhs| <= data_tol`` (which only enlarges the feasible set), and SCIP works to its own
feasibility tolerances. PySCIPOpt is an optional dependency (``pip install sofic[global]``).

:func:`separating_global_bound` is the static counterpart: the least :math:`\H{W}` over separating variables of a
joint with at most ``k`` values, which at ``k`` equal to
:func:`~sofic.generators.separating_generators.support_bound_states` is :math:`\op{G}{X : Y}` itself.

SCIP settings matter on both models. Its presolve can declare a feasible model infeasible when every feasible
point ties the sorted weights (Kumar, Li and El Gamal's Example 2 :cite:`Kumar2014` at ``k = 2``, whose only
decomposition is :math:`W = X` at weights :math:`(1/2, 1/2)`). With ``entropy="log"``, its optimization-based bound
tightening (OBBT), together with the entropy expression and the bilinear terms, can cut off the optimum: on a 3 x 3
joint with 5 support cells it returned "optimal" 1.447803 at ``k = 3`` while a feasible 3-block partition has
1.343763, and whether it does depends on details as small as the order in which the model's variables are created.
So OBBT is off by default; ``obbt=True`` can close a bound several times faster, at that risk. On the chords both
settings give 1.343763 there (see ``tests/test_separating_generators.py``). ``entropy="chords", presolve=False`` is
the second opinion for a decisive "infeasible" or "optimal". ``presolve=False`` also turns off symmetry handling:
SCIP still computes the symmetry group when presolving ends, and on the unreduced model of the (3, inf)
run-length-limited process at ``k = 7`` that computation ran for over two hours without checking the time limit.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
from sofic.generators.coupled_generators import _GeneratorProblem
from sofic.generators.strassen_bound import _CHORD_TOL, _GRID, _SOLVED, _entropy_term

__all__ = ["GlobalBoundResult", "SeparatingBoundResult", "generator_global_bound", "separating_global_bound"]

_ENTROPY_MODELS = ("chords", "log")
_MAX_ROUNDS = 60


@dataclass(frozen=True)
class GlobalBoundResult:
    """Outcome of :func:`generator_global_bound`.

    ``lower`` bounds the state entropy of every generator with at most ``k`` states (and only those): the SCIP
    dual bound minus ``slack``, or ``objective_limit - slack`` when SCIP proves that no point of the equations has
    entropy below the limit (``status == "infeasible"``); it is ``inf`` when the equations have no solution at all
    (no generator with at most ``k`` states). ``primal`` and ``seed`` (``(pi, Q, R, K)``, with
    ``K[w, x, v] = F(w, x, v) / pi_w``) describe SCIP's best solution, which solves the necessary equations only
    and must be verified (or polished with :func:`~sofic.generators.hmm_search.hmm_generator_search`, whose
    ``initial`` argument takes its symbol matrices) before it counts as a generator. ``two_step`` records whether
    the two-step flows were used. ``entropy`` is the entropy model; on ``"chords"`` ``slack`` is 0, ``dual_bound`` is
    that of the last of the ``rounds`` SCIP solves to finish, ``primal`` is the entropy of the best solution's
    weights, and ``chord_gap`` is the entropy minus the chords there (at most ``1e-9`` once refinement finished).
    """

    k: int
    status: str
    lower: float
    dual_bound: float
    slack: float
    primal: float | None
    seed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
    nodes: int
    seconds: float
    two_step: bool
    entropy: str = "chords"
    rounds: int = 1
    chord_gap: float | None = None


@dataclass(frozen=True)
class SeparatingBoundResult:
    """Outcome of :func:`separating_global_bound`.

    ``lower`` bounds :math:`\\H{W}` over separating variables with at most ``k`` values: the SCIP dual bound minus
    ``slack``, ``objective_limit - slack`` when SCIP proves nothing lies below the limit, and ``inf`` when no
    decomposition with ``k`` terms exists. ``factors`` is SCIP's best solution ``(pi, Q, R)``, feasible only to
    SCIP's tolerances; :func:`~sofic.generators.separating_generators.separating_decomposition` polishes it into
    an exact decomposition. ``entropy``, ``rounds`` and ``chord_gap`` are as in :class:`GlobalBoundResult`.
    """

    k: int
    status: str
    lower: float
    dual_bound: float
    slack: float
    primal: float | None
    factors: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    nodes: int
    seconds: float
    entropy: str = "chords"
    rounds: int = 1
    chord_gap: float | None = None


def _pyscipopt() -> Any:
    try:
        import pyscipopt
    except ImportError as exc:
        raise ImportError(
            "generator_global_bound needs PySCIPOpt; install it with `pip install sofic[global]`"
        ) from exc
    return pyscipopt


def _configure(m: Any, scip: Any, presolve: bool, obbt: bool, params: Mapping[str, Any] | None) -> None:
    if not presolve:
        m.setPresolve(scip.SCIP_PARAMSETTING.OFF)
        m.setParam("misc/usesymmetry", 0)
    if not obbt:
        m.setParam("propagating/obbt/freq", -1)
    for key, value in (params or {}).items():
        m.setParam(key, value)


def _check_entropy(entropy: str) -> None:
    if entropy not in _ENTROPY_MODELS:
        raise ValueError(f"entropy must be one of {_ENTROPY_MODELS}, not {entropy!r}")


def _entropy_terms(
    m: Any, scip: Any, weights: Sequence[Any], grids: Sequence[Sequence[float]] | None, pi_min: float
) -> list[Any]:
    """Objective terms for ``weights``: the chords of ``-w log2 w`` on ``grids`` (an SOS2 constraint each), or,
    without grids, SCIP's entropy expression at ``max(w, pi_min)``. Must create the model's last variables: the
    warm start in :func:`_solve` maps the others between rounds by position."""
    quicksum = scip.quicksum
    terms = []
    for j, w in enumerate(weights):
        if grids is not None:
            mu = [m.addVar(lb=0, ub=1) for _ in grids[j]]
            m.addCons(quicksum(mu) == 1)
            m.addCons(w == quicksum(g * v for g, v in zip(grids[j], mu, strict=True)))
            m.addConsSOS2(mu)
            terms.append(quicksum(_entropy_term(g) * v for g, v in zip(grids[j], mu, strict=True)))
        else:
            s = m.addVar(lb=pi_min, ub=1)  # max(w, pi_min), the argument of the entropy term
            e = m.addVar(lb=0, ub=1 / (math.e * math.log(2)) + 1e-9)
            m.addCons(s >= w)
            m.addCons(s <= w + pi_min)
            m.addCons(e >= -s * scip.log(s) / math.log(2))
            terms.append(e)
    return terms


def _dual(m: Any) -> float:
    dual = float(m.getDualbound())
    return math.inf if dual >= m.infinity() else -math.inf if dual <= -m.infinity() else dual


def _lower(dual: float, status: str, objective_limit: float | None, slack: float) -> float:
    if status == "infeasible":
        return math.inf if objective_limit is None else float(objective_limit) - slack
    return float((dual if objective_limit is None else min(dual, float(objective_limit))) - slack)


def _solve(
    build: Callable[[list[list[float]] | None], tuple[Any, list[Any], Callable[[Any], Any]]],
    k: int,
    entropy: str,
    objective_limit: float | None,
    time_limit: float | None,
) -> tuple[Any, Callable[[Any], Any], str, float, int, int, float | None]:
    """Solve the model ``build(grids)`` returns (with its weight variables and a solution reader) once on
    ``"log"``, or in chord rounds.

    Each chord round adds every weight of the minimizer whose chord gap exceeds ``_CHORD_TOL / k`` to its grid and
    solves again from that minimizer (if below the objective limit), until the gaps sum to at most ``_CHORD_TOL``,
    a round ends unsolved, without a solution or "infeasible" (final: the chords lie below the entropy),
    ``_MAX_ROUNDS`` rounds pass, or the time runs out. Finer chords give a tighter relaxation, so the dual bound is
    the last solved round's (earlier ones differ from it only within SCIP's tolerances), or an unsolved last
    round's if that is larger. Returns the last model, its reader and status, that dual bound, the nodes and
    rounds, and the chord gap at the last solution.
    """
    start = time.monotonic()
    grids = [list(_GRID) for _ in range(k)] if entropy == "chords" else None
    dual, nodes, rounds, last, warm = -math.inf, 0, 0, None, None
    while True:
        m, weights, read = build(grids)
        if warm is not None and (objective_limit is None or sum(map(_entropy_term, warm[1])) < objective_limit):
            _warm_start(m, *warm, grids)
        if objective_limit is not None:
            m.setObjlimit(float(objective_limit))
        if time_limit is not None:
            m.setParam("limits/time", max(1.0, float(time_limit) - (time.monotonic() - start)))
        m.optimize()
        status, gap = str(m.getStatus()), None
        if status == "infeasible" and objective_limit is None and last is not None:
            # The chords change only the objective, so the equations of the earlier rounds are still feasible.
            return (*last[:3], dual, nodes, rounds, last[3])
        nodes, rounds = nodes + int(m.getNNodes()), rounds + 1
        dual = _dual(m) if status in (*_SOLVED, "infeasible") else max(dual, _dual(m))
        if grids is None or status == "infeasible" or m.getNSols() == 0:
            break
        sol = m.getBestSol()
        w = np.clip([m.getSolVal(sol, v) for v in weights], 0.0, 1.0)
        gaps = [
            _entropy_term(x) - np.interp(x, g, [_entropy_term(t) for t in g]) for x, g in zip(w, grids, strict=True)
        ]
        gap = float(sum(gaps))
        out_of_time = time_limit is not None and time.monotonic() - start >= time_limit
        if status not in _SOLVED or gap <= _CHORD_TOL or rounds >= _MAX_ROUNDS or out_of_time:
            break
        last = (m, read, status, gap)
        variables = m.getVars()
        warm = ([m.getSolVal(sol, v) for v in variables[: len(variables) - sum(map(len, grids))]], w)
        for j, g in enumerate(gaps):
            if g > _CHORD_TOL / k:
                grids[j] = sorted({*grids[j], float(w[j])})
    return m, read, status, dual, nodes, rounds, gap


def _warm_start(m: Any, values: Sequence[float], weights: np.ndarray, grids: Sequence[Sequence[float]]) -> None:
    """Offer SCIP the previous round's minimizer: ``values`` for the variables before the chords, and each weight
    as a point on its grid (on a grid point when it was just added)."""
    variables = m.getVars()
    sol = m.createSol()
    for v, x in zip(variables, values, strict=False):
        m.setSolVal(sol, v, x)
    j = len(values)
    for w, grid in zip(weights, grids, strict=True):
        i = min(max(int(np.searchsorted(grid, w, side="right")) - 1, 0), len(grid) - 2)
        t = min(max((w - grid[i]) / (grid[i + 1] - grid[i]), 0.0), 1.0)
        m.setSolVal(sol, variables[j + i], 1.0 - t)
        m.setSolVal(sol, variables[j + i + 1], t)
        j += len(grid)
    m.addSol(sol, free=True)


def separating_global_bound(
    P: np.ndarray,
    k: int,
    *,
    objective_limit: float | None = None,
    time_limit: float | None = None,
    pi_min: float = 1e-7,
    presolve: bool = True,
    obbt: bool = False,
    params: Mapping[str, Any] | None = None,
    entropy: str = "log",
) -> SeparatingBoundResult:
    r"""Least :math:`\H{W}` over separating variables of the joint ``P`` with at most ``k`` values, by SCIP.

    A separating variable is a decomposition :math:`P = \sum_w \pi_w Q_w R_w^\top` (rows :math:`X`, columns
    :math:`Y`); its entropy is minimized with SCIP's spatial branch and bound :cite:`Achterberg2009,Vigerske2018`,
    the weights sorted and each entropy term evaluated at :math:`\max(\pi_w, \text{pi\_min})` (``entropy="log"``;
    ``slack`` corrects for that) or replaced by its chords, refined at the minimizer (``entropy="chords"``), as in
    :func:`generator_global_bound`. At ``k`` equal to
    :func:`~sofic.generators.separating_generators.support_bound_states` some optimal separating variable is
    covered, so ``lower`` bounds the exact common information :math:`\op{G}{X : Y}` itself (Kumar, Li and El
    Gamal's cardinality bound :cite:`Kumar2014` is :math:`|X||Y|`). ``presolve``, ``obbt`` and ``params`` set SCIP
    as described in the module docstring. Numerical, not a certificate. Requires PySCIPOpt.
    """
    _check_entropy(entropy)
    scip = _pyscipopt()
    start = time.monotonic()
    P = np.asarray(P, dtype=float)
    P = P / P.sum()
    na, nb = P.shape
    pr, pc = P.sum(axis=1), P.sum(axis=0)
    W, A, B = range(k), range(na), range(nb)
    quicksum = scip.quicksum

    def build(grids: list[list[float]] | None) -> tuple[Any, list[Any], Callable[[Any], Any]]:
        m = scip.Model()
        m.hideOutput()
        _configure(m, scip, presolve, obbt, params)
        p = {w: m.addVar(lb=0, ub=1) for w in W}
        Q = {(w, a): m.addVar(lb=0, ub=1) for w in W for a in A}
        R = {(w, b): m.addVar(lb=0, ub=1) for w in W for b in B}
        Y = {(w, a): m.addVar(lb=0, ub=float(pr[a])) for w in W for a in A}
        Z = {(w, b): m.addVar(lb=0, ub=float(pc[b])) for w in W for b in B}
        m.addCons(quicksum(p.values()) == 1)
        for w in W:
            m.addCons(quicksum(Q[w, a] for a in A) == 1)
            m.addCons(quicksum(R[w, b] for b in B) == 1)
            m.addCons(quicksum(Y[w, a] for a in A) == p[w])
            m.addCons(quicksum(Z[w, b] for b in B) == p[w])
            for a in A:
                m.addCons(Y[w, a] == p[w] * Q[w, a])
            for b in B:
                m.addCons(Z[w, b] == p[w] * R[w, b])
            if w + 1 < k:
                m.addCons(p[w] >= p[w + 1])
        for a in A:
            m.addCons(quicksum(Y[w, a] for w in W) == float(pr[a]))
        for b in B:
            m.addCons(quicksum(Z[w, b] for w in W) == float(pc[b]))
        for a in A:
            for b in B:
                m.addCons(quicksum(Y[w, a] * R[w, b] for w in W) == float(P[a, b]))
                m.addCons(quicksum(Q[w, a] * Z[w, b] for w in W) == float(P[a, b]))
        weights = [p[w] for w in W]
        m.setObjective(quicksum(_entropy_terms(m, scip, weights, grids, pi_min)), "minimize")

        def read(sol: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return (
                np.clip([m.getSolVal(sol, p[w]) for w in W], 0, None),
                np.clip([[m.getSolVal(sol, Q[w, a]) for a in A] for w in W], 0, None),
                np.clip([[m.getSolVal(sol, R[w, b]) for b in B] for w in W], 0, None),
            )

        return m, weights, read

    m, read, status, dual, nodes, rounds, gap = _solve(build, k, entropy, objective_limit, time_limit)
    slack = 0.0 if entropy == "chords" else k * pi_min * math.log2(1 / pi_min)
    primal, factors = None, None
    if m.getNSols() > 0:
        factors = read(m.getBestSol())
        primal = float(m.getPrimalbound() if entropy == "log" else sum(_entropy_term(x) for x in factors[0]))
    return SeparatingBoundResult(
        k=k,
        status=status,
        lower=_lower(dual, status, objective_limit, slack),
        dual_bound=dual,
        slack=slack,
        primal=primal,
        factors=factors,
        nodes=nodes,
        seconds=time.monotonic() - start,
        entropy=entropy,
        rounds=rounds,
        chord_gap=gap,
    )


def _two_step_law(problem: _GeneratorProblem) -> np.ndarray | None:
    """``Pe2[x, y, a, b] = Pr(S+_0 = a, X_0 X_1 = x y, S-_2 = b)`` from the bidirectional edge chain, if known."""
    lifted = problem.lifted
    edges = getattr(lifted, "edges", None)
    if edges is None:
        return None
    step = edges / np.maximum(lifted.p, 1e-300)[:, None, None]
    ns = edges.shape[1]
    out = np.empty((ns, ns, lifted.plus.shape[1], lifted.minus.shape[1]))
    for x in range(ns):
        for y in range(ns):
            out[x, y] = lifted.plus.T @ edges[:, x, :] @ step[:, y, :] @ lifted.minus
    return out


def _model_size(problem: _GeneratorProblem, k: int, *, two_step: bool = True) -> int:
    """Number of SCIP variables :func:`generator_global_bound` creates for ``problem`` and ``k`` states."""
    na, nb, ns = problem.n_plus, problem.n_minus, problem.n_sym
    n = k * (3 + 2 * (na + nb)) + k * ns * k * (1 + na)
    if two_step and getattr(problem.lifted, "edges", None) is not None:
        n += k * ns * k * ns * k * (1 + na)
    return n


def generator_global_bound(
    bidir: BidirectionalEpsilonMachine | _GeneratorProblem,
    k: int,
    *,
    objective_limit: float | None = None,
    two_step: bool = True,
    caps: Sequence[float] = (),
    weight_box: Sequence[float] | None = None,
    time_limit: float | None = None,
    data_tol: float = 1e-7,
    pi_min: float = 1e-7,
    presolve: bool = True,
    obbt: bool = False,
    params: Mapping[str, Any] | None = None,
    entropy: str = "log",
) -> GlobalBoundResult:
    r"""Lower bound on the state entropy of generators with at most ``k`` states, by SCIP global optimization.

    Builds the coupled generator equations (see the module docstring) for ``k`` states, with the two-step flows
    when ``two_step`` is set and ``bidir`` carries the bidirectional edge chain, and minimizes the state entropy
    with SCIP. Generators with fewer than ``k`` states are covered (their missing states get weight 0). The
    weights are sorted, so the optional ``caps`` (valid caps on the total weight of the ``j`` heaviest states of
    any generator, e.g. those of :func:`~sofic.generators.generator_caps.generator_coverage_bound`) become
    linear cuts. Each entropy term is evaluated at :math:`\max(\pi_w, \text{pi\_min})`, which overestimates it by at
    most :math:`\text{pi\_min} \log_2(1/\text{pi\_min})`; ``slack`` (``k`` times that) is subtracted. With
    ``entropy="chords"`` it is replaced by its chords, refined at the minimizer as in the module docstring, and
    ``slack`` is 0.

    ``weight_box`` ``(lo0, hi0, lo1, hi1)`` confines the two heaviest weights to
    :math:`\text{lo0} \le \pi_0 \le \text{hi0}` and :math:`\text{lo1} \le \pi_1 \le \text{hi1}`. The result then
    speaks only for generators whose two heaviest weights lie in the box, and boxes covering the region those
    weights can take, each solved alone, bound every generator with at most ``k`` states where one solve over
    the whole region may not finish.

    ``objective_limit`` (e.g. the entropy of a verified generator) lets SCIP prune everything above it; when it
    then reports ``"infeasible"``, no generator with at most ``k`` states has entropy below
    ``objective_limit - slack``. ``time_limit`` (seconds, over all chord rounds) stops SCIP early; the dual bound
    reached is still valid.
    The result is numerical, not a certificate, and says nothing about generators with more than ``k`` states;
    see :class:`GlobalBoundResult`. ``entropy="chords", presolve=False`` is the second opinion for a decisive
    "infeasible" or "optimal" (see the module docstring); ``params`` sets further SCIP parameters, e.g.
    ``{"numerics/feastol": 1e-9}``.

    Requires PySCIPOpt (``pip install sofic[global]``).
    """
    _check_entropy(entropy)
    scip = _pyscipopt()
    start = time.monotonic()
    problem = bidir if isinstance(bidir, _GeneratorProblem) else _GeneratorProblem(bidir)
    lifted = problem.lifted
    P = lifted.plus.T @ (problem.p_pair[:, None] * lifted.minus)
    P = P / P.sum()
    Pe, fwd, rev = np.asarray(problem.Pe, float), np.asarray(problem.F) > 0, np.asarray(problem.G) > 0
    pp, pm = np.asarray(problem.p_plus, float), np.asarray(problem.p_minus, float)
    na, nb, ns = P.shape[0], P.shape[1], Pe.shape[1]
    Pe2 = _two_step_law(problem) if two_step else None
    W, X, A, B = range(k), range(ns), range(na), range(nb)
    quicksum = scip.quicksum

    def build(grids: list[list[float]] | None) -> tuple[Any, list[Any], Callable[[Any], Any]]:
        m = scip.Model()
        m.hideOutput()
        _configure(m, scip, presolve, obbt, params)

        def data_eq(lhs: Any, rhs: float) -> None:
            m.addCons(lhs <= rhs + data_tol)
            m.addCons(lhs >= rhs - data_tol)

        pi = {w: m.addVar(lb=0, ub=1) for w in W}
        Q = {(w, a): m.addVar(lb=0, ub=1) for w in W for a in A}
        R = {(w, b): m.addVar(lb=0, ub=1) for w in W for b in B}
        Y = {(w, a): m.addVar(lb=0, ub=float(pp[a])) for w in W for a in A}
        Z = {(w, b): m.addVar(lb=0, ub=float(pm[b])) for w in W for b in B}
        F = {(w, x, v): m.addVar(lb=0, ub=1) for w in W for x in X for v in W}
        FQ = {(w, x, v, a): m.addVar(lb=0, ub=1) for w in W for x in X for v in W for a in A}

        m.addCons(quicksum(pi.values()) == 1)
        for w in W:
            m.addCons(quicksum(Q[w, a] for a in A) == 1)
            m.addCons(quicksum(R[w, b] for b in B) == 1)
            m.addCons(quicksum(Y[w, a] for a in A) == pi[w])
            m.addCons(quicksum(Z[w, b] for b in B) == pi[w])
            for a in A:
                m.addCons(Y[w, a] == pi[w] * Q[w, a])
            for b in B:
                m.addCons(Z[w, b] == pi[w] * R[w, b])
            m.addCons(quicksum(F[w, x, v] for x in X for v in W) == pi[w])
            m.addCons(quicksum(F[u, x, w] for u in W for x in X) == pi[w])
            if w + 1 < k:
                m.addCons(pi[w] >= pi[w + 1])
        for w in W:
            for x in X:
                for v in W:
                    m.addCons(quicksum(FQ[w, x, v, a] for a in A) == F[w, x, v])
                    for a in A:
                        m.addCons(FQ[w, x, v, a] == F[w, x, v] * Q[w, a])
        for a in A:
            data_eq(quicksum(Y[w, a] for w in W), float(pp[a]))
        for b in B:
            data_eq(quicksum(Z[w, b] for w in W), float(pm[b]))
        for a in A:
            for b in B:
                data_eq(quicksum(Y[w, a] * R[w, b] for w in W), float(P[a, b]))
                data_eq(quicksum(Q[w, a] * Z[w, b] for w in W), float(P[a, b]))
        for a in A:
            for x in X:
                for b in B:
                    data_eq(quicksum(FQ[w, x, v, a] * R[v, b] for w in W for v in W), float(Pe[a, x, b]))
        for v in W:  # forward stationarity: S+_1 is a function of (S+_0, X_0)
            for a2 in A:
                src = [(a, x) for a in A for x in X if fwd[a, x, a2]]
                m.addCons(Y[v, a2] == quicksum(FQ[w, x, v, a] for a, x in src for w in W))
        for w in W:  # reverse consistency: S-_0 is a function of (X_0, S-_1)
            for b in B:
                tgt = [(x, c) for x in X for c in B if rev[x, c, b]]
                m.addCons(Z[w, b] == quicksum(F[w, x, v] * R[v, c] for x, c in tgt for v in W))
        for j, cap in enumerate(list(caps)[:k]):
            m.addCons(quicksum(pi[w] for w in range(j + 1)) <= float(cap))
        if weight_box is not None:
            lo0, hi0, lo1, hi1 = (float(t) for t in weight_box)
            m.addCons(pi[0] >= lo0)
            m.addCons(pi[0] <= hi0)
            if k > 1:
                m.addCons(pi[1] >= lo1)
                m.addCons(pi[1] <= hi1)
        if Pe2 is not None:
            V = {(w, x, v, y, u): m.addVar(lb=0, ub=1) for w in W for x in X for v in W for y in X for u in W}
            VQ = {(*key, a): m.addVar(lb=0, ub=1) for key in V for a in A}
            for w in W:
                for x in X:
                    for v in W:
                        m.addCons(quicksum(V[w, x, v, y, u] for y in X for u in W) == F[w, x, v])
                        for y in X:
                            for u in W:
                                # the hidden chain is Markov: Pr(w, x, v, y, u) pi_v = Pr(w, x, v) Pr(v, y, u)
                                m.addCons(V[w, x, v, y, u] * pi[v] == F[w, x, v] * F[v, y, u])
                                m.addCons(quicksum(VQ[w, x, v, y, u, a] for a in A) == V[w, x, v, y, u])
                                for a in A:
                                    m.addCons(VQ[w, x, v, y, u, a] == V[w, x, v, y, u] * Q[w, a])
            for v in W:
                for y in X:
                    for u in W:
                        m.addCons(quicksum(V[w, x, v, y, u] for w in W for x in X) == F[v, y, u])
            for x in X:
                for y in X:
                    for a in A:
                        for b in B:
                            data_eq(
                                quicksum(VQ[w, x, v, y, u, a] * R[u, b] for w in W for v in W for u in W),
                                float(Pe2[x, y, a, b]),
                            )
        weights = [pi[w] for w in W]
        m.setObjective(quicksum(_entropy_terms(m, scip, weights, grids, pi_min)), "minimize")

        def read(sol: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            pi_v = np.clip([m.getSolVal(sol, pi[w]) for w in W], 0, None)
            Q_v = np.clip([[m.getSolVal(sol, Q[w, a]) for a in A] for w in W], 0, None)
            R_v = np.clip([[m.getSolVal(sol, R[w, b]) for b in B] for w in W], 0, None)
            F_v = np.clip([[[m.getSolVal(sol, F[w, x, v]) for v in W] for x in X] for w in W], 0, None)
            K_v = F_v / np.maximum(F_v.sum(axis=(1, 2), keepdims=True), 1e-300)
            return pi_v / pi_v.sum(), Q_v, R_v, K_v

        return m, weights, read

    m, read, status, dual, nodes, rounds, gap = _solve(build, k, entropy, objective_limit, time_limit)
    slack = 0.0 if entropy == "chords" else k * pi_min * math.log2(1 / pi_min)
    primal, seed = None, None
    if m.getNSols() > 0:
        seed = read(m.getBestSol())
        primal = float(m.getPrimalbound() if entropy == "log" else sum(_entropy_term(x) for x in seed[0]))
    return GlobalBoundResult(
        k=k,
        status=status,
        lower=_lower(dual, status, objective_limit, slack),
        dual_bound=dual,
        slack=slack,
        primal=primal,
        seed=seed,
        nodes=nodes,
        seconds=time.monotonic() - start,
        two_step=Pe2 is not None,
        entropy=entropy,
        rounds=rounds,
        chord_gap=gap,
    )
