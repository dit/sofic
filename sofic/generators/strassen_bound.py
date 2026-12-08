r"""Strassen relaxation: a lower bound on the state entropy of one-sided generators with any number of states.

A reverse-sufficient generator is a finitely supported law :math:`\mu` on the simplex :math:`\Delta(S^-)` of beliefs
over the reverse causal states (:mod:`~sofic.generators.simplex_chains`). After a symbol :math:`x`, emitted with
probability :math:`m_x(y) = (y P_x) \mathbf{1}`, a belief :math:`y` moves to :math:`f_x(y) = y P_x / m_x(y)`, and the
generator reproduces the process exactly when each target is the barycenter of its successors. So :math:`\mu`
dominates its image :math:`\Phi(\mu) = \sum_x m_x \, (f_x)_\# \mu` in convex order, which by Strassen's theorem
:cite:`Strassen1965` is the existence of a martingale coupling of the two. For a concave :math:`U` on the simplex,
Jensen's inequality on the split of each target gives

.. math::

   \int (\mathcal{B} U - U) \, d\mu \ge 0, \qquad \mathcal{B} U(y) = \sum_x m_x(y) \, U(f_x(y)).

A *cut* is a concave piecewise-linear :math:`U(y) = \min_k (A_k \cdot y + b_k)`, written in homogeneous form so that
:math:`\mathcal{B} U(y) = \sum_x U(y P_x)`. The least entropy :math:`\H{\mu}` over laws with mean :math:`p(S^-)` that
pass a set of cuts bounds from below the state entropy of every reverse-sufficient generator, whatever its number of
states. :func:`strassen_lower_bound` computes it by cutting planes:

* the *master problem* puts one atom in each cell of the cuts' common refinement, on which every cut is affine.
  Merging the atoms of a cell keeps every cut (:math:`U` is affine there and :math:`\mathcal{B} U` superadditive) and
  lowers the entropy, so these laws reach the relaxation's minimum. Its constraints are linear in the cells' corner
  weights, and its objective is a sum of concave terms :math:`-w_C \log_2 w_C` of the cell masses. The default master
  (``master="concave"``) minimizes it by the branch and bound of :cite:`Falk1969` for separable concave programs: on
  a box of mass intervals each term is replaced by its chord, which lies below it, and HiGHS :cite:`Huangfu2018`
  solves the resulting LP for a lower bound on the box; the box is split on the term whose chord lies furthest below
  it at the LP's minimizer, the intervals are narrowed by bound reduction :cite:`Ryoo1996`, and the search stops at a
  relative gap of ``1e-10``. With ``master="sos2"`` each term is replaced instead by its chords on a grid of masses, so
  the master is a mixed-integer linear program with an SOS2 constraint per cell :cite:`Beale1970`, which SCIP
  :cite:`Achterberg2009` solves through PySCIPOpt :cite:`Maher2016` to a relative gap of ``1e-7``; each cell's grid
  gains the minimizer's mass until the chords meet the entropy there (to ``1e-9`` in all). Either way the master's
  dual bound is a lower bound. SCIP's spatial branch and bound on the logarithm itself proved optima above the
  relaxation's on some triangle sides;
* *separation* returns a cut that the master's minimizer fails: on the segment (two reverse causal states) the most
  violated hinge :math:`-(y_0 - t)_+`, which decides convex order there; on larger simplices the most violated ridge
  :math:`-(d \cdot y - t)_+` over fixed directions of the tangent space (180 in the plane on the triangle, and
  :math:`180 (m - 2)` on the sphere with :math:`m` causal states), then the Farkas dual of the martingale-coupling LP;
* the *certificate*: a minimizer that passes separation and the coupling LP is itself the law of a generator, so the
  bound is the one-sided value. ``certified`` also needs that master to have been solved (to optimality or to its
  relative gap) and the minimizer's entropy to come within ``1e-6`` of the bound; a master stopped at its time limit
  still gives a valid bound, but no certificate.

Each side starts from the canonical-heights cut of a known chain (from
:func:`~sofic.generators.simplex_chains.simplex_chain_search`), which is tight at the law of a minimal chain.
Forward-sufficient generators are the mirror image on :math:`\Delta(S^+)`, in reversed time.

Under the one-sided reduction (every minimal generator is reverse- or forward-sufficient), the smaller of the two
sides' bounds is a lower bound on the generative complexity :math:`C_g`. The reduction is open in general, so
:func:`~sofic.generators.generative_search.generative_model` reports the bounds beside its ``lower`` and never in it.
The relaxation, the separation, the cell merge, the chord refinement, the certificate and the heights cut are not from
the literature. On sides with at most three causal states the cells are clipped as polygons. On larger sides a cell is
the polytope cut out of the simplex by its halfspaces: the Chebyshev-center LP :cite:`Boyd2004` (Section 8.5.1) tests
it for an interior and gives the interior point from which Qhull :cite:`Barber1996` intersects the halfspaces for its
vertices. A part with no ball of radius ``1e-14`` inside, or fewer distinct vertices than causal states, is empty up
to rounding and is dropped. The cells are refined one cut at a time, and a cut that would give the master more than
``max_corners`` cell corners in all (its weight variables) is not added: the loop stops there. The bound is numerical:
HiGHS, SCIP and Qhull work to their own tolerances. Only the SOS2 master needs PySCIPOpt, an optional dependency
(``pip install sofic[global]``).
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import HalfspaceIntersection, QhullError

from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
from sofic.generators.coupled_generators import _GeneratorProblem
from sofic.generators.simplex_chains import SimplexChainResult, _entropy, _Side, _sides

__all__ = ["StrassenBoundResult", "strassen_lower_bound"]

# Sides with at most this many causal states have polygon cells, clipped edge by edge; larger sides have polytopes.
_POLYGON_STATES = 3
# A polytope part is dropped unless a ball of this radius fits inside it (in the tangent space of the simplex).
_MIN_RADIUS = 1e-14
# The default budget on the master's size: the number of cell corners, one weight variable each.
_MAX_CORNERS = 50_000
# A law fails separation when some cut's integral is below -_SEP_TOL.
_SEP_TOL = 1e-8
# Each master's attempts after an LP error: (shortcut, SCIP's feasibility tolerance, numerics emphasis).
_ATTEMPTS = ((True, 1e-9, False), (False, 1e-9, False), (False, 1e-8, True), (False, 1e-7, True))
# SCIP's relative gap on each master, and the concave master's.
_GAP = 1e-7
_CONCAVE_GAP = 1e-10
# The masses where each cell's chords of -w log2 w start, and how far below the entropy they may stay at the minimizer.
_GRID = (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 1.0)
_CHORD_TOL = 1e-9
# A certified minimizer's entropy is within this of the bound, on a master SCIP solved (to its gap limit at most).
_CERT_TOL = 1e-6
_SOLVED = ("optimal", "gaplimit")
# Ridge directions tried on the triangle before the coupling LP's Farkas cut.
_DIRECTIONS = 180


@dataclass(frozen=True)
class StrassenBoundResult:
    """Outcome of :func:`strassen_lower_bound` on one side.

    ``lower`` bounds the state entropy of every generator that is sufficient on ``side`` (``"reverse"``: each
    generator state's future is the mixture of the reverse causal states' futures under its belief; ``"forward"``: the
    mirror image), whatever its number of states. It is the best dual bound over the masters solved.
    ``certified`` is set when the last master was solved (status ``"optimal"``, or ``"gaplimit"`` at its relative
    gap), its minimizer passed separation and the martingale-coupling LP, and the minimizer's entropy ``value`` came
    within ``1e-6`` of ``lower``; the side's one-sided value then lies in ``[lower, value]``. ``atoms`` and
    ``weights`` describe that minimizer (``None`` when no master returned a solution). ``cuts`` counts the cuts in the
    last master, ``stop`` says why the loop ended (``"passes separation"``, ``"cut cap"``, ``"time"``,
    ``"repeated cut"``, ``"size budget"``, ``"master error"`` or ``"no solution"``), ``status`` is the last master's
    status, and ``log`` has one entry per master, with its cells and their corners.
    """

    side: str
    lower: float
    certified: bool
    value: float | None
    cuts: int
    stop: str
    status: str
    seconds: float
    atoms: np.ndarray | None
    weights: np.ndarray | None
    log: tuple[dict[str, Any], ...]


def _pyscipopt() -> Any:
    try:
        import pyscipopt
    except ImportError as exc:
        raise ImportError("strassen_lower_bound needs PySCIPOpt; install it with `pip install sofic[global]`") from exc
    return pyscipopt


# --- cuts ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Cut:
    """``U(y) = min_k (A[k] . y + b[k] (1 . y))``, concave and piecewise linear; homogeneous, so ``BU`` is a sum."""

    A: np.ndarray
    b: np.ndarray
    kind: str = "lp"

    def U(self, Y: np.ndarray) -> np.ndarray:
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return np.min(Y @ self.A.T + np.outer(Y.sum(axis=1), self.b), axis=1)

    def BU(self, P: np.ndarray, Y: np.ndarray) -> np.ndarray:
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        return np.sum([self.U(Y @ P[x]) for x in range(P.shape[0])], axis=0)

    def gain(self, P: np.ndarray, S: np.ndarray, w: np.ndarray) -> float:
        """The integral of ``BU - U`` against the law; negative when the law fails the cut."""
        return float(np.asarray(w, dtype=float) @ (self.BU(P, S) - self.U(S)))


def _ridge(d: np.ndarray, t: float, kind: str = "ridge") -> _Cut:
    """``U(y) = -(d . y - t)_+ = min(0, t - d . y)`` on the simplex."""
    d = np.asarray(d, dtype=float)
    return _Cut(np.vstack([np.zeros_like(d), -d]), np.array([0.0, float(t)]), kind)


def _hinge(t: float) -> _Cut:
    """The hinge with crease ``t`` on the segment: ``-(y_0 - t)_+`` for ``t >= 1/2`` and ``-(t - y_0)_+`` below. The
    two differ by an affine function, which every law with the mean passes with equality, and this one keeps its terms
    of size ``min(t, 1 - t)``."""
    if t >= 0.5:
        return _ridge(np.array([1.0, 0.0]), t, "hinge")
    return _ridge(np.array([-1.0, 0.0]), -t, "hinge")


def _prune(cut: _Cut, points: np.ndarray, tol: float = 1e-12) -> _Cut:
    """Drop the pieces that are least at none of the points."""
    V = points @ cut.A.T + np.outer(points.sum(axis=1), cut.b)
    keep = np.flatnonzero((V.min(axis=1, keepdims=True) + tol >= V).any(axis=0))
    return _Cut(cut.A[keep], cut.b[keep], cut.kind)


def _same_crease(a: _Cut, b: _Cut, tol: float = 1e-9) -> bool:
    """Two ridges with the same crease, which a correct master never asks for twice."""
    if len(a.b) != 2 or len(b.b) != 2 or "lp" in (a.kind, b.kind) or a.A.shape != b.A.shape:
        return False
    return bool(np.abs(a.A - b.A).max() < tol and abs(a.b[1] - b.b[1]) < tol)


# --- separation ---------------------------------------------------------------------------------------------------


def _push(P: np.ndarray, S: np.ndarray, w: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Atoms ``(Y, nu)`` of the image law for the law with atoms ``S`` and weights ``w``."""
    Y, nu = [], []
    for s, wi in zip(S, w, strict=True):
        if wi <= 0:
            continue
        for x in range(P.shape[0]):
            z = s @ P[x]
            mass = float(z.sum())
            if mass > tol:
                Y.append(z / mass)
                nu.append(wi * mass)
    return np.array(Y, dtype=float).reshape(-1, S.shape[1]), np.array(nu, dtype=float)


def _coupling_feasible(P: np.ndarray, S: np.ndarray, w: np.ndarray) -> bool:
    """Whether a martingale coupling carries the image law onto the law: each target split onto the atoms with the
    target as its barycenter, and each atom receiving its weight."""
    Y, nu = _push(P, S, w)
    K, N, m = len(Y), len(S), S.shape[1]
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for k in range(K):
        for c in range(-1, m):
            rows += [r] * N
            cols += range(k * N, (k + 1) * N)
            vals += [1.0] * N if c < 0 else list(S[:, c])
            rhs.append(nu[k] if c < 0 else nu[k] * Y[k, c])
            r += 1
    for i in range(N):
        rows += [r] * K
        cols += range(i, K * N, N)
        vals += [1.0] * K
        rhs.append(float(w[i]))
        r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, K * N)).tocsr()
    res = linprog(np.zeros(K * N), A_eq=A, b_eq=np.array(rhs), bounds=(0, None), method="highs")
    return res.status == 0


def _separate_lp(P: np.ndarray, S: np.ndarray, w: np.ndarray, tol: float = _SEP_TOL) -> _Cut | None:
    """The cut from the Farkas dual of the coupling LP (one piece per target, pruned), or ``None`` if the law passes."""
    Y, nu = _push(P, S, w)
    K, N, m = len(Y), len(S), S.shape[1]
    n_var = K + K * m + N
    c = np.concatenate([nu, (nu[:, None] * Y).ravel(), np.asarray(w, dtype=float)])
    rows, cols, vals = [], [], []
    row = 0
    for k in range(K):
        for i in range(N):
            rows += [row] * (m + 2)
            cols += [k, *range(K + k * m, K + (k + 1) * m), K + K * m + i]
            vals += [-1.0, *(-S[i]), -1.0]
            row += 1
    A_ub = coo_matrix((vals, (rows, cols)), shape=(row, n_var)).tocsr()
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(row), bounds=(-1, 1), method="highs")
    if res.status != 0 or res.fun >= -tol:
        return None
    return _prune(_Cut(res.x[K : K + K * m].reshape(K, m), res.x[:K], "lp"), np.vstack([S, Y]))


def _projected_test(a: np.ndarray, wa: np.ndarray, b: np.ndarray, wb: np.ndarray) -> tuple[float, float]:
    """The least ``D(t) = int (y - t)_+ da - int (y - t)_+ db`` over ``t`` for one-dimensional laws with equal means,
    and its ``t``: ``D`` is piecewise linear with breakpoints at the atoms."""
    ts = np.unique(np.concatenate([a, b]))
    D = np.maximum(a[None, :] - ts[:, None], 0.0) @ wa - np.maximum(b[None, :] - ts[:, None], 0.0) @ wb
    j = int(np.argmin(D))
    return float(D[j]), float(ts[j])


def _tangent(m: int) -> np.ndarray:
    """An orthonormal basis of the simplex's tangent space ``1 . y = 0``, as columns."""
    return np.linalg.svd(np.eye(m) - 1.0 / m)[0][:, : m - 1]


def _directions(m: int) -> list[np.ndarray]:
    """Ridge directions in the tangent space: 180 equally spaced in the plane on the triangle, and above it
    ``180 (m - 2)`` fixed points of the sphere (a seeded Gaussian sample, normalized)."""
    if m <= 2:
        return [np.eye(m)[0]]
    basis = _tangent(m)
    if m == 3:
        angles = np.linspace(0.0, 2 * np.pi, _DIRECTIONS, endpoint=False)
        return [basis @ np.array([math.cos(t), math.sin(t)]) for t in angles]
    G = np.random.default_rng(m).standard_normal((_DIRECTIONS * (m - 2), m - 1))
    return list((G / np.linalg.norm(G, axis=1, keepdims=True)) @ basis.T)


def _separate(P: np.ndarray, S: np.ndarray, w: np.ndarray, tol: float = _SEP_TOL) -> _Cut | None:
    """A cut the law fails, or ``None``: the most violated hinge on the segment, which decides convex order there;
    on the triangle the most violated ridge over the sampled directions, then the coupling LP's Farkas cut."""
    Y, nu = _push(P, S, w)
    m = S.shape[1]
    best: tuple[float, np.ndarray | None, float] = (0.0, None, 0.0)
    for d in _directions(m):
        value, t = _projected_test(S @ d, np.asarray(w, dtype=float), Y @ d, nu)
        if value < best[0]:
            best = (value, d, t)
    if best[0] < -tol and best[1] is not None:
        return _hinge(best[2]) if m == 2 else _ridge(best[1], best[2])
    return None if m <= 2 else _separate_lp(P, S, w, tol)


def _heights_cut(P: np.ndarray, S: np.ndarray, pi: np.ndarray, T: np.ndarray) -> _Cut | None:
    """The cut of the canonical heights ``h = -Z g`` of a chain (``Z`` its fundamental matrix, ``g`` the entropy's
    gradient at ``pi``): the least of the planes above the lifted atoms ``(S_i, h_i)``, one supporting each atom and
    each target. It is tight at ``pi`` when ``pi`` is a minimal chain's law."""
    N = len(S)
    M = T.sum(axis=0)
    g = -(np.log2(pi) + 1.0 / math.log(2.0))
    h = -(np.linalg.inv(np.eye(N) - M + np.outer(np.ones(N), pi)) @ g)
    points = list(S)
    for s in S:
        for x in range(P.shape[0]):
            z = s @ P[x]
            if z.sum() > 1e-12:
                points.append(z / z.sum())
    planes = []
    for z in points:
        res = linprog(z, A_ub=-S, b_ub=-h, bounds=(None, None), method="highs")
        if res.status == 0:
            planes.append(res.x)
    if not planes:
        return None
    A = np.unique(np.round(np.array(planes), 12), axis=0)
    # less a linear function and scaled, the cut is the same constraint on laws with the mean; slopes of size 1 keep
    # SCIP's LPs conditioned like the hinges' (the raw heights made them fail)
    A = A - A.mean(axis=0)
    A = A / max(float(np.abs(A).max()), 1e-12)
    return _prune(_Cut(A, np.zeros(len(A)), "heights"), np.array(points), tol=1e-10)


# --- cells and the master problem ---------------------------------------------------------------------------------


def _clip(poly: np.ndarray, g: np.ndarray, tol: float = 1e-13) -> np.ndarray:
    """The part of a convex polygon (vertex rows in cyclic order, points of the simplex) where ``g . y <= 0``."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ga, gb = float(g @ a), float(g @ b)
        if ga <= tol:
            out.append(a)
        if (ga < -tol and gb > tol) or (ga > tol and gb < -tol):
            out.append(a + (b - a) * (ga / (ga - gb)))
    unique: list[np.ndarray] = []
    for v in out:
        if not any(np.abs(v - u).max() < 1e-12 for u in unique):
            unique.append(v)
    return np.array(unique).reshape(-1, poly.shape[1])


def _size(poly: np.ndarray) -> float:
    if len(poly) < poly.shape[1]:
        return 0.0
    if poly.shape[1] == 2:
        return float(poly[:, 0].max() - poly[:, 0].min())
    Q = poly[:, 1:] - poly[0, 1:]
    return float(0.5 * abs(sum(Q[i, 0] * Q[i + 1, 1] - Q[i + 1, 0] * Q[i, 1] for i in range(len(Q) - 1))))


def _refine(
    cells: list[tuple[np.ndarray, dict[int, int]]], cut: _Cut, j: int
) -> list[tuple[np.ndarray, dict[int, int]]]:
    """Split every cell (vertices, {cut index: piece}) so that cut ``j`` is affine on each part. A part is kept however
    thin: a crease that passes near a vertex leaves a sliver there, and without it the master loses the vertex atom."""
    out = []
    for V, active in cells:
        values = V @ cut.A.T + cut.b[None, :]
        common = np.flatnonzero((values <= values.min(axis=1, keepdims=True) + 1e-13).all(axis=0))
        if len(common):
            out.append((V, {**active, j: int(common[0])}))
            continue
        for k in range(len(cut.b)):
            poly = V
            for k2 in range(len(cut.b)):
                if k2 != k and len(poly):
                    poly = _clip(poly, (cut.A[k] - cut.A[k2]) + (cut.b[k] - cut.b[k2]))
            if len(poly) and _size(poly) > 0.0:
                out.append((poly, {**active, j: k}))
    return out


def _polytope(H: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The cell ``{y in the simplex : H y <= 0}`` as its vertices and the rows of ``H`` that bound it, or ``None`` when
    no ball of radius ``_MIN_RADIUS`` fits inside or it has fewer distinct vertices than the simplex. In the tangent
    space the Chebyshev-center LP finds the largest ball, and Qhull intersects the halfspaces from its center."""
    m = H.shape[1]
    basis, center = _tangent(m), np.full(m, 1.0 / m)
    normals, offsets = H @ basis, H @ center
    norms = np.linalg.norm(normals, axis=1)
    flat = norms <= 1e-14
    if (offsets[flat] > 0.0).any():
        return None
    H, normals, offsets, norms = H[~flat], normals[~flat], offsets[~flat], norms[~flat]
    res = linprog(
        np.concatenate([np.zeros(m - 1), [-1.0]]),
        A_ub=np.column_stack([normals, norms]),
        b_ub=-offsets,
        bounds=[(None, None)] * (m - 1) + [(0.0, None)],
        method="highs",
    )
    if res.status != 0 or res.x[-1] <= _MIN_RADIUS:
        return None
    try:
        hull = HalfspaceIntersection(np.column_stack([normals, offsets]), res.x[:-1])
    except QhullError:
        return None
    V = np.clip(center + hull.intersections @ basis.T, 0.0, None)
    V /= V.sum(axis=1, keepdims=True)
    unique: list[np.ndarray] = []
    for v in V:
        if not any(np.abs(v - u).max() < 1e-12 for u in unique):
            unique.append(v)
    if len(unique) < m:
        return None
    # not hull.dual_vertices: SciPy builds it from the dual facets, which are ragged at a vertex on more than m - 1 facets
    return np.array(unique), H[np.unique(np.concatenate(hull.dual_facets))]


def _refine_polytopes(
    cells: list[tuple[np.ndarray, dict[int, int], np.ndarray]], cut: _Cut, j: int
) -> list[tuple[np.ndarray, dict[int, int], np.ndarray]]:
    """:func:`_refine` for polytope cells ``(vertices, {cut index: piece}, halfspaces)``. A piece that some other piece
    undercuts at every corner is least nowhere on the cell; each other piece's part comes from :func:`_polytope`."""
    out = []
    for V, active, H in cells:
        values = V @ cut.A.T + cut.b[None, :]
        common = np.flatnonzero((values <= values.min(axis=1, keepdims=True) + 1e-13).all(axis=0))
        if len(common):
            out.append((V, {**active, j: int(common[0])}, H))
            continue
        for k in range(len(cut.b)):
            if (values < values[:, [k]]).all(axis=0).any():
                continue
            G = (cut.A[k] - np.delete(cut.A, k, axis=0)) + (cut.b[k] - np.delete(cut.b, k))[:, None]
            part = _polytope(np.vstack([H, G]))
            if part is not None:
                out.append((part[0], {**active, j: k}, part[1]))
    return out


_CellState = list[tuple[np.ndarray, dict[int, int], np.ndarray | None]]


def _initial_cells(m: int) -> _CellState:
    return [(np.eye(m), {}, -np.eye(m))]


def _refine_cells(cells: _CellState, cut: _Cut, j: int, polytopes: bool) -> _CellState:
    if polytopes:
        return _refine_polytopes(cells, cut, j)  # type: ignore[arg-type]
    return [(V, active, None) for V, active in _refine([(V, active) for V, active, _ in cells], cut, j)]


def _corners(cells: _CellState) -> int:
    return sum(len(V) for V, _, _ in cells)


def _cells(m: int, cuts: Sequence[_Cut], *, polytopes: bool | None = None) -> list[tuple[np.ndarray, dict[int, int]]]:
    """The cells of the cuts' common refinement, as ``(vertices, {cut index: piece})``: polygons on at most
    ``_POLYGON_STATES`` causal states and polytopes above, unless ``polytopes`` says otherwise."""
    use = m > _POLYGON_STATES if polytopes is None else polytopes
    cells = _initial_cells(m)
    for j, cut in enumerate(cuts):
        cells = _refine_cells(cells, cut, j, use)
    return [(V, active) for V, active, _ in cells]


def _entropy_term(w: float) -> float:
    """``-w log2 w``, zero at zero."""
    return -w * math.log2(w) if w > 0 else 0.0


def _master_model(
    scip: Any,
    P: np.ndarray,
    p: np.ndarray,
    cuts: Sequence[_Cut],
    cells: list[tuple[np.ndarray, dict[int, int]]],
    grids: list[list[float]],
    *,
    shortcut: bool,
    feastol: float,
    numerics: bool,
    time_limit: float,
) -> tuple[Any, list[list[Any]]]:
    """The master's SOS2 program on the cells, with each cell's entropy term replaced by its chords on that cell's
    grid; returns the model and the weights of the cells' corners."""
    m, X = len(p), P.shape[0]
    model = scip.Model()
    model.hideOutput()
    model.setParam("numerics/feastol", feastol)
    model.setParam("limits/gap", _GAP)
    model.setParam("limits/time", min(max(float(time_limit), 0.1), 1e20))
    if numerics:
        model.setEmphasis(scip.SCIP_PARAMEMPHASIS.NUMERICS)
    quicksum = scip.quicksum
    lam = [[model.addVar(lb=0, ub=1) for _ in range(len(V))] for V, _ in cells]
    for c in range(m):
        mean = quicksum(float(V[r, c]) * lam[C][r] for C, (V, _) in enumerate(cells) for r in range(len(V)))
        model.addCons(mean == float(p[c]))
    chords = []
    for row, grid in zip(lam, grids, strict=True):
        mu = [model.addVar(lb=0, ub=1) for _ in grid]
        model.addCons(quicksum(mu) == 1)
        model.addCons(quicksum(row) == quicksum(g * v for g, v in zip(grid, mu, strict=True)))
        model.addConsSOS2(mu)
        chords += [_entropy_term(g) * v for g, v in zip(grid, mu, strict=True)]
    images = [[V @ P[x] for x in range(X)] for V, _ in cells]
    for j, cut in enumerate(cuts):
        A, b = cut.A, cut.b
        big = float(np.abs(A + b[:, None]).max()) + 1e-9
        terms = []
        for C, (V, active) in enumerate(cells):
            k0 = active[j]
            terms.append(-quicksum((float(A[k0] @ V[r]) + float(b[k0])) * lam[C][r] for r in range(len(V))))
            for x in range(X):
                Z = images[C][x]
                if not Z.any():
                    continue
                coefs = Z @ A.T + np.outer(Z.sum(axis=1), b)
                common = np.flatnonzero((coefs <= coefs.min(axis=1, keepdims=True) + 1e-13).all(axis=0))
                if shortcut and len(common):
                    k = int(common[0])
                    terms.append(quicksum(float(coefs[r, k]) * lam[C][r] for r in range(len(V))))
                    continue
                t = model.addVar(lb=-big, ub=big)
                for k in range(len(b)):
                    model.addCons(t <= quicksum(float(coefs[r, k]) * lam[C][r] for r in range(len(V))))
                terms.append(t)
        model.addCons(quicksum(terms) >= 0)
    model.setObjective(quicksum(chords), "minimize")
    return model, lam


def _master(
    P: np.ndarray,
    p: np.ndarray,
    cuts: Sequence[_Cut],
    *,
    time_limit: float,
    cells: list[tuple[np.ndarray, dict[int, int]]] | None = None,
) -> dict[str, Any]:
    """The least entropy over laws with one atom per cell, mean ``p`` and every cut passed, by SCIP. ``cells`` are the
    cuts' cells when the caller has them (:func:`_cells` otherwise).

    Each round solves the SOS2 program on the chords and adds each cell's mass in the minimizer to its grid, until the
    chords meet the entropy at the minimizer to ``_CHORD_TOL``; every round's dual bound is a lower bound. With the
    shortcut, a pushforward term is one linear expression when one piece of the cut is least at the images of all the
    cell's corners (then it is least on the whole image); otherwise, and always without it, a variable below every
    piece. A round that fails, with an LP error or with an infeasible verdict (a numerical failure: the side's
    ε-machine law passes every valid cut), is solved again in the time left with the next settings in ``_ATTEMPTS``,
    which the later rounds keep: without the shortcut, then with SCIP's numerics emphasis and the feasibility
    tolerance relaxed to 1e-8 and to 1e-7. When they run out, the master keeps its last solved round, if any.
    """
    scip = _pyscipopt()
    cells = _cells(len(p), cuts) if cells is None else cells
    grids = [list(_GRID) for _ in cells]
    start = time.monotonic()
    out: dict[str, Any] = {"status": "unsolved", "dual": -math.inf, "cells": len(cells), "seconds": 0.0}
    attempt = 0
    while True:
        left = time_limit - (time.monotonic() - start)
        if left <= 0 and "atoms" in out:
            break
        shortcut, feastol, numerics = _ATTEMPTS[attempt]
        model, lam = _master_model(
            scip, P, p, cuts, cells, grids, shortcut=shortcut, feastol=feastol, numerics=numerics, time_limit=left
        )
        try:
            model.optimize()
            failure = "SCIP: the master is infeasible" if model.getStatus() in ("infeasible", "inforunbd") else None
        except Exception as exc:  # noqa: BLE001 - SCIP raises a plain Exception on an LP error
            failure = str(exc)
        if failure is not None:
            if attempt + 1 < len(_ATTEMPTS) and time.monotonic() - start < time_limit:
                attempt += 1
                continue
            if "atoms" in out:
                break
            return {"status": f"error: {failure}"[:200], "dual": -math.inf, "cells": len(cells), "seconds": 0.0}
        status = str(model.getStatus())
        dual = max(out["dual"], float(model.getDualbound()))
        out.update(status=status, dual=dual, seconds=time.monotonic() - start)
        if model.getNSols() == 0:
            break
        sol = model.getBestSol()
        lams = [np.array([model.getSolVal(sol, v) for v in row]) for row in lam]
        W = np.clip([lc.sum() for lc in lams], 0.0, 1.0)
        atoms = np.array([lc @ V for lc, (V, _) in zip(lams, cells, strict=True)])
        keep = W > 1e-11
        S = np.clip(atoms[keep], 0.0, None)
        S /= S.sum(axis=1, keepdims=True)
        weights = W[keep] / W[keep].sum()
        out.update(atoms=S, weights=weights, primal=_entropy(weights))
        gaps = [
            _entropy_term(w) - np.interp(w, g, [_entropy_term(x) for x in g]) for w, g in zip(W, grids, strict=True)
        ]
        if status not in _SOLVED or sum(gaps) <= _CHORD_TOL:
            break
        for C, gap in enumerate(gaps):
            if gap > _CHORD_TOL / len(cells):
                grids[C] = sorted({*grids[C], float(W[C])})
    return out


@dataclass(frozen=True)
class _MasterLP:
    """The master's constraints over the corner weights, then the cell masses, then a variable for each pushforward
    term that no single piece covers, in :func:`scipy.optimize.linprog`'s form; ``mass`` indexes the masses."""

    A_eq: Any
    b_eq: np.ndarray
    A_ub: Any
    b_ub: np.ndarray
    bounds: np.ndarray
    mass: np.ndarray
    corners: list[np.ndarray]


def _master_lp(
    P: np.ndarray, p: np.ndarray, cuts: Sequence[_Cut], cells: list[tuple[np.ndarray, dict[int, int]]]
) -> _MasterLP:
    """The constraints of :func:`_master_model` as one LP: the mean, each cell's mass as the sum of its corner
    weights, and per cut the integral of ``BU - U`` at least zero, a pushforward term as one linear expression when
    one piece is least at the images of all the cell's corners and otherwise as a variable below every piece."""
    m, X = len(p), P.shape[0]
    start = np.cumsum([0] + [len(V) for V, _ in cells])
    n_lam, n_cells = int(start[-1]), len(cells)
    corners = [np.arange(start[C], start[C + 1]) for C in range(n_cells)]
    eq: tuple[list[int], list[int], list[float]] = ([], [], [])
    ub: tuple[list[int], list[int], list[float]] = ([], [], [])

    def put(entries: tuple[list[int], list[int], list[float]], row: int, cols: Any, vals: Any) -> None:
        cols, vals = np.atleast_1d(cols), np.broadcast_to(np.asarray(vals, dtype=float), np.shape(np.atleast_1d(cols)))
        entries[0].extend([row] * len(cols))
        entries[1].extend(int(c) for c in cols)
        entries[2].extend(float(v) for v in vals)

    for c in range(m):
        for C, (V, _) in enumerate(cells):
            put(eq, c, corners[C], V[:, c])
    for C in range(n_cells):
        put(eq, m + C, [n_lam + C], 1.0)
        put(eq, m + C, corners[C], -1.0)
    bounds = [(0.0, 1.0)] * (n_lam + n_cells)
    n_ub = 0
    images = [[V @ P[x] for x in range(X)] for V, _ in cells]
    for j, cut in enumerate(cuts):
        A, b = cut.A, cut.b
        big = float(np.abs(A + b[:, None]).max()) + 1e-9
        row, n_ub = n_ub, n_ub + 1
        for C, (V, active) in enumerate(cells):
            k0 = active[j]
            put(ub, row, corners[C], V @ A[k0] + b[k0])
            for x in range(X):
                Z = images[C][x]
                if not Z.any():
                    continue
                coefs = Z @ A.T + np.outer(Z.sum(axis=1), b)
                common = np.flatnonzero((coefs <= coefs.min(axis=1, keepdims=True) + 1e-13).all(axis=0))
                if len(common):
                    put(ub, row, corners[C], -coefs[:, int(common[0])])
                    continue
                t = len(bounds)
                bounds.append((-big, big))
                put(ub, row, [t], -1.0)
                for k in range(len(b)):
                    put(ub, n_ub, [t], 1.0)
                    put(ub, n_ub, corners[C], -coefs[:, k])
                    n_ub += 1
    n_var = len(bounds)
    A_eq = coo_matrix((eq[2], (eq[0], eq[1])), shape=(m + n_cells, n_var)).tocsr()
    A_ub = coo_matrix((ub[2], (ub[0], ub[1])), shape=(n_ub, n_var)).tocsr()
    b_eq = np.concatenate([np.asarray(p, dtype=float), np.zeros(n_cells)])
    return _MasterLP(A_eq, b_eq, A_ub, np.zeros(n_ub), np.array(bounds), n_lam + np.arange(n_cells), corners)


def _chords(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slopes and intercepts of the chords of ``-w log2 w`` on the intervals ``[lo, hi]`` (flat on a point)."""
    f_lo, f_hi = np.array([_entropy_term(w) for w in lo]), np.array([_entropy_term(w) for w in hi])
    width = hi - lo
    slope = np.where(width > 0, (f_hi - f_lo) / np.where(width > 0, width, 1.0), 0.0)
    return slope, f_lo - slope * lo


def _concave_minimize(
    lp: _MasterLP, *, time_limit: float, gap: float = _CONCAVE_GAP, reduce: bool = True
) -> dict[str, Any]:
    """The least ``sum_C -W_C log2 W_C`` over the masses ``W = x[lp.mass]`` of the points ``x`` of the LP, by the
    branch and bound of :cite:`Falk1969` for separable concave programs, each node an LP solved by HiGHS
    :cite:`Huangfu2018`. The masses of a point are a law's weights: its entropy is taken on them normalized to sum
    to one, which the LP's tolerances can leave off by about ``1e-10``.

    A node is a box of mass intervals. On it each term is replaced by its convex envelope there, its chord, and the
    LP's minimum is a lower bound on the node; the LP's minimizer is a point of the LP, so its entropy is an upper
    bound. The node with the least bound is split first, on the mass whose chord lies furthest below its term at the
    minimizer, at the minimizer's mass (at the interval's midpoint when that is within ``1e-9`` of an end). The
    intervals start from the least and largest feasible mass, by two LPs per mass. With ``reduce`` each node's box
    is tightened by its LP's reduced costs: a mass at a bound with marginal ``mu`` moves at most
    ``(best - bound) / mu`` from it in a point that beats the best entropy (bound reduction in the sense of
    :cite:`Ryoo1996`), since the chords lie below the terms on the box. A node whose bound reaches the best entropy
    is dropped.

    The search stops when the least open bound comes within the relative ``gap`` of the best entropy, or at
    ``time_limit``; ``dual`` is that bound. An LP that HiGHS's simplex fails is solved again by its interior-point
    method; a node whose LP still fails keeps its parent's bound and is split at the midpoint of its widest interval.
    Returns ``status`` (``optimal``, ``gaplimit``, ``timelimit`` or an error), ``dual``, the best point ``x`` and its
    ``value``, and counts of ``nodes`` and ``lps``.
    """
    start = time.monotonic()
    n, n_var = len(lp.mass), lp.bounds.shape[0]
    options = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    out: dict[str, Any] = {"status": "unsolved", "dual": -math.inf, "x": None, "value": math.inf, "nodes": 0, "lps": 0}

    def solve(lo: np.ndarray, hi: np.ndarray, cost: np.ndarray) -> Any:
        bounds = lp.bounds.copy()
        bounds[lp.mass, 0], bounds[lp.mass, 1] = lo, hi
        c = np.zeros(n_var)
        c[lp.mass] = cost
        res = None
        for method in ("highs-ds", "highs-ipm"):
            out["lps"] += 1
            res = linprog(
                c, A_ub=lp.A_ub, b_ub=lp.b_ub, A_eq=lp.A_eq, b_eq=lp.b_eq, bounds=bounds, method=method, options=options
            )
            if res.status in (0, 2):
                break
        return res

    lo, hi = np.zeros(n), np.ones(n)
    for C in range(n):
        for sign in (1.0, -1.0):
            res = solve(lo, hi, sign * np.eye(n)[C])
            if res.status == 2:
                return {**out, "status": "error: the LP is infeasible", "seconds": time.monotonic() - start}
            if res.status == 0:
                w = sign * float(res.fun)
                if sign > 0:
                    lo[C] = min(max(lo[C], w - 1e-9), hi[C])
                else:
                    hi[C] = max(min(hi[C], w + 1e-9), lo[C])
    best: tuple[float, np.ndarray | None] = (math.inf, None)
    heap: list[tuple[float, int, np.ndarray, np.ndarray, Any]] = []
    count = 0

    def node(bound: float, lo: np.ndarray, hi: np.ndarray) -> tuple[float, Any] | None:
        nonlocal best
        slope, icpt = _chords(lo, hi)
        res = solve(lo, hi, slope)
        if res.status == 2:
            return None
        if res.status != 0:
            return bound, None
        W = np.clip(res.x[lp.mass], 0.0, None)
        value = sum(_entropy_term(w) for w in W / W.sum())
        if value < best[0]:
            best = (value, res.x)
        return max(bound, float(res.fun) + float(icpt.sum())), res

    def reduced(bound: float, lo: np.ndarray, hi: np.ndarray, res: Any) -> None:
        slack = best[0] - bound
        lm, um = res.lower.marginals[lp.mass], res.upper.marginals[lp.mass]
        up, down = lm > 1e-12, um < -1e-12
        new_hi = np.where(up, lo + slack / np.where(up, lm, 1.0) + 1e-12, hi)
        new_lo = np.where(down, hi - slack / np.where(down, -um, 1.0) - 1e-12, lo)
        hi[:] = np.maximum(np.minimum(hi, new_hi), lo)
        lo[:] = np.minimum(np.maximum(lo, new_lo), hi)

    def push(bound: float, lo: np.ndarray, hi: np.ndarray) -> None:
        nonlocal count
        solved = node(bound, lo, hi)
        if solved is None or solved[0] >= best[0]:
            return
        bound, res = solved
        heapq.heappush(heap, (bound, count, lo, hi, res))
        count += 1

    root = node(0.0, lo, hi)
    if root is None:
        return {**out, "status": "error: the LP is infeasible", "seconds": time.monotonic() - start}
    heapq.heappush(heap, (root[0], count, lo, hi, root[1]))
    count += 1
    status = "optimal"
    while heap:
        bound, _, lo, hi, res = heap[0]
        if best[0] - bound <= gap * max(abs(best[0]), 1e-12):
            status = "optimal" if best[0] - bound <= 1e-12 else "gaplimit"
            break
        if time.monotonic() - start >= time_limit:
            status = "timelimit"
            break
        heapq.heappop(heap)
        out["nodes"] += 1
        if res is None:
            C = int(np.argmax(hi - lo))
            split = 0.5 * float(lo[C] + hi[C])
        else:
            if reduce:
                reduced(bound, lo, hi, res)
            W = np.clip(res.x[lp.mass], lo, hi)
            slope, icpt = _chords(lo, hi)
            gaps = np.array([_entropy_term(w) for w in W]) - (slope * W + icpt)
            C = int(np.argmax(gaps))
            if gaps[C] <= 1e-13:
                continue
            split = float(W[C]) if min(W[C] - lo[C], hi[C] - W[C]) > 1e-9 else 0.5 * float(lo[C] + hi[C])
        left_hi, right_lo = hi.copy(), lo.copy()
        left_hi[C], right_lo[C] = split, split
        push(bound, lo.copy(), left_hi)
        push(bound, right_lo, hi.copy())
    dual = min(heap[0][0], best[0]) if heap else best[0]
    out.update(status=status, dual=float(dual), x=best[1], value=best[0], seconds=time.monotonic() - start)
    return out


def _master_concave(
    P: np.ndarray,
    p: np.ndarray,
    cuts: Sequence[_Cut],
    *,
    time_limit: float,
    cells: list[tuple[np.ndarray, dict[int, int]]] | None = None,
    gap: float = _CONCAVE_GAP,
) -> dict[str, Any]:
    """The master of :func:`_master` by :func:`_concave_minimize` on :func:`_master_lp`: the same bound to the
    relative ``gap``, without SCIP. An infeasible LP is a numerical failure (the side's ε-machine law passes every
    valid cut), returned as an error."""
    cells = _cells(len(p), cuts) if cells is None else cells
    lp = _master_lp(P, p, cuts, cells)
    res = _concave_minimize(lp, time_limit=time_limit, gap=gap)
    out: dict[str, Any] = {
        "status": res["status"],
        "dual": res["dual"],
        "cells": len(cells),
        "seconds": res["seconds"],
        "nodes": res["nodes"],
    }
    if res["x"] is not None:
        x = res["x"]
        lams = [np.clip(x[idx], 0.0, None) for idx in lp.corners]
        W = np.array([lc.sum() for lc in lams])
        atoms = np.array([lc @ V for lc, (V, _) in zip(lams, cells, strict=True)])
        keep = W > 1e-11
        S = np.clip(atoms[keep], 0.0, None)
        S /= S.sum(axis=1, keepdims=True)
        weights = W[keep] / W[keep].sum()
        out.update(atoms=S, weights=weights, primal=_entropy(weights))
    return out


_MASTER_NAMES = ("concave", "sos2")


# --- the loop -----------------------------------------------------------------------------------------------------


def _side_chain(chain: SimplexChainResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(atoms, pi, T)`` of a chain in its side's time, ``T[x, w, v] = Pr(x, v | w)``."""
    pi, K = np.asarray(chain.pi, dtype=float), np.asarray(chain.K, dtype=float)
    reverse = chain.side == "reverse"
    T = K.transpose(1, 0, 2) if reverse else np.einsum("w,wxv->xvw", pi, K) / pi[None, :, None]
    return np.asarray(chain.atoms, dtype=float), pi, T


def _bound_side(
    side: _Side,
    p: np.ndarray,
    seed: _Cut | None,
    *,
    max_cuts: int,
    deadline: float,
    max_corners: int = _MAX_CORNERS,
    master: str = "concave",
) -> StrassenBoundResult:
    start = time.monotonic()
    solve = _master_concave if master == "concave" else _master
    polytopes = side.n > _POLYGON_STATES
    state = _initial_cells(side.n)
    cuts: list[_Cut] = []
    if seed is not None:
        seeded = _refine_cells(state, seed, 0, polytopes)
        if _corners(seeded) <= max_corners:
            cuts, state = [seed], seeded
    lower, value, certified = -math.inf, None, False
    stop, status = "cut cap", "unsolved"
    S = w = None
    log: list[dict[str, Any]] = []
    added = 0
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            stop = "time"
            break
        res = solve(side.P, p, cuts, time_limit=left, cells=[(V, active) for V, active, _ in state])
        status = res["status"]
        entry = {
            "cuts": len(cuts),
            "cells": res["cells"],
            "corners": _corners(state),
            "status": status,
            "seconds": res["seconds"],
        }
        if status.startswith("error"):
            log.append(entry)
            stop = "master error"
            break
        lower = max(lower, res["dual"])
        entry["lower"] = lower
        log.append(entry)
        if "atoms" not in res:
            stop = "no solution"
            break
        S, w, value = res["atoms"], res["weights"], res["primal"]
        entry["value"] = value
        cut = _separate(side.P, S, w)
        if cut is None:
            stop = "passes separation"
            certified = bool(
                status in _SOLVED and value - res["dual"] <= _CERT_TOL and _coupling_feasible(side.P, S, w)
            )
            break
        if any(_same_crease(cut, old) for old in cuts):
            stop = "repeated cut"
            break
        if added == max_cuts:
            break
        refined = _refine_cells(state, cut, len(cuts), polytopes)
        if _corners(refined) > max_corners:
            stop = "size budget"
            break
        cuts.append(cut)
        state = refined
        added += 1
    return StrassenBoundResult(
        side=side.name,
        lower=float(lower),
        certified=certified,
        value=value,
        cuts=len(cuts),
        stop=stop,
        status=status,
        seconds=time.monotonic() - start,
        atoms=S,
        weights=w,
        log=tuple(log),
    )


def strassen_lower_bound(
    bidir: BidirectionalEpsilonMachine | _GeneratorProblem,
    *,
    sides: Sequence[str] = ("reverse", "forward"),
    chains: Sequence[SimplexChainResult] = (),
    max_cuts: int = 30,
    seconds: float = 30.0,
    deadline: float | None = None,
    max_corners: int = _MAX_CORNERS,
    master: str = "concave",
) -> list[StrassenBoundResult]:
    """Lower bounds on the state entropy of one-sided generators with any number of states, one per side in
    ``sides``; see the module docstring.

    Each side gets ``seconds``, or an equal share of the time left before ``deadline`` (a :func:`time.monotonic` value)
    if that is less, and every master gets the time its side has left. The loop adds at most ``max_cuts`` cuts to
    the side's seed, the canonical-heights cut of the chain in ``chains`` for that side (any
    :class:`~sofic.generators.simplex_chains.SimplexChainResult`; without one the loop starts from no cut). A cut that
    would give the master more than ``max_corners`` cell corners in all is not added: a seed is dropped, and any later
    cut stops the loop (``stop="size budget"``). When a master fails the loop stops and keeps the best bound so far
    (``stop="master error"``). ``master`` is ``"concave"``, the separable concave branch and bound on HiGHS's LPs,
    or ``"sos2"``, the SOS2 program solved by SCIP, which requires PySCIPOpt (``pip install sofic[global]``).
    """
    if master not in _MASTER_NAMES:
        raise ValueError(f"master must be one of {_MASTER_NAMES}, not {master!r}")
    if master == "sos2":
        _pyscipopt()
    problem = bidir if isinstance(bidir, _GeneratorProblem) else _GeneratorProblem(bidir)
    by_name = _sides(problem, math.inf)
    lifted = problem.lifted
    todo = list(sides)
    out = []
    for i, name in enumerate(todo):
        side = by_name[name]
        now = time.monotonic()
        budget = seconds if deadline is None else min(seconds, max(0.0, deadline - now) / (len(todo) - i))
        p = np.asarray((lifted.minus if name == "reverse" else lifted.plus).T @ lifted.p, dtype=float)
        seed = None
        chain = next((c for c in chains if c.side == name), None)
        if chain is not None:
            try:
                seed = _heights_cut(side.P, *_side_chain(chain))
            except np.linalg.LinAlgError:
                seed = None
        out.append(
            _bound_side(side, p, seed, max_cuts=max_cuts, deadline=now + budget, max_corners=max_corners, master=master)
        )
    return out
