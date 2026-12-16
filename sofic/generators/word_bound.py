r"""A sound bound on the word-probability deviation of two HMMs at every word length.

:func:`~sofic.generators.minimal_generative_model._equivalence_error` compares two HMMs on the words that a
breadth-first search of their difference automaton keeps. It does not expand a word whose vector lies within its
rank tolerance of the span of the words kept, so a small value bounds only the visited words. :func:`word_bound`
turns the kept span into a bound on the :math:`\ell_1` distance of the two laws of words of length :math:`n`, for
every :math:`n`.

Let the difference automaton have start vector :math:`v_\varnothing = [s_1, -s_2]` and symbol matrices
:math:`N_x = \operatorname{diag}(A_x, B_x)` of size :math:`m = n_1 + n_2`, so that :math:`P_1(w) - P_2(w) = v_w
\cdot \mathbb{1}` with :math:`v_w = v_\varnothing N_w`. For any subspace :math:`S` with orthogonal projector
:math:`P`,

.. math::

    \sum_{|w| = n} |P_1(w) - P_2(w)| \le \|P \mathbb{1}\|_2 \, (\sigma \rho^n + E_n) + E_n, \qquad
    E_n \le (\rho + \delta)^n (e_0 + \sigma) - \sigma \rho^n,

with :math:`e_0 = \|v_\varnothing (I - P)\|_1`, :math:`\delta = \sqrt{m} \sum_x \|P N_x (I - P)\|_2`,
:math:`\rho` the largest row sum of :math:`\sum_x |N_x|` (1 when the matrices are stochastic) and :math:`\sigma =
\|v_\varnothing\|_1` (2 for two laws).

*Proof.* Split :math:`v_w = a_w + e_w` with :math:`a_\varnothing = v_\varnothing P`, :math:`a_{wx} = a_w N_x P \in S`
and :math:`e_{wx} = a_w N_x (I - P) + e_w N_x`. Since :math:`a_w = a_w P`, :math:`\sum_x \|a_w N_x (I - P)\|_1 \le
\sqrt{m} \sum_x \|a_w P N_x (I - P)\|_2 \le \delta \|a_w\|_1`, and :math:`\sum_x \|e N_x\|_1 \le \rho \|e\|_1`. With
:math:`\sum_{|w| = t} \|v_w\|_1 \le \sigma \rho^t` and :math:`\|a_w\|_1 \le \|v_w\|_1 + \|e_w\|_1`, the errors
:math:`E_t = \sum_{|w| = t} \|e_w\|_1` satisfy :math:`E_{t+1} \le (\rho + \delta) E_t + \delta \sigma \rho^t`, so
:math:`E_t + \sigma \rho^t \le (\rho + \delta)^t (E_0 + \sigma)`. Finally :math:`|v_w \cdot \mathbb{1}| \le |a_w
\cdot P \mathbb{1}| + |e_w \cdot \mathbb{1}| \le \|a_w\|_1 \|P \mathbb{1}\|_2 + \|e_w\|_1`. :math:`\square`

When :math:`S` is the span of every :math:`v_w`, it is invariant (:math:`\delta = 0`) and contains
:math:`v_\varnothing` (:math:`e_0 = 0`), and :math:`P \mathbb{1} = 0` exactly when the processes agree (the
difference automaton of Schützenberger and Tzeng; :cite:`Tzeng1992`). So in exact arithmetic the bound at the
reachable span is 0 exactly when the two processes are equal. :func:`word_bound` computes the five constants in
exact rational arithmetic on the rationalized basis of each candidate span, with each 2-norm bounded by a
Frobenius norm, and rounds them up; the bound is increasing in each, so it holds for the HMMs' floating-point
matrices as given.

For two HMMs that agree only to a tolerance :math:`\varepsilon` (a polished numerical generator), no span is
exactly invariant, and :math:`\delta` is about :math:`\varepsilon` over the smallest singular value of the word
vectors along the span, since the bound charges the worst direction of :math:`S` at full weight. The bound is then
above the actual deviation by about the inverse of that singular value.

*Weighted along a basis.* Let the rows :math:`b_1, \ldots, b_r` of :math:`V` be a basis of :math:`S`, with Gram
matrix :math:`G = V V^\top` and :math:`h = V^\top G^{-1}`, so that :math:`a_w = c_w V` with :math:`c_w = a_w h`.
Then :math:`c_\varnothing = v_\varnothing h` and :math:`c_{wx} = c_w M_x` with :math:`M_x = V N_x h`. Let
:math:`\mu_t(i)` bound :math:`\sum_{|w| = t} |c_{w,i}|`, and let :math:`m_t = |v_\varnothing| (\sum_x
|N_x|)^t`, which bounds :math:`\sum_{|w| = t} |v_w|` entrywise. Three inequalities hold at every step:

.. math::

    E_{t+1} \le \rho E_t + \sum_i \kappa_i \mu_t(i), \qquad
    \mu_{t+1}(i) \le \sum_j \Gamma_{ji} \mu_t(j), \qquad
    \mu_{t+1}(i) \le \sum_j m_{t+1}(j) |h_{ji}| + g_i E_{t+1},

with :math:`\kappa_i = \sum_x \|b_i N_x (I - P)\|_1`, :math:`\Gamma_{ji} = \sum_x |(M_x)_{ji}|` and :math:`g_i =
\max_j |h_{ji}|`. The first holds because the leak of :math:`a_w` is :math:`\sum_i c_{w,i} b_i N_x (I - P)`, the
second because :math:`c_{wx} = c_w M_x`, and the third because :math:`c_w = (v_w - e_w) h`. With :math:`|a_w
\cdot \mathbb{1}| \le \sum_i |c_{w,i}| \, |(V \mathbb{1})_i|` this gives, for every :math:`n`,

.. math::

    \sum_{|w| = n} |P_1(w) - P_2(w)| \le \sum_i \mu_n(i) \, |(V \mathbb{1})_i| + E_n,

with :math:`\mu_0(i) = |c_{\varnothing, i}|` and :math:`E_0 = e_0`, the two upper bounds on :math:`\mu_{t+1}(i)`
taking their minimum at each step. A direction that the words barely reach can leak at a high rate
:math:`\kappa_i` and still cost little, because the words put little mass :math:`\mu_t(i)` on it. At the reachable
span :math:`\kappa = 0` and :math:`e_0 = 0`, and :math:`V \mathbb{1} = 0` for equal processes, so this bound too is 0
there in exact arithmetic. :func:`word_bound` computes :math:`\Gamma`, :math:`\kappa`, :math:`h`, :math:`V
\mathbb{1}` and :math:`|v_\varnothing h|` in exact rational arithmetic and rounds them up, and runs the recursion
in floating point with each step inflated by a bound on its rounding error (every quantity in it is nonnegative). It
tries three bases of each span: as found, turned to the singular directions of the word vectors on it, and turned
to the singular directions of its leak :math:`(V N_x (I - P))_x`. At each :math:`n` it returns the lesser of the two
bounds, with the second replaced by its largest value up to :math:`n`; the left side is nondecreasing in :math:`n`,
so this keeps the bound sound and makes it nondecreasing.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

import numpy as np

_RANK_TOLS = tuple(10.0**-k for k in range(3, 14))
_WORDS = 4096


@dataclass(frozen=True)
class Directions:
    r"""Constants of the bound weighted along a basis :math:`V` of a span (module docstring), each rounded up.

    ``start`` is :math:`e_0` for the span of this basis, ``coordinates`` is :math:`|v_\varnothing h|`,
    ``propagation`` is :math:`\Gamma`, ``leak`` is :math:`\kappa`, ``dual`` is :math:`|h|` and ``dual_max`` its
    column maxima :math:`g`, ``readout`` is :math:`|V \mathbb{1}|`, ``masses`` is :math:`|v_\varnothing|` and
    ``transfer`` is :math:`\sum_x |N_x|`. ``basis`` says which basis of the span it is.
    """

    basis: str
    start: float
    coordinates: tuple[float, ...]
    propagation: tuple[tuple[float, ...], ...]
    leak: tuple[float, ...]
    dual: tuple[tuple[float, ...], ...]
    dual_max: tuple[float, ...]
    readout: tuple[float, ...]
    masses: tuple[float, ...]
    transfer: tuple[tuple[float, ...], ...]

    def trajectory(self, n: int, growth: float) -> np.ndarray:
        """The bound at each word length from 0 through ``n``."""
        gamma, kappa, dual, transfer = (np.array(a) for a in (self.propagation, self.leak, self.dual, self.transfer))
        dual_max, readout = np.array(self.dual_max), np.array(self.readout)
        # Every term is nonnegative, so a computed sum of at most k + 2 terms times this is above the exact sum.
        inflate = 1.0 + 4.0 * (max(len(self.masses), len(self.leak)) + 4) * 2.0**-53
        mu, mass, error = np.array(self.coordinates), np.array(self.masses), self.start
        bounds = [(mu @ readout + error) * inflate]
        for _ in range(n):
            error = (growth * error + kappa @ mu) * inflate
            mass = (mass @ transfer) * inflate
            mu = np.minimum((mu @ gamma) * inflate, (mass @ dual + dual_max * error) * inflate)
            bounds.append((mu @ readout + error) * inflate)
        return np.array(bounds)


@dataclass(frozen=True)
class WordBound:
    r"""Constants of the bound of :func:`word_bound`, each rounded up; call it with ``n`` for the bound on
    :math:`\sum_{|w| = n} |P_1(w) - P_2(w)|`, twice the total variation distance of the two laws of words of length
    ``n``. The bound is nondecreasing in ``n``.

    ``projection`` bounds :math:`\|P \mathbb{1}\|_2`, ``start`` is :math:`e_0`, ``leak`` bounds :math:`\delta`,
    ``growth`` is :math:`\rho` and ``mass`` is :math:`\sigma`. ``dimension`` is that of the span and ``span`` says
    where it came from. ``directions``, when set, holds the bound weighted along a basis of the span, and the call
    returns the lesser of the two.
    """

    dimension: int
    span: str
    projection: float
    start: float
    leak: float
    growth: float
    mass: float
    directions: Directions | None = None

    def __call__(self, n: int) -> float:
        p, e0, d, r, s = (Fraction(v) for v in (self.projection, self.start, self.leak, self.growth, self.mass))
        error = (r + d) ** n * (e0 + s) - s * r**n
        bound = _up(p * (s * r**n + error) + error)
        if self.directions is not None:
            bound = min(bound, float(self.directions.trajectory(n, self.growth).max()))
        return bound


def word_bound(
    model: Any,
    reference: Any,
    *,
    rank_tols: Sequence[float] = _RANK_TOLS,
    words: int = _WORDS,
    at: int = 100,
) -> WordBound:
    r"""A bound on the word-probability deviation of two HMMs at every word length (module docstring).

    Every span gives a valid bound, and the one least at word length ``at`` is returned. The spans tried are those
    the breadth-first search of :func:`~sofic.generators.minimal_generative_model._equivalence_error` keeps at each
    tolerance in ``rank_tols``, and the leading right singular subspaces, of every dimension, of the normalized word
    vectors of the shortest words (at most ``words`` of them, and none when ``words`` is 0); the bound weighted along
    a basis is tried in three bases of each. For two presentations of the same process the bound stays at the level of rounding times
    ``n``; a process that differs only beyond the visited words shows up as :math:`\|P \mathbb{1}\|_2`, :math:`e_0`
    or a leak far above it.
    """
    from sofic.generators.minimal_generative_model import _difference_automaton

    return _automaton_bound(*_difference_automaton(model, reference), rank_tols, words, at)


def _automaton_bound(
    start: np.ndarray,
    blocks: dict[Hashable, np.ndarray],
    rank_tols: Sequence[float] = _RANK_TOLS,
    words: int = _WORDS,
    at: int = 100,
) -> WordBound:
    from sofic.generators.minimal_generative_model import _span_search

    rows = _word_rows(start, blocks, words)
    spans = {f"search at rank_tol {tol:g}": _span_search(start, blocks, tol)[0] for tol in rank_tols}
    if words:
        spans |= _singular_spans(rows, len(start))
    best, seen = None, set()
    for span, basis in spans.items():
        key = np.asarray(basis).tobytes()
        if key in seen:
            continue
        seen.add(key)
        bound = _span_bound(start, blocks, basis, span)
        weighted = [
            d
            for name, b in _bases(blocks, np.asarray(basis), rows).items()
            if (d := _directions(start, blocks, b, name)) is not None
        ]
        if weighted:
            values = [d.trajectory(at, bound.growth).max() for d in weighted]
            bound = replace(bound, directions=weighted[int(np.argmin(values))])
        if best is None or bound(at) < best(at):
            best = bound
    assert best is not None
    return best


def _word_rows(start: np.ndarray, blocks: dict[Hashable, np.ndarray], words: int) -> np.ndarray:
    """The normalized vectors of the shortest words, whole layers of them, at most ``words`` in all."""
    vectors, layer = [start], [start]
    while len(vectors) + len(layer) * len(blocks) <= words:
        layer = [v @ M for v in layer for M in blocks.values()]
        vectors.extend(layer)
    return np.array([v / norm for v in vectors if (norm := np.linalg.norm(v)) > 0])


def _singular_spans(rows: np.ndarray, m: int) -> dict[str, list[np.ndarray]]:
    _, _, vt = np.linalg.svd(rows, full_matrices=False)
    return {f"top {r} singular directions of {len(rows)} words": list(vt[:r]) for r in range(1, m)}


def _bases(blocks: dict[Hashable, np.ndarray], basis: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
    """``basis``, and orthonormal bases of its span turned to the singular directions of the word vectors on the
    span and of the span's leak."""
    q = np.linalg.qr(basis.T)[0]
    out = {"as found": basis}
    if len(rows) >= len(basis):
        out["turned to the words"] = np.linalg.svd(rows @ q, full_matrices=False)[2] @ q.T
    leak = np.hstack([q.T @ M @ (np.eye(len(q)) - q @ q.T) for M in blocks.values()])
    out["turned to the leak"] = np.linalg.svd(leak, full_matrices=False)[0].T @ q.T
    return out


def _projector(Vn: list[list[int]]) -> tuple[list[list[int]], list[list[int]], list[list[int]], int]:
    """For integer rows ``Vn`` spanning a subspace, with Gram matrix :math:`G`: ``Rn`` and ``D > 0`` with
    :math:`G^{-1} V = R_n / D`, and the projection onto the span as ``Pn / D``, with ``Qn = D (I - P)``."""
    m, cols = len(Vn[0]), [list(c) for c in zip(*Vn, strict=True)]
    adjugate, D = _adjugate(_matmul(Vn, cols))
    Rn = _matmul(adjugate, Vn)
    Pn = _matmul(cols, Rn)
    Qn = [[D * (i == j) - Pn[i][j] for j in range(m)] for i in range(m)]
    return Rn, Pn, Qn, D


def _adjugate(G: list[list[int]]) -> tuple[list[list[int]], int]:
    """The adjugate and determinant of a positive definite integer matrix, by fraction-free Gauss-Jordan
    elimination (Bareiss): every entry stays an integer, and the left half ends as the determinant times ``I``."""
    n = len(G)
    rows = [list(row) + [int(i == j) for j in range(n)] for i, row in enumerate(G)]
    previous = 1
    for c in range(n):
        pivot = rows[c][c]
        if pivot <= 0:
            raise ZeroDivisionError("the rows are dependent")
        for r in range(n):
            if r != c:
                f = rows[r][c]
                rows[r] = [(pivot * a - f * b) // previous for a, b in zip(rows[r], rows[c], strict=True)]
        previous = pivot
    return [row[n:] for row in rows], previous


def _directions(
    start: np.ndarray, blocks: dict[Hashable, np.ndarray], basis: np.ndarray, label: str
) -> Directions | None:
    m = len(start)
    Vn, kv = _dyadic(basis)
    try:
        Rn, _, Qn, D = _projector(Vn)
    except ZeroDivisionError:  # the rationalized rows are dependent
        return None
    r, hn = len(Vn), [list(c) for c in zip(*Rn, strict=True)]
    # With V = Vn / 2**kv: h = 2**kv hn / D, M_x = Vn Nn hn / (2**k D) and V N_x (I - P) = Vn Nn Qn / (2**(k + kv) D).
    v0, k0 = _dyadic(start[None, :])
    e0 = Fraction(sum(abs(sum(v0[0][i] * Qn[i][j] for i in range(m))) for j in range(m)), D << k0)
    coordinates = [Fraction(abs(c) << kv, D << k0) for c in _matmul(v0, hn)[0]]
    gamma = [[Fraction(0)] * r for _ in range(r)]
    kappa = [Fraction(0)] * r
    transfer = [[Fraction(0)] * m for _ in range(m)]
    for M in blocks.values():
        Nn, k = _dyadic(M)
        VN = _matmul(Vn, Nn)
        for a, row in enumerate(_matmul(VN, hn)):
            for b, c in enumerate(row):
                gamma[a][b] += Fraction(abs(c), D << k)
        for a, row in enumerate(_matmul(VN, Qn)):
            kappa[a] += Fraction(sum(map(abs, row)), D << (k + kv))
        for i in range(m):
            for j in range(m):
                transfer[i][j] += abs(Fraction(float(M[i, j])))
    return Directions(
        basis=label,
        start=_up(e0),
        coordinates=tuple(map(_up, coordinates)),
        propagation=tuple(tuple(map(_up, row)) for row in gamma),
        leak=tuple(map(_up, kappa)),
        dual=tuple(tuple(_up(Fraction(abs(c) << kv, D)) for c in row) for row in hn),
        dual_max=tuple(_up(Fraction(max(abs(hn[j][a]) for j in range(m)) << kv, D)) for a in range(r)),
        readout=tuple(_up(Fraction(abs(sum(row)), 1 << kv)) for row in Vn),
        masses=tuple(abs(float(v)) for v in start),
        transfer=tuple(tuple(map(_up, row)) for row in transfer),
    )


def _span_bound(start: np.ndarray, blocks: dict[Hashable, np.ndarray], basis: list[np.ndarray], span: str) -> WordBound:
    m = len(start)
    Vn, _ = _dyadic(np.asarray(basis))
    _, Pn, Qn, D = _projector(Vn)

    projection = _sqrt_up(Fraction(sum(map(sum, Pn)), D))
    v0, k0 = _dyadic(start[None, :])
    e0 = Fraction(sum(abs(sum(v0[0][i] * Qn[i][j] for i in range(m))) for j in range(m)), D << k0)
    leak = Fraction(0)
    for M in blocks.values():
        Nn, k = _dyadic(M)
        PN = _matmul(Pn, Nn)
        frobenius = sum(c * c for row in _matmul(PN, Qn) for c in row)
        leak += _sqrt_up(Fraction(m * frobenius)) / (D * D << k)
    growth = max(
        sum((abs(Fraction(float(M[i, j]))) for M in blocks.values() for j in range(m)), Fraction(0)) for i in range(m)
    )
    mass = sum((abs(Fraction(float(v))) for v in start), Fraction(0))
    return WordBound(len(basis), span, _up(projection), _up(e0), _up(leak), _up(growth), _up(mass))


def _dyadic(a: np.ndarray) -> tuple[list[list[int]], int]:
    """A float array as integers over a common power of two: ``a = ints / 2**k`` exactly."""
    rows = [[Fraction(float(v)) for v in row] for row in a]
    k = max((f.denominator.bit_length() - 1 for row in rows for f in row), default=0)
    return [[f.numerator << (k - f.denominator.bit_length() + 1) for f in row] for row in rows], k


def _matmul(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    cols = list(zip(*B, strict=True))
    return [[sum(a * b for a, b in zip(row, col, strict=True)) for col in cols] for row in A]


def _sqrt_up(q: Fraction) -> Fraction:
    """A rational upper bound on the square root of ``q >= 0``, within a relative ``2**-64``."""
    if q == 0:
        return Fraction(0)
    a, b = q.numerator, q.denominator
    s = max(0, (130 - a.bit_length() + b.bit_length()) // 2 + 1)
    n = -((-a << (2 * s)) // b)
    r = math.isqrt(n)
    return Fraction(r if r * r == n else r + 1, 1 << s)


def _up(q: Fraction) -> float:
    """The least float at least ``q``."""
    f = float(q)
    return f if Fraction(f) >= q else math.nextafter(f, math.inf)
