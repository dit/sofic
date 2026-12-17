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
there in exact arithmetic.

*Projecting every* :math:`\ell` *symbols.* The split need not project after every symbol. Projecting only at word
lengths that are multiples of a stride :math:`\ell`, with :math:`a_{wu} = a_w N_u P` and :math:`e_{wu} = a_w N_u (I -
P) + e_w N_u` for the words :math:`u` of length :math:`l \le \ell` that follow, the same argument gives the three
inequalities from :math:`t` to :math:`t + l` with :math:`\rho^l`,

.. math::

    \kappa^{(l)}_i = \sum_{|u| = l} \|b_i N_u (I - P)\|_1 \quad \text{and} \quad
    \Gamma^{(l)}_{ji} = \sum_{|u| = l} |(V N_u h)_{ji}|

in place of :math:`\rho`, :math:`\kappa_i` and :math:`\Gamma_{ji}`: it is the bound for the :math:`l`-th power of the
automaton, whose symbols are the words of length :math:`l` (the higher power shift of :cite:`LindMarcus1995`, §1.4).
The bound at length :math:`n` runs blocks of :math:`\ell` symbols up to the last multiple of :math:`\ell` not above
:math:`n`, then one block of the rest. A symbol's leak out of the span is mostly carried back into it by the symbols
that follow; the recursion per symbol charges every symbol's leak in full, while a block charges only what is still
outside the span at its end. The refinement is not from the literature.

:func:`word_bound` computes :math:`\Gamma^{(l)}`, :math:`\kappa^{(l)}`, :math:`h`, :math:`V \mathbb{1}` and
:math:`|v_\varnothing h|` in exact rational arithmetic and rounds them up, and runs the recursion in floating point
with each step inflated by a bound on its rounding error (every quantity in it is nonnegative). It tries five bases
of each span: as found, turned to the singular directions of the word vectors on it, of its leak :math:`(V N_x (I -
P))_x` and of its leak over a stride :math:`(V N_u (I - P))_{|u| = \ell}`, and the eigenvectors of :math:`\sum_x V
N_x h`. Every basis of every span is first weighed with its constants in floating point, and the best at a few word
lengths get the exact constants. At each :math:`n` it returns the least of the bounds, with each weighted one
replaced by its largest value up to :math:`n`; the left side is nondecreasing in :math:`n`, so this keeps the bound
sound and makes it nondecreasing. With python-flint installed (``sofic[exact]``) the exact
integer matrix arithmetic runs in FLINT :cite:`Hart2010`, whose rational solver eliminates fraction-free up to
dimension 15 and solves modulo many primes beyond; without it, it runs on Python integers, with Bareiss's
fraction-free elimination :cite:`Bareiss1968`.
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
_STRIDE_WORDS = 256


@dataclass(frozen=True)
class Directions:
    r"""Constants of the bound weighted along a basis :math:`V` of a span (module docstring), each rounded up.

    ``start`` is :math:`e_0` for the span of this basis, ``coordinates`` is :math:`|v_\varnothing h|`,
    ``propagation[l - 1]`` is :math:`\Gamma^{(l)}` and ``leak[l - 1]`` is :math:`\kappa^{(l)}` for words of each
    length :math:`l` up to the stride, ``dual`` is :math:`|h|` and ``dual_max`` its column maxima :math:`g`,
    ``readout`` is :math:`|V \mathbb{1}|`, ``masses`` is :math:`|v_\varnothing|` and ``transfer`` is :math:`\sum_x
    |N_x|`. ``span`` says where the span came from and ``basis`` which basis of it this is.
    """

    basis: str
    start: float
    coordinates: tuple[float, ...]
    propagation: tuple[tuple[tuple[float, ...], ...], ...]
    leak: tuple[tuple[float, ...], ...]
    dual: tuple[tuple[float, ...], ...]
    dual_max: tuple[float, ...]
    readout: tuple[float, ...]
    masses: tuple[float, ...]
    transfer: tuple[tuple[float, ...], ...]
    span: str = ""

    @property
    def stride(self) -> int:
        """The number of symbols between projections onto the span."""
        return len(self.leak)

    def trajectory(self, n: int, growth: float) -> np.ndarray:
        """The bound at each word length from 0 through ``n``."""
        gammas, kappas = [np.array(a) for a in self.propagation], [np.array(a) for a in self.leak]
        dual, transfer = np.array(self.dual), np.array(self.transfer)
        dual_max, readout = np.array(self.dual_max), np.array(self.readout)
        # Every term is nonnegative, so a computed sum of at most k + 2 terms times this is above the exact sum.
        inflate = 1.0 + 4.0 * (max(len(self.masses), len(self.coordinates)) + 4) * 2.0**-53
        masses = [np.array(self.masses)]
        for _ in range(n):
            masses.append((masses[-1] @ transfer) * inflate)
        powers = [1.0, growth]
        while len(powers) <= self.stride:
            powers.append(math.nextafter(powers[-1] * growth, math.inf))
        mu, error = np.array(self.coordinates), self.start
        bounds = [(mu @ readout + error) * inflate]
        for t in range(0, n, self.stride):
            c, e = mu, error
            for length in range(1, min(self.stride, n - t) + 1):
                e = (powers[length] * error + kappas[length - 1] @ mu) * inflate
                c = np.minimum(
                    (mu @ gammas[length - 1]) * inflate, (masses[t + length] @ dual + dual_max * e) * inflate
                )
                bounds.append((c @ readout + e) * inflate)
            mu, error = c, e
        return np.array(bounds)


@dataclass(frozen=True)
class WordBound:
    r"""Constants of the bound of :func:`word_bound`, each rounded up; call it with ``n`` for the bound on
    :math:`\sum_{|w| = n} |P_1(w) - P_2(w)|`, twice the total variation distance of the two laws of words of length
    ``n``. The bound is nondecreasing in ``n``.

    ``projection`` bounds :math:`\|P \mathbb{1}\|_2`, ``start`` is :math:`e_0`, ``leak`` bounds :math:`\delta`,
    ``growth`` is :math:`\rho` and ``mass`` is :math:`\sigma`. ``dimension`` is that of the span and ``span`` says
    where it came from. ``directions``, when set, holds the bound weighted along a basis of the span, and
    ``alternatives`` more weighted bounds, along bases of any span; the call returns the least of them all.
    """

    dimension: int
    span: str
    projection: float
    start: float
    leak: float
    growth: float
    mass: float
    directions: Directions | None = None
    alternatives: tuple[Directions, ...] = ()

    def __call__(self, n: int) -> float:
        p, e0, d, r, s = (Fraction(v) for v in (self.projection, self.start, self.leak, self.growth, self.mass))
        error = (r + d) ** n * (e0 + s) - s * r**n
        bound = _up(p * (s * r**n + error) + error)
        for weighted in (self.directions, *self.alternatives):
            if weighted is not None:
                bound = min(bound, float(weighted.trajectory(n, self.growth).max()))
        return bound


def word_bound(
    model: Any,
    reference: Any,
    *,
    rank_tols: Sequence[float] = _RANK_TOLS,
    words: int = _WORDS,
    at: int = 100,
    stride: int | None = None,
) -> WordBound:
    r"""A bound on the word-probability deviation of two HMMs at every word length (module docstring).

    Every span, and every basis of it, gives a valid bound. The spans tried are those the breadth-first search of
    :func:`~sofic.generators.minimal_generative_model._equivalence_error` keeps at each tolerance in ``rank_tols``,
    and the leading right singular subspaces, of every dimension, of the normalized word vectors of the shortest words
    (at most ``words`` of them, and none when ``words`` is 0). The bound weighted along a basis is tried in five bases
    of each: as found, and turned to the singular directions of the word vectors on the span, of its leak over one
    symbol and over a stride, and to the eigenvectors of :math:`\sum_x V N_x h`, in which the propagation summed over
    the symbols is diagonal. Every candidate is weighed with its constants in floating point; the least at word
    lengths 1, 2, 4, … below ``at`` and at ``at`` get exact constants, and the bound at each length is the least of
    theirs and of the unweighted bound of the span of the one least at ``at``. The weighted bound projects onto the
    span every ``stride`` symbols: by default the longest stride, up to 8, with at most 256 words (8 for a binary
    alphabet, 5 for a ternary one). The exact constants take a few integer matrix products for each word of length
    at most ``stride``, which python-flint (``sofic[exact]``) computes several times faster than Python's integers
    :cite:`Hart2010`. For two presentations of the same process the bound stays at the level of rounding times
    ``n``; a process that differs only beyond the visited words shows up as :math:`\|P \mathbb{1}\|_2`, :math:`e_0`
    or a leak far above it.
    """
    from sofic.generators.minimal_generative_model import _difference_automaton

    return _automaton_bound(*_difference_automaton(model, reference), rank_tols, words, at, stride)


def _automaton_bound(
    start: np.ndarray,
    blocks: dict[Hashable, np.ndarray],
    rank_tols: Sequence[float] = _RANK_TOLS,
    words: int = _WORDS,
    at: int = 100,
    stride: int | None = None,
    lengths: Sequence[int] | None = None,
) -> WordBound:
    """:func:`word_bound` on a difference automaton; ``lengths`` overrides the word lengths at which the least
    weighted bound gets exact constants."""
    from sofic.generators.minimal_generative_model import _span_search

    if stride is None:
        stride = max((s for s in range(1, 9) if len(blocks) ** s <= _STRIDE_WORDS), default=1)
    if lengths is None:
        lengths = [2**i for i in range(at.bit_length()) if 2**i < at] + [at]
    rows = _word_rows(start, blocks, words)
    spans = {f"search at rank_tol {tol:g}": _span_search(start, blocks, tol)[0] for tol in rank_tols}
    if words:
        spans |= _singular_spans(rows, len(start))
    growth = float(np.abs(np.array(list(blocks.values()))).sum(axis=(0, 2)).max())
    candidates, seen = [], set()
    for span, basis in spans.items():
        key = np.asarray(basis).tobytes()
        if key in seen:
            continue
        seen.add(key)
        for name, b in _bases(blocks, np.asarray(basis), rows, stride).items():
            if (d := _float_directions(start, blocks, b, name, stride)) is not None:
                values = np.maximum.accumulate(d.trajectory(max(lengths), growth))[list(lengths)]
                candidates.append((np.where(np.isfinite(values), values, np.inf), span, basis, name, b))
    picks = (
        dict.fromkeys(int(np.argmin([c[0][j] for c in candidates])) for j in np.argsort(lengths)[::-1])
        if candidates
        else {}
    )
    weighted = [
        (d, basis)
        for _, span, basis, name, b in (candidates[i] for i in picks)
        if (d := _directions(start, blocks, b, name, stride, span)) is not None
    ]
    if not weighted:
        span, basis = next(iter(spans.items()))
        return _span_bound(start, blocks, basis, span)
    (directions, basis), *rest = weighted
    bound = _span_bound(start, blocks, basis, directions.span)
    return replace(bound, directions=directions, alternatives=tuple(d for d, _ in rest))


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


def _bases(
    blocks: dict[Hashable, np.ndarray], basis: np.ndarray, rows: np.ndarray, stride: int = 1
) -> dict[str, np.ndarray]:
    r"""``basis``, orthonormal bases of its span turned to the singular directions of the word vectors on the span and
    of the span's leak over one symbol and over ``stride`` symbols, and the eigenvectors of the propagation
    :math:`\sum_x V N_x h` (real and imaginary parts of complex pairs), normalized."""
    q, mats = np.linalg.qr(basis.T)[0], np.array(list(blocks.values()))
    Q = np.eye(len(q)) - q @ q.T
    out = {"as found": basis}
    if len(rows) >= len(basis):
        out["turned to the words"] = np.linalg.svd(rows @ q, full_matrices=False)[2] @ q.T
    leak = np.hstack([q.T @ M @ Q for M in blocks.values()])
    out["turned to the leak"] = np.linalg.svd(leak, full_matrices=False)[0].T @ q.T
    if stride > 1:
        layer = q.T[None]
        for _ in range(stride):
            layer = (layer[:, None] @ mats[None]).reshape(-1, *q.T.shape)
        leak = np.hstack(list(layer @ Q))
        out[f"turned to the leak over {stride} symbols"] = np.linalg.svd(leak, full_matrices=False)[0].T @ q.T
    values, vectors = np.linalg.eig((q.T @ mats.sum(axis=0) @ q).T)
    real = [v.real for v, w in zip(vectors.T, values, strict=True) if w.imag >= 0]
    eigen = np.array(real + [v.imag for v, w in zip(vectors.T, values, strict=True) if w.imag > 0]) @ q.T
    if np.linalg.matrix_rank(eigen) == len(basis):
        out["turned to the eigenvectors of the propagation"] = eigen / np.linalg.norm(eigen, axis=1, keepdims=True)
    return out


def _flint() -> Any:
    """python-flint when it is installed (``sofic[exact]``), else None."""
    try:
        import flint
    except ImportError:  # pragma: no cover - exercised only without python-flint
        return None
    return flint


def _matrix(rows: Any) -> Any:
    """An integer matrix: python-flint's ``fmpz_mat`` when it is installed, else an :class:`_IntMatrix`."""
    flint = _flint()
    return _IntMatrix(rows) if flint is None else flint.fmpz_mat([[int(c) for c in row] for row in rows])


class _IntMatrix:
    """The products, differences, transposes and lists of python-flint's ``fmpz_mat``, on Python integers."""

    def __init__(self, rows: Any) -> None:
        self.rows = [list(row) for row in rows]

    def __mul__(self, other: Any) -> _IntMatrix:
        if isinstance(other, _IntMatrix):
            return _IntMatrix(_matmul(self.rows, other.rows))
        return _IntMatrix([[c * other for c in row] for row in self.rows])

    def __sub__(self, other: _IntMatrix) -> _IntMatrix:
        return _IntMatrix(
            [[a - b for a, b in zip(x, y, strict=True)] for x, y in zip(self.rows, other.rows, strict=True)]
        )

    def transpose(self) -> _IntMatrix:
        return _IntMatrix(zip(*self.rows, strict=True))

    def tolist(self) -> list[list[int]]:
        return self.rows


def _projector(V: Any, m: int) -> tuple[Any, Any, Any, int]:
    """For integer rows ``V`` (a :func:`_matrix`) spanning a subspace of dimension-``m`` space, with Gram matrix
    :math:`G`: ``Rn`` and ``D > 0`` with :math:`G^{-1} V = R_n / D`, and the projection onto the span as ``Pn / D``,
    with ``Qn = D (I - P)``. With python-flint, FLINT solves :math:`G X = V` :cite:`Hart2010`; otherwise
    :func:`_adjugate` does."""
    flint, Vt = _flint(), V.transpose()
    if flint is None:
        adjugate, D = _adjugate((V * Vt).tolist())
        Rn = _IntMatrix(adjugate) * V
    else:
        Rn, denominator = (V * Vt).solve(V).numer_denom()
        D = int(denominator)
    Pn = Vt * Rn
    Qn = _matrix([[D * (i == j) for j in range(m)] for i in range(m)]) - Pn
    return Rn, Pn, Qn, D


def _adjugate(G: list[list[int]]) -> tuple[list[list[int]], int]:
    """The adjugate and determinant of a positive definite integer matrix, by fraction-free Gauss-Jordan
    elimination :cite:`Bareiss1968`: every entry stays an integer, and the left half ends as the determinant times
    ``I``."""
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
    start: np.ndarray,
    blocks: dict[Hashable, np.ndarray],
    basis: np.ndarray,
    label: str,
    stride: int = 1,
    span: str = "",
) -> Directions | None:
    m = len(start)
    Vn, kv = _dyadic(basis)
    V = _matrix(Vn)
    try:
        Rn, _, Qn, D = _projector(V, m)
    except ZeroDivisionError:  # the rationalized rows are dependent
        return None
    r, H = len(Vn), Rn.transpose()
    # With V = Vn / 2**kv and N_u = Nn_u / 2**(l k) for a word u of length l: h = 2**kv H / D,
    # V N_u h = Vn Nn_u H / (2**(l k) D) and V N_u (I - P) = (D Vn Nn_u - (Vn Nn_u H) Vn) / (2**(kv + l k) D).
    stacked, k = _dyadic(np.vstack(list(blocks.values())))
    symbols = [_matrix(stacked[i : i + m]) for i in range(0, len(stacked), m)]
    v0, k0 = _dyadic(start[None, :])
    coordinates = [Fraction(abs(int(c)) << kv, D << k0) for c in (_matrix(v0) * H).tolist()[0]]
    propagation, leak, layer = [], [], [V]
    for length in range(1, stride + 1):
        layer = [Y * N for Y in layer for N in symbols]
        gamma, kappa = [[0] * r for _ in range(r)], [0] * r
        for Y in layer:
            Z = Y * H
            for a, row in enumerate(Z.tolist()):
                for b, c in enumerate(row):
                    gamma[a][b] += abs(c)
            for a, row in enumerate((Y * D - Z * V).tolist()):
                kappa[a] += sum(abs(c) for c in row)
        propagation.append(tuple(tuple(_up(Fraction(int(c), D << (length * k))) for c in row) for row in gamma))
        leak.append(tuple(_up(Fraction(int(c), D << (kv + length * k))) for c in kappa))
    transfer = [[Fraction(0)] * m for _ in range(m)]
    for M in blocks.values():
        for i in range(m):
            for j in range(m):
                transfer[i][j] += abs(Fraction(float(M[i, j])))
    dual = [[abs(int(c)) for c in row] for row in H.tolist()]
    return Directions(
        basis=label,
        start=_up(_start_error(start, Qn, D)),
        coordinates=tuple(map(_up, coordinates)),
        propagation=tuple(propagation),
        leak=tuple(leak),
        dual=tuple(tuple(_up(Fraction(c << kv, D)) for c in row) for row in dual),
        dual_max=tuple(_up(Fraction(max(row[a] for row in dual) << kv, D)) for a in range(r)),
        readout=tuple(_up(Fraction(abs(sum(row)), 1 << kv)) for row in Vn),
        masses=tuple(abs(float(v)) for v in start),
        transfer=tuple(tuple(map(_up, row)) for row in transfer),
        span=span,
    )


def _span_bound(start: np.ndarray, blocks: dict[Hashable, np.ndarray], basis: list[np.ndarray], span: str) -> WordBound:
    m = len(start)
    Vn, _ = _dyadic(np.asarray(basis))
    _, Pn, Qn, D = _projector(_matrix(Vn), m)

    projection = _sqrt_up(Fraction(int(sum(map(sum, Pn.tolist()))), D))
    leak = Fraction(0)
    for M in blocks.values():
        Nn, k = _dyadic(M)
        frobenius = sum(c * c for row in (Pn * _matrix(Nn) * Qn).tolist() for c in row)
        leak += _sqrt_up(Fraction(m * int(frobenius))) / (D * D << k)
    growth = max(
        sum((abs(Fraction(float(M[i, j]))) for M in blocks.values() for j in range(m)), Fraction(0)) for i in range(m)
    )
    mass = sum((abs(Fraction(float(v))) for v in start), Fraction(0))
    e0 = _start_error(start, Qn, D)
    return WordBound(len(basis), span, _up(projection), _up(e0), _up(leak), _up(growth), _up(mass))


def _start_error(start: np.ndarray, Qn: Any, D: int) -> Fraction:
    r""":math:`e_0 = \|v_\varnothing (I - P)\|_1`, exactly."""
    v0, k0 = _dyadic(start[None, :])
    return Fraction(int(sum(abs(c) for c in (_matrix(v0) * Qn).tolist()[0])), D << k0)


def _float_directions(
    start: np.ndarray, blocks: dict[Hashable, np.ndarray], basis: np.ndarray, label: str, stride: int
) -> Directions | None:
    """:func:`_directions` in floating point and not rounded up: an estimate to choose a basis by, not a bound."""
    V, m = np.asarray(basis, dtype=float), len(start)
    try:
        h = np.linalg.solve(V @ V.T, V).T
    except np.linalg.LinAlgError:
        return None
    Q, mats = np.eye(m) - h @ V, np.array(list(blocks.values()))
    propagation, leak, layer = [], [], V[None]
    for _ in range(stride):
        layer = (layer[:, None] @ mats[None]).reshape(-1, *V.shape)
        propagation.append(_nested(np.abs(layer @ h).sum(axis=0)))
        leak.append(_nested(np.abs(layer @ Q).sum(axis=(0, 2))))
    return Directions(
        basis=label,
        start=float(np.abs(start @ Q).sum()),
        coordinates=_nested(np.abs(start @ h)),
        propagation=tuple(propagation),
        leak=tuple(leak),
        dual=_nested(np.abs(h)),
        dual_max=_nested(np.abs(h).max(axis=0)),
        readout=_nested(np.abs(V.sum(axis=1))),
        masses=_nested(np.abs(start)),
        transfer=_nested(np.abs(mats).sum(axis=0)),
    )


def _nested(a: np.ndarray) -> Any:
    return tuple(map(_nested, a)) if a.ndim > 1 else tuple(a.tolist())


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
