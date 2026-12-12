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
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

_RANK_TOLS = tuple(10.0**-k for k in range(3, 14))
_WORDS = 4096


@dataclass(frozen=True)
class WordBound:
    r"""Constants of the bound of :func:`word_bound`, each rounded up; call it with ``n`` for the bound on
    :math:`\sum_{|w| = n} |P_1(w) - P_2(w)|`, twice the total variation distance of the two laws of words of length
    ``n``.

    ``projection`` bounds :math:`\|P \mathbb{1}\|_2`, ``start`` is :math:`e_0`, ``leak`` bounds :math:`\delta`,
    ``growth`` is :math:`\rho` and ``mass`` is :math:`\sigma`. ``dimension`` is that of the span and ``span`` says
    where it came from.
    """

    dimension: int
    span: str
    projection: float
    start: float
    leak: float
    growth: float
    mass: float

    def __call__(self, n: int) -> float:
        p, e0, d, r, s = (Fraction(v) for v in (self.projection, self.start, self.leak, self.growth, self.mass))
        error = (r + d) ** n * (e0 + s) - s * r**n
        return _up(p * (s * r**n + error) + error)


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
    vectors of the shortest words (at most ``words`` of them). For two presentations of the same process the bound
    grows like :math:`2 n \delta` with :math:`\delta` at the level of rounding; a process that differs only beyond
    the visited words shows up as :math:`\|P \mathbb{1}\|_2` or :math:`\delta` far above it.
    """
    from sofic.generators.minimal_generative_model import _difference_automaton, _span_search

    start, blocks = _difference_automaton(model, reference)
    spans = {f"search at rank_tol {tol:g}": _span_search(start, blocks, tol)[0] for tol in rank_tols}
    spans |= _singular_spans(start, blocks, words)
    best, seen = None, set()
    for span, basis in spans.items():
        key = np.asarray(basis).tobytes()
        if key in seen:
            continue
        seen.add(key)
        bound = _span_bound(start, blocks, basis, span)
        if best is None or bound(at) < best(at):
            best = bound
    assert best is not None
    return best


def _singular_spans(start: np.ndarray, blocks: dict[Hashable, np.ndarray], words: int) -> dict[str, list[np.ndarray]]:
    vectors, layer = [start], [start]
    while len(vectors) + len(layer) * len(blocks) <= words:
        layer = [v @ M for v in layer for M in blocks.values()]
        vectors.extend(layer)
    rows = np.array([v / norm for v in vectors if (norm := np.linalg.norm(v)) > 0])
    _, _, vt = np.linalg.svd(rows, full_matrices=False)
    return {f"top {r} singular directions of {len(rows)} words": list(vt[:r]) for r in range(1, len(start))}


def _span_bound(start: np.ndarray, blocks: dict[Hashable, np.ndarray], basis: list[np.ndarray], span: str) -> WordBound:
    m = len(start)
    Vn, _ = _dyadic(np.asarray(basis))
    gram = [[Fraction(sum(a * b for a, b in zip(u, v, strict=True))) for v in Vn] for u in Vn]
    inverse = _inverse(gram)
    right = [[sum((g * Vn[b][j] for b, g in enumerate(row)), Fraction(0)) for j in range(m)] for row in inverse]
    P = [[sum((Vn[a][i] * right[a][j] for a in range(len(Vn))), Fraction(0)) for j in range(m)] for i in range(m)]
    D = math.lcm(*(f.denominator for row in P for f in row))
    Pn = [[f.numerator * (D // f.denominator) for f in row] for row in P]
    Qn = [[D * (i == j) - Pn[i][j] for j in range(m)] for i in range(m)]  # D (I - P)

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


def _inverse(G: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(G)
    rows = [list(row) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(G)]
    for c in range(n):
        piv = next(r for r in range(c, n) if rows[r][c])
        rows[c], rows[piv] = rows[piv], rows[c]
        inv = 1 / rows[c][c]
        rows[c] = [v * inv for v in rows[c]]
        for r in range(n):
            if r != c and rows[r][c]:
                f = rows[r][c]
                rows[r] = [a - f * b for a, b in zip(rows[r], rows[c], strict=True)]
    return [row[n:] for row in rows]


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
