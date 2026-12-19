r"""Belief-free search for low-entropy generators: optimize an HMM's symbol matrices directly.

The coupled searches of :mod:`~sofic.generators.coupled_generators` parameterize a generator's states by their
causal-state beliefs :math:`(Q_w, R_w)`. That parameterization favours generators whose states' pasts and futures
are belief-mixtures of the causal states', and on some processes it misses lower-entropy generators that are not.
:func:`hmm_generator_search` instead optimizes the :math:`k`-state symbol matrices :math:`T^{(x)}` (softmax over
:math:`(x, w')` for each row), minimizing the state entropy :math:`H[\pi]` subject to exact word probabilities
for all words up to length :math:`k + n`, where :math:`n` is the number of forward causal states. Two weighted
automata with :math:`k` and :math:`n` states that agree on all words of length up to :math:`k + n - 1` agree on all
words :cite:`Tzeng1992`, so feasible points are generators. The constraints enter an augmented Lagrangian, first
without the entropy term (to reach a generator from a random start) and then with it. Gradients are analytic:
forward and backward vectors over the word tree, and the stationary distribution differentiated through the
fundamental matrix. Direct parameter search for minimal generators of binary Markov processes is the approach of
:cite:`Ruebeck2018`; the word-equality constraints and the use as a pipeline stage are ours.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

__all__ = ["HMMSearchResult", "coupled_seed_from_hmm", "hmm_generator_search"]

# Zero entries of a given start are raised to this before taking logits (log 0 is not a logit).
_INITIAL_FLOOR = 1e-8
# coupled_seed_from_hmm drops the product chain's entries of at most each of these in turn before taking its classes.
_CLASS_THRESHOLDS = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4)


@dataclass(frozen=True)
class HMMSearchResult:
    """A generator found by :func:`hmm_generator_search`: symbol matrices, stationary law, and fit."""

    matrices: tuple[np.ndarray, ...]
    pi: np.ndarray
    entropy: float
    word_residual: float
    k: int
    start: int


def _entropy(p: np.ndarray) -> float:
    p = p[p > 1e-15]
    return float(-(p * np.log2(p)).sum())


def _stationary(M: np.ndarray) -> np.ndarray:
    """A stationary law of the stochastic matrix ``M`` (least squares, so defined for reducible chains too)."""
    k = M.shape[0]
    A = np.vstack([M.T - np.eye(k), np.ones(k)])
    b = np.zeros(k + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _fundamental(M: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """``(I - M + 1 pi)^{-1}``, so that ``d pi = pi dM Z``; a pseudo-inverse when the chain is reducible."""
    A = np.eye(M.shape[0]) - M + np.outer(np.ones(M.shape[0]), pi)
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A)


class _WordTree:
    """All words of length 1 .. L over ``ns`` symbols, in breadth-first order (parents before children)."""

    def __init__(self, ns: int, L: int) -> None:
        self.words = [w for n in range(1, L + 1) for w in itertools.product(range(ns), repeat=n)]
        index = {w: i for i, w in enumerate(self.words)}
        self.parent = np.array([index.get(w[:-1], -1) for w in self.words])
        self.last = np.array([w[-1] for w in self.words])

    def forward(self, T: list[np.ndarray], pi: np.ndarray) -> np.ndarray:
        """Row vectors pi T^{(w)} for every word."""
        alpha = np.empty((len(self.words), len(pi)))
        for i, (p, x) in enumerate(zip(self.parent, self.last, strict=True)):
            alpha[i] = (pi if p < 0 else alpha[p]) @ T[x]
        return alpha


def _target_words(machine: Any, tree: _WordTree) -> np.ndarray:
    from sofic.generators.matrices import symbol_matrices

    mats = symbol_matrices(machine.to_mealy() if hasattr(machine, "to_mealy") else machine)
    T = [np.asarray(mats[x], float) for x in sorted(mats)]
    pi = _stationary(sum(T))
    return tree.forward(T, pi).sum(axis=1)


def _logits(matrices: Sequence[np.ndarray], k: int, ns: int, floor: float) -> np.ndarray:
    """Softmax logits (the inverse of :func:`_unpack`) of ``k``-state symbol matrices, entries floored first."""
    T = [np.asarray(M, float) for M in matrices]
    if len(T) != ns or any(M.shape != (k, k) for M in T):
        raise ValueError(f"initial generator must have {ns} symbol matrices of shape ({k}, {k})")
    E = np.concatenate([np.maximum(M, floor) for M in T], axis=1)
    E /= E.sum(axis=1, keepdims=True)
    return np.log(E).ravel()


def _unpack(theta: np.ndarray, k: int, ns: int) -> tuple[list[np.ndarray], np.ndarray]:
    L = theta.reshape(k, ns * k)
    E = np.exp(L - L.max(axis=1, keepdims=True))
    E /= E.sum(axis=1, keepdims=True)
    return [E[:, x * k : (x + 1) * k] for x in range(ns)], E


def _objective(theta, k, ns, tree, target, lam, mu, weight):
    """Augmented Lagrangian value and gradient in the softmax logits."""
    T, E = _unpack(theta, k, ns)
    M = sum(T)
    pi = _stationary(M)
    Z = _fundamental(M, pi)
    alpha = tree.forward(T, pi)
    r = alpha.sum(axis=1) - target
    pi_c = np.clip(pi, 1e-300, None)
    h = float(-(pi_c * np.log2(pi_c)).sum())
    value = weight * h + float(lam @ r) + 0.5 * mu * float(r @ r)
    g_word = lam + mu * r  # d value / d P(w)
    # reverse-mode through alpha(w) = alpha(parent) T^{(last)}, P(w) = alpha(w) . 1; children come after parents
    adj = np.outer(g_word, np.ones(k))
    gT = [np.zeros((k, k)) for _ in range(ns)]
    g_pi = np.zeros(k)
    for i in range(len(tree.words) - 1, -1, -1):
        p, x = tree.parent[i], tree.last[i]
        prev = pi if p < 0 else alpha[p]
        gT[x] += np.outer(prev, adj[i])
        back = T[x] @ adj[i]
        if p < 0:
            g_pi += back
        else:
            adj[p] += back
    g_pi += weight * (-(np.log2(pi_c) + 1.0 / np.log(2)))
    # pi = stationary(M): d pi = pi dM Z, so d value / d M = pi^T (Z g_pi)^T
    gM = np.outer(pi, Z @ g_pi)
    G = np.concatenate([gT[x] + gM for x in range(ns)], axis=1)  # d value / d E
    grad = E * (G - (G * E).sum(axis=1, keepdims=True))
    return value, grad.ravel()


def _stop_at(deadline: float):
    """An optimizer callback that ends the run (``StopIteration``) once :func:`time.monotonic` passes ``deadline``."""

    def callback(intermediate_result: Any) -> None:
        if time.monotonic() >= deadline:
            raise StopIteration

    return callback


def hmm_generator_search(
    machine: Any,
    k: int,
    *,
    starts: int = 8,
    initial: Sequence[Sequence[np.ndarray]] = (),
    rng: np.random.Generator | None = None,
    deadline: float | None = None,
    rounds: int = 12,
    feasibility_tol: float = 1e-7,
) -> list[HMMSearchResult]:
    """Low-entropy ``k``-state generators of the process of ``machine`` (its forward ε-machine), best first.

    Each of ``starts`` random starts reaches a generator with no entropy term, then descends in :math:`H[\\pi]`
    under the augmented Lagrangian (``rounds`` outer updates). ``initial`` adds starts from given ``k``-state HMMs
    (each a sequence of symbol matrices in symbol order), run before the random ones. Such a start is an
    approximate generator to be polished, for instance the solution of
    :func:`~sofic.generators.global_bound.generator_global_bound`: its rounds keep the entropy term off, so it
    moves to a nearby generator instead of descending (from a near-generator, the descent stalls at an infeasible
    point). A result's ``start`` counts the initial starts first. Only end points whose largest word residual is at
    most ``feasibility_tol`` are returned; callers should still verify them exactly (the pipeline does).
    ``deadline`` is a :func:`time.monotonic` value checked between starts and rounds and after every L-BFGS-B
    iteration, so a run stops within one iteration of it; an end point cut short is kept if it is feasible.
    """
    from sofic.generators.matrices import symbol_matrices

    rng = rng if rng is not None else np.random.default_rng()
    mats = symbol_matrices(machine.to_mealy() if hasattr(machine, "to_mealy") else machine)
    ns, n = len(mats), next(iter(mats.values())).shape[0]
    given = [_logits(T, k, ns, _INITIAL_FLOOR) for T in initial]
    tree = _WordTree(ns, k + n)
    target = _target_words(machine, tree)
    opts = {"maxiter": 3000, "ftol": 1e-16, "gtol": 1e-12}
    stop = None if deadline is None else _stop_at(deadline)
    out = []
    for start in range(len(given) + starts):
        if deadline is not None and time.monotonic() >= deadline:
            break
        theta = given[start] if start < len(given) else rng.normal(size=k * ns * k)
        weight = 0.0 if start < len(given) else 1.0
        lam = np.zeros(len(target))
        args = (k, ns, tree, target)
        theta = minimize(
            _objective, theta, args=(*args, lam, 10.0, 0.0), jac=True, method="L-BFGS-B", options=opts, callback=stop
        ).x
        mu = 1e3
        for _ in range(rounds):
            if deadline is not None and time.monotonic() >= deadline:
                break
            theta = minimize(
                _objective,
                theta,
                args=(*args, lam, mu, weight),
                jac=True,
                method="L-BFGS-B",
                options=opts,
                callback=stop,
            ).x
            T, _ = _unpack(theta, k, ns)
            pi = _stationary(sum(T))
            lam = lam + mu * (tree.forward(T, pi).sum(axis=1) - target)
            mu = min(mu * 3.0, 1e7)
        T, _ = _unpack(theta, k, ns)
        pi = _stationary(sum(T))
        resid = float(np.abs(tree.forward(T, pi).sum(axis=1) - target).max())
        if resid <= feasibility_tol:
            out.append(HMMSearchResult(tuple(T), pi, _entropy(pi), resid, k, start))
    return sorted(out, key=lambda r: r.entropy)


def _class_rows(
    E: Sequence[np.ndarray], T: Sequence[np.ndarray], p0: np.ndarray, pi: np.ndarray, length: int = 3
) -> np.ndarray:
    """Rows ``Pr(S | W = w)`` from the one closed class of the product chain of ``(S, W)`` that fits the process.

    ``E[x][s, s']`` are the causal states' labeled transition probabilities (stationary law ``p0``) and ``T[x]`` the
    generator's (stationary law ``pi``); the chain moves ``S`` along the edges of ``E`` that the generator's symbol
    takes. Entries of at most ``t`` can join classes, so they are dropped for each ``t`` in ``_CLASS_THRESHOLDS``, and
    of all the classes found the one whose stationary law best gives ``Pr(W) = pi``, ``Pr(S) = p0`` and
    ``Pr(S = s, next word u) = p0(s) Pr(u | s)`` for the words ``u`` of length at most ``length`` is kept. With no
    closed class (a generator that emits a word the causal states forbid) every strongly connected class is tried.
    """
    import networkx as nx

    from sofic.generators.simplex_chains import _closed_classes, _stationary_on

    n, k = len(p0), len(pi)
    chain = np.asarray(sum(np.kron(np.asarray(Ex > 0, dtype=float), Tx) for Ex, Tx in zip(E, T, strict=True)))
    gen, target = [], []
    level = [(np.ones(k), np.ones(n))]
    for _ in range(length):
        level = [(Tx @ g, Ex @ f) for g, f in level for Ex, Tx in zip(E, T, strict=True)]
        gen += [g for g, _ in level]
        target += [p0 * f for _, f in level]
    G, F = np.array(gen), np.array(target)
    best, joint = np.inf, None
    for t in _CLASS_THRESHOLDS:
        kept = np.where(chain > t, chain, 0.0)
        classes = _closed_classes(kept) or [
            sorted(c) for c in nx.strongly_connected_components(nx.DiGraph(np.argwhere(kept > 0).tolist()))
        ]
        for cls in classes:
            J = _stationary_on(kept, cls).reshape(n, k)
            err = max(
                float(np.abs(J.sum(axis=0) - pi).max()),
                float(np.abs(J.sum(axis=1) - p0).max()),
                float(np.abs(G @ J.T - F).max()),
            )
            if err < best:
                best, joint = err, J
    if joint is None:
        joint = _stationary(chain).reshape(n, k)
    return (joint / np.maximum(joint.sum(axis=0), 1e-300)).T


def coupled_seed_from_hmm(problem: Any, matrices: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    """The coupled form ``(pi, Q, R, K)`` of an HMM generator relative to ``problem``'s causal states.

    ``matrices`` are the symbol matrices ``T^{(x)}`` in the order of ``problem.symbols``, and
    ``K[w, x, w'] = T^{(x)}[w, w']``. ``Q_w = Pr(S+_0 | W_0 = w)`` comes from a stationary law of the forward product
    chain of ``(S+, W)``, and ``R_w = Pr(S-_0 | W_0 = w)`` from the reverse-time product chain of ``(S-, W)``. States of
    zero stationary weight are dropped.

    When the causal states never synchronize exactly :cite:`Travers2010`, the generator can run beside a causal state
    other than its own forever, so a product chain can have several closed classes, and every mixture of their laws is
    stationary :cite:`KemenySnell1976`. The joint law of an irreducible generator with the causal states lies on one
    class: the one whose law gives the generator's stationary law, the causal states' and the joint law of the causal
    state with the next word, for words of length at most 3. Entries of at most ``1e-12`` to ``1e-4`` (a search's
    floor values, a polish's leftovers) can join classes, so each of those thresholds is tried and the best fit over
    all of them is kept. Choosing the class this way is not from the literature.
    """
    T = [np.asarray(M, float) for M in matrices]
    pi = _stationary(sum(T))
    keep = np.flatnonzero(pi > 1e-12)
    T = [M[np.ix_(keep, keep)] / 1.0 for M in T]
    rows = sum(T).sum(axis=1, keepdims=True)
    T = [M / rows for M in T]
    pi = _stationary(sum(T))
    Pe = problem.Pe
    E = [problem.F[:, x, :] * (Pe[:, x, :].sum(axis=1) / problem.p_plus)[:, None] for x in range(len(T))]
    Er = [problem.G[x] * (Pe[:, x, :].sum(axis=0) / problem.p_minus)[:, None] for x in range(len(T))]
    Tr = [(pi[:, None] * M / np.maximum(pi[None, :], 1e-300)).T for M in T]
    Q = _class_rows(E, T, problem.p_plus, pi)
    R = _class_rows(Er, Tr, problem.p_minus, pi)
    K = np.stack(T, axis=1)
    return pi, np.clip(Q, 0, None), np.clip(R, 0, None), K
