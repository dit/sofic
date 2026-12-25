"""Quantitative synchronization diagnostics :cite:`Wieczynski2026`."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Hashable
from dataclasses import dataclass
from numbers import Integral, Number, Real
from typing import Any

import networkx as nx
import numpy as np

from sofic.generators.mealy import MealyHMM
from sofic.graph import ATTR_EMISSION, ATTR_PROB

__all__ = [
    "PredictiveSeparation",
    "SynchronizationError",
    "predictive_separation",
    "predictive_separation_profile",
    "synchronization_error",
    "synchronization_error_bound",
    "synchronizing_words",
    "target_synchronization_radius",
]


@dataclass(frozen=True, slots=True)
class _Model:
    states: tuple[Hashable, ...]
    matrices: dict[Hashable, np.ndarray]
    pi: np.ndarray
    successors: dict[tuple[int, Hashable], int]


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _model(machine: MealyHMM) -> _Model:
    """Validate and extract a numeric, irreducible positive-support unifilar model."""
    if not isinstance(machine, MealyHMM):
        raise TypeError("machine must be a numeric MealyHMM")
    states = tuple(machine.reindex().states)
    n = len(states)
    if not n:
        raise ValueError("machine must have at least one state")
    index = {state: i for i, state in enumerate(states)}
    matrices: dict[Hashable, np.ndarray] = {}
    successors: dict[tuple[int, Hashable], int] = {}
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    for edge in machine.transitions():
        raw = edge.data.get(ATTR_PROB)
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Number):
            raise ValueError("edge probabilities must be numeric and real")
        try:
            p = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("edge probabilities must be numeric and real") from exc
        if not math.isfinite(p) or p < 0:
            raise ValueError("edge probabilities must be finite and nonnegative")
        if p == 0:
            continue
        symbol = edge.data.get(ATTR_EMISSION)
        if symbol is None:
            raise ValueError("positive edges must have an emission label")
        try:
            hash(symbol)
        except TypeError as exc:
            raise ValueError("emission labels must be hashable") from exc
        i, j = index[edge.source], index[edge.target]
        key = (i, symbol)
        if key in successors and successors[key] != j:
            raise ValueError("positive support must be unifilar")
        successors[key] = j
        matrices.setdefault(symbol, np.zeros((n, n), dtype=float))[i, j] += p
        graph.add_edge(i, j)
    transition = sum(matrices.values(), np.zeros((n, n), dtype=float))
    if not np.all(np.isfinite(transition)) or not np.allclose(transition.sum(axis=1), 1, rtol=1e-10, atol=1e-12):
        raise ValueError("transition rows must sum to one")
    if not nx.is_strongly_connected(graph):
        raise ValueError("positive support must be irreducible")
    # Solve the stationary equations directly, rather than using the initial law.
    a = transition.T - np.eye(n)
    a[-1, :] = 1
    b = np.zeros(n)
    b[-1] = 1
    try:
        pi = np.linalg.solve(a, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError("could not solve unique stationary law") from exc
    if not np.all(np.isfinite(pi)) or np.any(pi <= 0) or not np.allclose(pi @ transition, pi, rtol=1e-9, atol=1e-12):
        raise ValueError("could not verify stationary law numerically")
    pi /= pi.sum()
    return _Model(states, matrices, pi, successors)


def synchronizing_words(machine: MealyHMM, *, max_subsets: int = 100000) -> dict[Hashable, tuple | None]:
    """Return shortest words synchronizing to each target (:cite:`Wieczynski2026`, §3.1).

    The dictionary maps every state to a tuple of emission symbols, or ``None``
    if no word has that singleton endpoint set. The one-state witness is the
    empty tuple. Breadth-first search uses positive-probability support and
    iterates symbols in ``repr`` order. ``max_subsets`` is a positive integer
    counting distinct discovered nonempty subsets, including the initial set;
    exceeding it raises ``ValueError`` rather than returning partial results.
    The number of subsets can be exponential in the number of states.

    The input must be a nonempty numeric MealyHMM with stochastic rows,
    irreducible positive support and at most one positive successor per
    state/symbol. Invalid models raise ``ValueError`` (a wrong model type raises
    ``TypeError``). Periodicity is allowed; the initial distribution is ignored.
    """
    cap = _integer(max_subsets, "max_subsets", 1)
    model = _model(machine)
    n = len(model.states)
    result: dict[Hashable, tuple | None] = dict.fromkeys(model.states)
    start = frozenset(range(n))
    queue: deque[tuple[frozenset[int], tuple[Hashable, ...]]] = deque([(start, ())])
    seen = {start}
    symbols = sorted(model.matrices, key=repr)
    while queue:
        subset, word = queue.popleft()
        if len(subset) == 1:
            result[model.states[next(iter(subset))]] = word
            if all(w is not None for w in result.values()):
                break
        for symbol in symbols:
            nxt = frozenset(model.successors[i, symbol] for i in subset if (i, symbol) in model.successors)
            if nxt and nxt not in seen:
                if len(seen) >= cap:
                    raise ValueError("max_subsets budget exceeded")
                seen.add(nxt)
                queue.append((nxt, word + (symbol,)))
    return result


def target_synchronization_radius(machine: MealyHMM, *, max_subsets: int = 100000) -> float | int:
    """Return the maximum shortest target-word length (:cite:`Wieczynski2026`, §3.1).

    Returns infinity if any target has no synchronizing word and zero for a
    one-state model. ``max_subsets`` and model validation are as in
    :func:`synchronizing_words`; budget exhaustion raises ``ValueError``.
    This radius is not the minimum over targets (the reset threshold).
    """
    words = synchronizing_words(machine, max_subsets=max_subsets).values()
    return max((len(w) if w is not None else math.inf for w in words), default=0)


@dataclass(frozen=True, slots=True)
class PredictiveSeparation:
    """Future-law separation result (:cite:`Wieczynski2026`, §3.1).

    ``horizon`` is the word length; ``margin`` is the minimum pairwise total
    variation distance; ``pair`` contains a minimizing pair of distinct state
    labels. For one state, the vacuous margin is 1 and ``pair`` is ``None``.
    Values are floating-point estimates, not certified lower bounds.
    """

    horizon: int
    margin: float
    pair: tuple[Hashable, Hashable] | None


def _separation(model: _Model, horizon: int, cap: int) -> PredictiveSeparation:
    n = len(model.states)
    if n == 1:
        return PredictiveSeparation(horizon, 1.0, None)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    distances = np.zeros(len(pairs))
    overlaps = [False] * len(pairs)
    # Track positive support separately so overlap survives mass underflow.
    # Unifilarity gives at most one endpoint per starting state and word.
    stack = [(0, np.eye(n), tuple(range(n)))]
    symbols = sorted(model.matrices, key=repr, reverse=True)
    count = 1
    while stack:
        depth, masses, endpoints = stack.pop()
        if depth == horizon:
            laws = masses.sum(axis=1)
            distances += np.array([abs(laws[i] - laws[j]) / 2 for i, j in pairs])
            for k, (i, j) in enumerate(pairs):
                overlaps[k] |= endpoints[i] >= 0 and endpoints[j] >= 0
            continue
        for symbol in symbols:
            targets = tuple(model.successors.get((i, symbol), -1) if i >= 0 else -1 for i in endpoints)
            if any(i >= 0 for i in targets):
                count += 1
                if count > cap:
                    raise ValueError("max_words prefix budget exceeded")
                stack.append((depth + 1, masses @ model.matrices[symbol], targets))
    for k, overlap in enumerate(overlaps):
        if overlap and distances[k] >= 1.0:
            distances[k] = math.nextafter(1.0, 0.0)
    k = int(np.argmin(distances))
    i, j = pairs[k]
    return PredictiveSeparation(horizon, min(1.0, float(distances[k])), (model.states[i], model.states[j]))


def predictive_separation(machine: MealyHMM, horizon: int, *, max_words: int = 1000000) -> PredictiveSeparation:
    """Compare state-conditioned future laws (:cite:`Wieczynski2026`, §3.1).

    Return a frozen :class:`PredictiveSeparation` containing the minimum TV
    distance over distinct state pairs and a minimizing pair. ``horizon`` is a
    nonnegative integer; at zero, all future laws agree. A zero margin at a short
    horizon does not imply nonminimality. For one state the vacuous margin is 1.

    ``max_words`` is a positive integer bounding discovered positive-support
    prefix nodes, including the empty prefix, and raises ``ValueError`` on
    exhaustion. The one-state result needs no word enumeration. Costs can be
    exponential in the horizon. If a pair has overlapping support but its
    computed TV rounds to 1, its value is capped at the largest float below 1;
    support is tracked independently of numerical word masses. Other rounding
    and underflow can still affect results, and the margin is not a rigorously
    certified lower bound. Model validation is as in :func:`synchronizing_words`;
    the initial distribution is ignored.
    """
    horizon = _integer(horizon, "horizon", 0)
    cap = _integer(max_words, "max_words", 1)
    return _separation(_model(machine), horizon, cap)


def predictive_separation_profile(
    machine: MealyHMM, max_horizon: int, *, max_words: int = 1000000
) -> tuple[PredictiveSeparation, ...]:
    """Return separation results from horizon zero through ``max_horizon``.

    The nonnegative integer ``max_horizon`` is inclusive. Each element is a
    frozen :class:`PredictiveSeparation` as in :func:`predictive_separation`.
    The ``max_words`` prefix budget applies independently to each horizon, not
    to the profile as a whole; exhaustion raises ``ValueError``. The same
    numerical and model-validation limitations apply :cite:`Wieczynski2026`.
    """
    max_horizon = _integer(max_horizon, "max_horizon", 0)
    cap = _integer(max_words, "max_words", 1)
    model = _model(machine)
    return tuple(_separation(model, h, cap) for h in range(max_horizon + 1))


@dataclass(frozen=True, slots=True)
class SynchronizationError:
    """Stationary endpoint classification result (:cite:`Wieczynski2026`, Definition 22).

    ``length`` is the observed word length and ``value`` is the mean optimal
    endpoint classification error, not conditional entropy. ``method`` is
    ``'enumerate'`` or ``'monte_carlo'``. For enumeration, ``n_samples`` and
    ``standard_error`` are ``None``. For Monte Carlo, ``n_samples`` is the
    number of independent samples and ``standard_error`` is their sample
    standard deviation divided by its square root, or ``None`` for one sample.
    The standard error is not a confidence guarantee.
    """

    length: int
    value: float
    method: str
    n_samples: int | None
    standard_error: float | None


def synchronization_error(
    machine: MealyHMM,
    length: int,
    *,
    method: str = "enumerate",
    n_samples: int = 10000,
    rng: Any = None,
    max_words: int = 1000000,
) -> SynchronizationError:
    """Estimate stationary endpoint classification error (:cite:`Wieczynski2026`, Definition 22).

    Return a frozen :class:`SynchronizationError` for nonnegative integer
    ``length``. At zero the observation is empty. The stationary law is solved
    from the transitions, regardless of ``initial_distribution``; the model is
    not changed. This error probability is not conditional Shannon entropy.

    ``method='enumerate'`` sums unnormalized endpoint masses over all words
    without a probability cutoff. ``max_words`` bounds numerically supported
    prefix nodes, including the empty prefix; exhaustion raises ``ValueError``.
    Time can grow exponentially with length. Floating-point rounding and
    underflow can still affect the result, including rare words.

    ``method='monte_carlo'`` draws ``n_samples`` independent stationary words,
    using normalized filtering at each step. ``rng`` is passed to
    :func:`numpy.random.default_rng` (a seed, Generator, or None). The reported
    standard error is a sampling estimate, not a confidence guarantee; it is
    ``None`` when ``n_samples=1``. ``max_words`` is validated but does not limit
    Monte Carlo work. Both ``n_samples`` and ``max_words`` must be positive
    integers even when unused by the selected method. Model validation is as in
    :func:`synchronizing_words`.
    """
    length = _integer(length, "length", 0)
    n_samples = _integer(n_samples, "n_samples", 1)
    cap = _integer(max_words, "max_words", 1)
    if method not in ("enumerate", "monte_carlo"):
        raise ValueError("method must be 'enumerate' or 'monte_carlo'")
    model = _model(machine)
    symbols = sorted(model.matrices, key=repr)
    if method == "enumerate":
        stack = [(0, model.pi)]
        count = 1
        errors = []
        while stack:
            depth, mass = stack.pop()
            if depth == length:
                # Sum the nonmaximal entries directly to avoid cancellation.
                errors.append(math.fsum(float(x) for i, x in enumerate(mass) if i != int(np.argmax(mass))))
                continue
            for symbol in reversed(symbols):
                nxt = mass @ model.matrices[symbol]
                if np.any(nxt > 0):
                    count += 1
                    if count > cap:
                        raise ValueError("max_words prefix budget exceeded")
                    stack.append((depth + 1, nxt))
        return SynchronizationError(length, math.fsum(errors), method, None, None)
    generator = np.random.default_rng(rng)
    samples = np.empty(n_samples)
    for sample in range(n_samples):
        state = int(generator.choice(len(model.states), p=model.pi))
        posterior = model.pi.copy()
        for _ in range(length):
            probs = np.array([model.matrices[s][state].sum() for s in symbols])
            probs /= probs.sum()
            k = int(generator.choice(len(symbols), p=probs))
            symbol = symbols[k]
            state = model.successors[state, symbol]
            posterior = posterior @ model.matrices[symbol]
            posterior /= posterior.sum()
        samples[sample] = math.fsum(float(x) for i, x in enumerate(posterior) if i != int(np.argmax(posterior)))
    se = float(samples.std(ddof=1) / math.sqrt(n_samples)) if n_samples > 1 else None
    return SynchronizationError(length, float(samples.mean()), method, n_samples, se)


def synchronization_error_bound(n_states: int, length: int, *, separation: float, horizon: int = 1) -> float:
    """Return the capped Lemma 24 bound (:cite:`Wieczynski2026`).

    For ``K=n_states``, ``L=length``, ``D=horizon`` and ``gamma=separation``,
    this is ``min(1, (K-1)/2 * sqrt(1-gamma**2)**floor(L/D))``. For
    ``L < D`` the exponent is zero, even when ``gamma=1``. One state gives zero.
    ``n_states`` and ``horizon`` must be positive integers, ``length`` a
    nonnegative integer and ``separation`` a finite real in [0, 1]; booleans
    are not accepted. Invalid inputs raise ``ValueError``.

    The theoretical bound requires the lemma's hypotheses, including a valid
    lower bound on predictive separation. Floating-point margins computed by
    this module are estimates, not automatically certified lower bounds.
    """
    n_states = _integer(n_states, "n_states", 1)
    length = _integer(length, "length", 0)
    horizon = _integer(horizon, "horizon", 1)
    if isinstance(separation, (bool, np.bool_)) or not isinstance(separation, Real):
        raise ValueError("separation must be a finite real in [0, 1]")
    gamma = float(separation)
    if not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("separation must be a finite real in [0, 1]")
    return min(1.0, (n_states - 1) / 2 * math.sqrt((1 - gamma) * (1 + gamma)) ** (length // horizon))
