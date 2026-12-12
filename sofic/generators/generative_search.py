r"""Search for minimal-state-entropy generators, bracketing the generative complexity.

:func:`generative_model` builds (when needed) a bidirectional presentation and runs the full
pipeline. :func:`generative_model_from_bidirectional` runs the same search when the bidirectional
machine is already known. Both return the best generator they can verify together with a rigorous
bracket :math:`[\text{lower}, \text{upper}]` on the generative complexity
:math:`C_g` of Löhr & Ay :cite:`LohrAy2009`:

1. *Lower bounds.* Excess entropy; support-type and flow bounds when the joint has few maximal rectangles;
   the certified coverage bound (:mod:`~sofic.generators.coverage_bound`), the informative one on
   full supports, where the support-type bound vanishes; and coverage with caps on the heaviest
   generator states from the generator equations (:mod:`~sofic.generators.generator_caps`,
   ``generator_caps`` explicit states), which can exceed :math:`\op{G}{S^+ : S^-}`. Both coverage stages are
   skipped once the cheaper bounds meet the smaller ε-machine entropy, and at cryptic order at most 1 the
   generator coverage bound waits for the exact path and runs only if that leaves the bracket open.
2. *Persistent crypticity.* Logs the cryptic orders :math:`\kappa^\pm` and the persistent crypticities of the
   block processes, :math:`\H{S^+_L \mid X_{0:}}` and :math:`\H{S^-_0 \mid X_{:L}}`, which vanish exactly from
   :math:`L = \kappa`. When both :math:`p.\chi^\pm` vanish on the bidirectional edge (cryptic order at most 1),
   :math:`C_g = \op{G}{S^+ : S^-}` and the *exact path* runs
   (:mod:`~sofic.generators.separating_generators`): a least-entropy separating decomposition with at most
   :math:`K(P)` terms, exact on rectangle-free components and from SCIP otherwise, whose generator is written
   down directly; SCIP's dual bound enters ``lower`` as a numerical bound (``lower_certified`` False). When the
   exact path leaves the bracket open, the certified heaviest-term bound on :math:`\op{G}{S^+ : S^-}`
   (:func:`~sofic.generators.exact_ci_bounds.heaviest_term_bound`) runs right after it, aimed at the best
   generator. Without PySCIPOpt, components with rectangles fall back to multistart descents and the lower
   bounds below. For
   cryptic order 2 or 3 the lookahead generator
   (:func:`~sofic.generators.separating_generators.lookahead_generator`) is offered as a candidate.
3. *Exact optima + kernel LP.* Enumerate :math:`\op{G}{S^+ : S^-}` optima; optional
   :func:`~sofic.generators.coupled_generators.bilevel_search` when none generate; then an
   **entropy-ordered sweep** over all multistart separating decompositions (not only
   :math:`\op{G}` optima) up to the current best upper bound.
4. *Upper bounds:* ε-machines, line-split seeds from the exact optima
   (:func:`~sofic.generators.coupled_generators.line_split_seeds`), exact one-sided generators from the simplex-chain
   search (:func:`~sofic.generators.simplex_chains.simplex_chain_search`, ``simplex_chains``; a quarter of the
   remaining budget, or 2 s per side without one, stopping once a generator meets the lower bound), memory lifts,
   the exact minimal functional generator
   (:func:`~sofic.generators.functional_generators.functional_cover_search`), lifted channels
   (small joints), coupled search, and a belief-free search over HMM symbol matrices
   (:func:`~sofic.generators.hmm_search.hmm_generator_search`, ``hmm_search``), which reaches generators the
   belief-parameterized searches miss.
5. *Final lower bound.* While the bracket is open, the generator heaviest-term bound
   (:func:`~sofic.generators.exact_ci_bounds.generator_heaviest_term_bound`, ``generator_heaviest_term``)
   aims at the verified upper bound with the rest of the budget, on joints with at most 14 causal states
   (7 without a budget, where it is capped at 2,000 boxes).
6. *Restricted global bound* (opt-in, ``global_bound``; runs after the belief-free search). SCIP's lower bound
   on the state entropy of generators with at most ``global_bound_states`` states
   (:func:`~sofic.generators.global_bound.generator_global_bound`; default :math:`K(P)`, lowered to fit the
   variable cap) is reported as ``restricted_lower``. When the cryptic order is at most 1 and the bound runs at
   :math:`K(P)` states, a minimal generator has that many states, so it enters ``lower`` as well (numerical).
   Otherwise it does not: no bound on the number of states of a minimal generator is known when :math:`p.\chi`
   is positive. SCIP's solution, polished by the belief-free search, is offered as a candidate.
7. *Strassen bound* (opt-in, ``strassen_bound``; runs right after the simplex-chain search, with a quarter of the
   remaining budget, or 30 s per side without one). On each side, a lower bound on the state entropy of the
   generators sufficient on that side, with any number of states
   (:func:`~sofic.generators.strassen_bound.strassen_lower_bound`, seeded with the side's chain), is reported as
   ``strassen_lower``, and ``strassen_certified`` when it meets that side's least value. It is not part of ``lower``:
   it bounds :math:`C_g` only if some minimal generator is one-sided.

*Truncated builds.* When the reverse ε-machine is infinite, the bidirectional machine is a finite truncation
(``bidir_class`` ``"truncated"`` in the build stage, for bidirectional input as well). Its generators are
word-verified against the forward machine, so ``upper`` holds for the process, but the lower bounds computed on it
bound the truncation. :func:`generative_model` skips those stages (the excess entropy, stage 1, SCIP's dual bound on
the exact path, the heaviest-term bounds, the restricted global bound and the Strassen bound) and reports the larger
future-window generator coverage bound at :math:`L = 2` and 3
(:func:`~sofic.generators.generator_problem_spec.window_spec`), a
lower bound on :math:`C_g` :cite:`LohrAy2009` that needs only the forward machine, computed first with at most 30%
of the budget. With a budget the searches then stop a fifth of it early, and a bracket still open gets a second pass
with the time left: the branch and bound of the length with the larger bound resumes from its open boxes for ten
times as many, so the bound only rises. :func:`minimal_wyner_model` reports ``lower`` 0 there.

*Exploding builds.* When the reverse mixed-state presentation does not close (``bidir_class`` ``"explosion"``),
or with a budget the build does not finish within half of it, :func:`generative_model` brackets :math:`C_g` from
the forward machine alone: ``lower`` is the same future-window bound (with the second pass on the time the search
leaves), and ``upper`` the least state entropy among the forward ε-machine and the belief-free HMM search's
generators, word-verified against the forward machine. The stages that need the reverse ε-machine are logged as
skipped, and ``decomposition`` is ``None``. Other failed builds raise, as do :func:`minimal_wyner_model` and
:func:`~sofic.generators.functional_generators.minimal_functional_generator` on any failed build.

Every candidate is word-verified. ``certified`` reports when ``lower`` meets ``upper``.
:func:`minimal_wyner_model` runs the same stages ranked by :math:`\I{W : S^+, S^-}`; the functional
variant lives in :mod:`~sofic.generators.functional_generators`.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from sofic.exceptions import MixedStateExplosionError, StochasticValidationError
from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
from sofic.generators.coupled_generators import (
    CoupledGenerativeModel,
    CoupledSearchResult,
    _GeneratorProblem,
    _model_from_kernel,
    _optimize_coupled,
    bilevel_search,
    coupled_search,
    first_generating_separator,
    generator_kernel,
    generator_state_cap,
    line_split_seeds,
    memory_lift,
    memory_lift_search,
    polish_separating_channel,
    separating_decomposition_channels,
    separating_optima,
    systematic_coupled_seeds,
    targeted_line_split_seeds,
)
from sofic.generators.epsilon_machine import EpsilonMachine
from sofic.generators.exact_ci_bounds import generator_heaviest_term_bound, heaviest_term_bound
from sofic.generators.generator_bounds import (
    flow_bound_result,
    maximal_rectangles,
    support_exact_cover_bound,
    support_type_bound,
)
from sofic.generators.hmm_search import coupled_seed_from_hmm, hmm_generator_search
from sofic.generators.separating_generators import (
    _block_persistent_crypticities,
    lookahead_generator,
    reduce_decomposition,
    separating_decomposition,
    support_bound_states,
    theorem_generator,
)
from sofic.generators.simplex_chains import SimplexChainResult, simplex_chain_search
from sofic.generators.word_bound import WordBound, word_bound
from sofic.graph import ATTR_EMISSION, ATTR_PROB, TransitionGraph

_MAX_RECTANGLES = 7
_FLOW_THRESHOLDS = ((0.6,), (0.55, 0.65))
_CERT_TOL = 1e-6
_LIFTED_ATOL = 1e-8
_LINE_SPLIT_FLOORS = (1e-2, 1e-3, 1e-5)
# Bracket width (bits) above which the costly targeted line-split search runs.
_TARGETED_GAP = 1e-2
# ``I[S+ : S- | W]`` (bits) above which a channel is not treated as an exact decomposition.
_SEPARATION_ATOL = 1e-9
# Causal-state pairs above which the dit fallbacks are skipped: dit's optimizers take no deadline, and
# on 4-state survey joints with 30-70 pairs they spent 190-760 s of a 900 s budget (95 pairs: over 10 min).
_DIT_MAX_PAIRS = 30
# The heaviest-term bound branches over |S+| + |S-| - 1 coordinates; run it only up to this many causal
# states (|S+| + |S-|), where it converges within a stage budget.
_HEAVIEST_TERM_MAX_DIMS = 7
# Node cap for the final generator heaviest-term stage when there is no time budget (about 10 s on
# 2 x 2 and 3 x 3 joints); with a budget the deadline governs, and joints up to this many causal states
# are worth it (900 s raised the bound on 3 x 5 to 3 x 11 joints of the binary 3-state dataset too).
_GENERATOR_HEAVIEST_TERM_NODES = 2_000
_GENERATOR_HEAVIEST_TERM_MAX_DIMS = 14
# Share of a time budget kept for that stage, or for the second future-window pass on a truncation: the upper-bound
# searches stop this much early.
_GENERATOR_HEAVIEST_TERM_SHARE = 0.2
# Future-window coverage bound on truncated builds: boxes per explicit cap by window length (2 to 9 minutes per
# 3-state process without a deadline), and the share of a time budget it may use. With a budget, a bracket still
# open after the searches gets a second pass with the time left, resuming the length with the larger bound for
# this many times its boxes.
_WINDOW_NODES = {2: (1000, 2000), 3: (300, 600)}
_WINDOW_SHARE = 0.3
_WINDOW_SECOND_PASS = 10
# Stages of the bracket search that need the reverse ε-machine, skipped when its build explodes.
_REVERSE_STAGES = (
    "lower bounds",
    "exact path",
    "simplex-chain search",
    "memory lifts",
    "functional cover search",
    "lifted channel",
    "universal coupled search",
    "generator heaviest-term bound (certified)",
)
# The restricted global bound runs only on SCIP models up to this many variables (two-step flows included;
# 3-state binary processes at 4 states have about 1,200), and for this many seconds when there is no budget.
_GLOBAL_BOUND_MAX_VARS = 2_000
_GLOBAL_BOUND_SECONDS = 120.0
# SCIP solution states lighter than this are dropped before the belief-free polish.
_GLOBAL_BOUND_MIN_WEIGHT = 1e-6
# Seconds per SCIP run of the exact path (two settings per component with rectangles) when there is no budget.
_EXACT_PATH_SECONDS = 60.0
# The lookahead generator runs for cryptic orders 2 .. this, on block machines with at most this many states
# (|S+| |A|^(kappa - 1) bounds them); it took at most 1.3 s on the 3-state archive.
_LOOKAHEAD_MAX_KAPPA = 3
_LOOKAHEAD_MAX_STATES = 64
# Seconds per side of the simplex-chain search when there is no budget (on the 3-state archive half the final
# generators came within 0.6 s and 90% within 8 s); with one, the search gets a quarter of what is left.
_SIMPLEX_CHAIN_SECONDS = 2.0
# The Strassen bound adds at most this many cuts per side, and gets this many seconds per side when there is no
# budget; with one, it gets a quarter of what is left.
_STRASSEN_CUTS = 30
_STRASSEN_SECONDS = 30.0


def _entropy(p: np.ndarray) -> float:
    p = np.asarray(p, float)
    p = p[p > 1e-15]
    return float(-(p * np.log2(p)).sum())


@dataclass
class GenerativeModelResult:
    """Best verified generator and a bracket on the minimized objective.

    ``objective`` names what ``upper`` and ``lower`` bound: ``"entropy"`` (state entropy, the generative
    complexity :math:`C_g`), ``"wyner"`` (:math:`\\I{W : S^+, S^-}` over generators) or ``"functional"``
    (state entropy over generators whose state is a function of :math:`(S^+, S^-)`).
    ``budget_exhausted`` is set when a ``time_budget`` ran out and later stages were skipped; the bracket
    is still valid, just possibly wider. Each ``stages`` entry records ``elapsed`` seconds.

    ``n_g_optima_generating``, ``separating_variables_generate`` and ``cg_exceeds_g`` report the kernel LP
    (:func:`~sofic.generators.coupled_generators.generator_kernel`), whose one-step generator equations
    are necessary but not sufficient. A failed kernel LP rules an exact-common-information optimum out as a
    generator state, so ``cg_exceeds_g=True`` (no optimum found passes) is evidence that :math:`C_g` exceeds
    :math:`\\op{G}{S^+ : S^-}`, though only over the optima found. A passing kernel LP is only a candidate:
    ``cg_exceeds_g=False`` does not prove :math:`C_g = \\op{G}{S^+ : S^-}`. ``model`` and ``upper`` always come
    from a candidate whose word process was checked against the source (``_reproduction_error``);
    ``reproduction_error`` is that deviation, and ``certified`` requires it to be within the certification
    tolerance. ``word_bound`` (:func:`~sofic.generators.word_bound.word_bound`) bounds that deviation at every word
    length: ``word_bound(n)`` is at least the sum over words of length ``n`` of the differences of their probabilities.
    ``structure`` describes the generator: its state count and weights, whether its state is a
    function of :math:`(S^+, S^-)` (``functional``), and the largest violation of the lifting conditions
    (``lifting_residual``, bits; ``lifted`` when it vanishes, so the lift of its channel generates too).
    ``decomposition`` holds the generator itself as plain lists, for saving and later study: state names (as in
    ``model``), forward and reverse causal-state labels, symbols, weights ``pi``, beliefs ``Q`` (over
    :math:`S^+`) and ``R`` (over :math:`S^-`), and the kernel ``K[w][x][w']``.

    ``restricted_lower`` (set by the opt-in ``global_bound`` stage) bounds the state entropy of generators with at
    most ``restricted_states`` states only (:func:`~sofic.generators.global_bound.generator_global_bound`). It is
    numerical, and it is not part of ``lower`` or ``certified``, since a minimal generator might have more
    states, except when the cryptic order is at most 1 and ``restricted_states`` is at least :math:`K(P)`.

    ``strassen_lower`` (set by the opt-in ``strassen_bound`` stage) maps each side (``"reverse"``, ``"forward"``) to a
    lower bound on the state entropy of the generators that are sufficient on that side, with any number of states
    (:func:`~sofic.generators.strassen_bound.strassen_lower_bound`), and ``strassen_certified`` says whether the side's
    bound is that side's least value (to 1e-6). The bounds are numerical, and not part of ``lower`` or ``certified``:
    they bound :math:`C_g` only if some minimal generator is one-sided, which is open.
    """

    model: CoupledGenerativeModel
    upper: float
    lower: float
    upper_source: str
    lower_source: str
    exact_common_information_estimate: float | None
    separating_variables_generate: bool
    stages: list[dict[str, Any]] = field(default_factory=list)
    persistent_crypticity_theorem_applies: bool = False
    n_g_optima: int = 0
    n_g_optima_generating: int = 0
    cg_exceeds_g: bool | None = None
    lower_certified: bool = True
    objective: str = "entropy"
    budget_exhausted: bool = False
    reproduction_error: float | None = None
    word_bound: WordBound | None = None
    structure: dict[str, Any] | None = None
    decomposition: dict[str, Any] | None = None
    restricted_lower: float | None = None
    restricted_states: int | None = None
    strassen_lower: dict[str, float] | None = None
    strassen_certified: dict[str, bool] | None = None

    @property
    def certified(self) -> bool:
        """Whether the bounds meet (to 1e-6 bits) and the model's word process is the source's (to 1e-6)."""
        reproduced = self.reproduction_error is None or self.reproduction_error <= _CERT_TOL
        return self.upper - self.lower <= _CERT_TOL and reproduced

    @property
    def gap(self) -> float:
        return self.upper - self.lower

    @property
    def g_optima_generate(self) -> bool:
        """Whether some :math:`\\op{G}{S^+ : S^-}` optimum passed the generator kernel LP (a necessary condition)."""
        return self.n_g_optima_generating > 0


def _reliability_summary(result: GenerativeModelResult) -> dict[str, Any]:
    return {
        "stage": "reliability summary",
        "objective": result.objective,
        "certified": result.certified,
        "gap": result.gap,
        "upper": result.upper,
        "lower": result.lower,
        "upper_source": result.upper_source,
        "lower_source": result.lower_source,
        "lower_certified": result.lower_certified,
        "n_g_optima": result.n_g_optima,
        "n_g_optima_generating": result.n_g_optima_generating,
        "cg_exceeds_g": result.cg_exceeds_g,
        "separating_variables_generate": result.separating_variables_generate,
        "persistent_crypticity_theorem_applies": result.persistent_crypticity_theorem_applies,
        "budget_exhausted": result.budget_exhausted,
        "reproduction_error": result.reproduction_error,
        "word_bound_100": None if result.word_bound is None else result.word_bound(100),
        "structure": result.structure,
        "restricted_lower": result.restricted_lower,
        "restricted_states": result.restricted_states,
        "strassen_lower": result.strassen_lower,
        "strassen_certified": result.strassen_certified,
    }


def _generator_structure(problem: _GeneratorProblem, seed: tuple[np.ndarray, ...], cutoff: float) -> dict[str, Any]:
    """State weights, functionality and lifting residual of a generator ``(pi, Q, R, K)``."""
    pi, Q, R = (np.asarray(part, dtype=float) for part in seed[:3])
    active = pi > cutoff
    lifted = problem.lifted
    rows_plus, rows_minus = lifted.plus.argmax(axis=1), lifted.minus.argmax(axis=1)
    channel = (pi[active] * Q[active][:, rows_plus].T * R[active][:, rows_minus].T) / lifted.p[:, None]
    channel /= channel.sum(axis=1, keepdims=True)
    residual = float(lifted.markov_residual(channel))
    return {
        "n_states": int(active.sum()),
        "weights": sorted((float(w) for w in pi[active] / pi[active].sum()), reverse=True),
        "functional": bool(((channel > cutoff).sum(axis=1) == 1).all()),
        "lifting_residual": residual,
        "lifted": residual <= _LIFTED_ATOL,
    }


def _generator_decomposition(problem: _GeneratorProblem, seed: tuple[np.ndarray, ...], cutoff: float) -> dict[str, Any]:
    """``(pi, Q, R, K)`` of the states kept in the model, with labels, as JSON-ready lists."""
    pi, Q, R, K = (np.asarray(part, dtype=float) for part in seed[:4])
    active = [w for w in range(len(pi)) if pi[w] > cutoff]
    pairs = problem.lifted.pairs
    kernel = []
    for w in active:  # as in the model: entries below the cutoff dropped, rows renormalized
        row = K[w][:, active]
        row = np.where(row > cutoff, row, 0.0)
        kernel.append((row / row.sum()).tolist())
    return {
        "states": [f"G{i}" for i in range(len(active))],
        "forward_states": [repr(s) for s in sorted({pair[0] for pair in pairs}, key=repr)],
        "reverse_states": [repr(s) for s in sorted({pair[1] for pair in pairs}, key=repr)],
        "symbols": [repr(x) for x in problem.symbols],
        "pi": (pi[active] / pi[active].sum()).tolist(),
        "Q": Q[active].tolist(),
        "R": R[active].tolist(),
        "K": kernel,
    }


class _StageLog(list):
    """Stage log whose entries record ``elapsed`` seconds since the search started."""

    def __init__(self) -> None:
        super().__init__()
        self.start = time.monotonic()

    def append(self, entry: dict[str, Any]) -> None:
        entry.setdefault("elapsed", time.monotonic() - self.start)
        super().append(entry)


def _finalize_result(result: GenerativeModelResult) -> GenerativeModelResult:
    if not result.stages or result.stages[-1].get("stage") != "reliability summary":
        result.stages.append(_reliability_summary(result))
    return result


def _persistent_criteria(problem: _GeneratorProblem) -> tuple[float, float]:
    lifted = problem.lifted
    J = np.einsum("pb,pxq,qa->bxa", lifted.minus, lifted.edges, lifted.plus)
    h_joint = _entropy(J.ravel())
    return h_joint - _entropy(J.sum(axis=2).ravel()), h_joint - _entropy(J.sum(axis=0).ravel())


def _wyner_information(problem: _GeneratorProblem, seed: tuple[np.ndarray, ...]) -> float:
    r"""``I[W : S+, S-]`` of a generator seed: ``H[S+, S-] - sum_w pi_w (H[Q_w] + H[R_w])``.

    Every generator state separates the causal states, so ``H[S+, S- | W] = H[S+ | W] + H[S- | W]``.
    """
    pi, Q, R = seed[0], seed[1], seed[2]
    h_given_w = sum(float(pi[w]) * (_entropy(Q[w]) + _entropy(R[w])) for w in range(len(pi)))
    return max(0.0, _entropy(problem.p_pair) - h_given_w)


def _cryptic_orders(
    bidir: BidirectionalEpsilonMachine, deadline: float | None = None
) -> tuple[int | float, int | float] | None:
    """``(kappa+, kappa-)`` from the forward and reverse ε-machines, or ``None`` if either fails or ``deadline`` (a
    :func:`time.monotonic` value) passes first."""
    try:
        forward = bidir.forward_machine.cryptic_order(deadline=deadline)
        return forward, bidir.reverse_machine.cryptic_order(deadline=deadline)
    except Exception:  # noqa: BLE001 - only logged
        return None


def _theorem_applies(problem: _GeneratorProblem, *, atol: float = 1e-10) -> bool:
    f_crit, r_crit = _persistent_criteria(problem)
    return f_crit < atol and r_crit < atol


class _BuildExplosionError(MixedStateExplosionError):
    """A bidirectional build that exploded, with the forward ε-machine and the build log."""

    def __init__(self, message: str, forward: EpsilonMachine, meta: dict[str, Any]) -> None:
        super().__init__(message)
        self.forward = forward
        self.meta = meta


def resolve_bidirectional(
    machine: BidirectionalEpsilonMachine | EpsilonMachine,
    *,
    reverse_max_states: int = 10_000,
    use_ladder: bool = True,
    time_budget: float | None = None,
) -> tuple[BidirectionalEpsilonMachine, dict[str, Any]]:
    """Build or accept a bidirectional ε-machine for generator search.

    A bidirectional input is classed as a build would be: ``"truncated"`` when the reverse ε-machine of its
    forward machine is infinite, ``"finite"`` otherwise. A failed build raises
    :class:`~sofic.exceptions.StochasticValidationError` (a
    :class:`~sofic.exceptions.MixedStateExplosionError` when it exploded).
    """
    from sofic.generators.bidirectional_build import try_build_bidirectional

    if isinstance(machine, BidirectionalEpsilonMachine):
        finite = machine.forward_machine.reverse_epsilon_machine_is_finite()
        return machine, {"bidir_class": "finite" if finite else "truncated", "source": "bidirectional input"}
    forward = machine if isinstance(machine, EpsilonMachine) else EpsilonMachine.from_hmm(machine)
    built = try_build_bidirectional(
        forward, reverse_max_states=reverse_max_states, use_ladder=use_ladder, time_budget=time_budget
    )
    meta: dict[str, Any] = {
        "bidir_class": built.preflight.bidir_class,
        "reverse_max_states": built.preflight.reverse_max_states,
        "reverse_recurrence_finite": built.preflight.reverse_recurrence_finite,
        "pe_drift": built.pe_drift,
        "edge_stabilized": built.edge_stabilized,
        "budget_exhausted": built.budget_exhausted,
    }
    if built.preflight.error:
        meta["build_error"] = built.preflight.error
    if built.bidir is None:
        message = f"generative_model: bidirectional build failed ({built.preflight.bidir_class})"
        if built.preflight.bidir_class == "explosion":
            raise _BuildExplosionError(message, forward, meta)
        raise StochasticValidationError(message)
    return built.bidir, meta


def _window_stage(length: int) -> str:
    return f"future-window generator coverage bound (L={length})"


def _future_window_bound(
    forward: EpsilonMachine, *, explicit: int, k_max: int, deadline: float | None
) -> tuple[float, str, list[dict[str, Any]], dict[int, tuple[_GeneratorProblem, dict[int, list]]]]:
    """The larger future-window generator coverage bound over the lengths of ``_WINDOW_NODES``, its source, its
    log and, by length, the window problem with the open leaves of its branch and bound (for
    :func:`_second_window_pass`); a lower bound on :math:`C_g` from the forward machine alone. ``deadline`` is
    split evenly between the lengths; the bounds stay valid past it, only looser."""
    from sofic.generators.generator_caps import _resumable_coverage_bound
    from sofic.generators.generator_problem_spec import window_spec

    value, source, log, resume = 0.0, "trivial lower bound", [], {}
    for i, (length, nodes) in enumerate(_WINDOW_NODES.items()):
        stop = None
        if deadline is not None:
            now = time.monotonic()
            stop = now + max(0.0, deadline - now) / (len(_WINDOW_NODES) - i)
        problem = _GeneratorProblem.from_spec(window_spec(forward, length))
        cov, leaves = _resumable_coverage_bound(problem, k_max=k_max, explicit=explicit, max_nodes=nodes, deadline=stop)
        resume[length] = (problem, leaves)
        log.append({"stage": _window_stage(length), "value": cov.value, "caps": cov.caps})
        if cov.value > value:
            value, source = cov.value, _window_stage(length)
    return value, source, log, resume


def _second_window_pass(
    forward: EpsilonMachine,
    *,
    explicit: int,
    k_max: int,
    deadline: float,
    source: str,
    resume: dict[int, tuple[_GeneratorProblem, dict[int, list]]] | None,
) -> dict[str, Any]:
    """Log entry of the future-window generator coverage bound continued until ``deadline`` on a bracket still open
    after the searches. The branch and bound of the length that gave the first pass's bound (``source``) resumes
    from its open leaves (``resume``, from :func:`_future_window_bound`) for ``_WINDOW_SECOND_PASS`` times its
    boxes, so the bound only rises; without them the longest window starts afresh."""
    from sofic.generators.generator_caps import _resumable_coverage_bound
    from sofic.generators.generator_problem_spec import window_spec

    length = next((L for L in _WINDOW_NODES if source == _window_stage(L)), max(_WINDOW_NODES))
    problem, leaves = (resume or {}).get(length, (None, None))
    if problem is None:
        problem = _GeneratorProblem.from_spec(window_spec(forward, length))
    nodes = tuple(_WINDOW_SECOND_PASS * n for n in _WINDOW_NODES[length])
    cov, _ = _resumable_coverage_bound(
        problem, k_max=k_max, explicit=explicit, max_nodes=nodes, deadline=deadline, leaves=leaves
    )
    stage = f"future-window generator coverage bound (L={length}, second pass)"
    return {"stage": stage, "value": cov.value, "caps": cov.caps}


def _model_from_matrices(
    symbols: Sequence[Any], matrices: Sequence[np.ndarray], pi: np.ndarray, alphabet: frozenset[Any], cutoff: float
) -> CoupledGenerativeModel:
    """The generator with symbol matrices ``matrices`` (in ``symbols`` order), started from ``pi``; states of weight
    at most ``cutoff`` are dropped and smaller entries cleared, as in
    :func:`~sofic.generators.coupled_generators._model_from_kernel`."""
    pi = np.asarray(pi, dtype=float)
    T = [np.asarray(M, dtype=float) for M in matrices]
    active = [w for w in range(len(pi)) if pi[w] > cutoff]
    names = {w: f"G{i}" for i, w in enumerate(active)}
    graph = TransitionGraph()
    for w in active:
        graph.add_state(names[w])
    for w in active:
        row = np.array([M[w, active] for M in T])
        row = np.where(row > cutoff, row, 0.0)
        row /= row.sum()
        for xi, x in enumerate(symbols):
            for j, v in enumerate(active):
                if row[xi, j] > 0:
                    graph.add_transition(names[w], names[v], **{ATTR_PROB: float(row[xi, j]), ATTR_EMISSION: x})
    mass = pi[active] / pi[active].sum()
    model = CoupledGenerativeModel(
        graph=graph,
        initial_distribution={names[w]: float(m) for w, m in zip(active, mass, strict=True)},
        observation_alphabet=alphabet,
    )
    model.validate()
    return model


def _forward_only_result(
    forward: EpsilonMachine,
    build_meta: dict[str, Any],
    *,
    explicit: int,
    k_max: int,
    hmm_search: bool,
    hmm_search_starts: int,
    global_bound: bool,
    strassen_bound: bool,
    reproduction_atol: float,
    time_budget: float | None,
    rng: np.random.Generator | None,
) -> GenerativeModelResult:
    """The bracket on :math:`C_g` from the forward ε-machine alone, for a process whose bidirectional build exploded.

    ``lower`` is the future-window generator coverage bound, computed first with at most 30% of ``time_budget``.
    ``upper`` is the least state entropy among the forward ε-machine and the belief-free HMM search's generators
    (the rest of the budget, split evenly between the state counts), each word-verified against the forward machine.
    When the bracket is still open, the time the search leaves goes to a second window pass, which resumes the
    first. The stages that need the reverse ε-machine are logged as skipped.
    """
    from sofic.generators.hmm_search import _stationary
    from sofic.generators.matrices import emission_tensors, symbol_matrices
    from sofic.generators.minimal_generative_model import _reproduction_error, _reproduction_length

    log = _StageLog()
    log.append({"stage": "bidirectional build", **build_meta})
    end = None if time_budget is None else log.start + time_budget
    stop = None if time_budget is None else log.start + _WINDOW_SHARE * time_budget
    lower, lower_source, window_log, resume = _future_window_bound(
        forward, explicit=explicit, k_max=k_max, deadline=stop
    )
    for entry in window_log:
        log.append(entry)
    optional = (
        *(("restricted global bound",) if global_bound else ()),
        *(("Strassen bound",) if strassen_bound else ()),
    )
    for stage in (*_REVERSE_STAGES, *optional):
        log.append({"stage": stage, "skipped": "needs the reverse ε-machine"})

    mats = symbol_matrices(forward.to_mealy())
    symbols = list(mats)
    T = [np.asarray(mats[x], dtype=float) for x in symbols]
    pi = _stationary(np.sum(T, axis=0))
    candidates = [(_entropy(pi), "epsilon machine", T, pi)]
    log.append({"stage": "epsilon machine", "value": candidates[0][0]})
    if hmm_search:
        ks = range(len(pi), len(pi) + (3 if end is not None else 2))
        n_starts = hmm_search_starts if end is not None else 2
        found = 0
        for i, k in enumerate(ks):
            now = time.monotonic()
            if end is not None and now >= end:
                break
            deadline = None if end is None else now + (end - now) / (len(ks) - i)
            for res in hmm_generator_search(forward, k, starts=n_starts, rng=rng, deadline=deadline)[:2]:
                name = f"belief-free HMM k={k} (start {res.start})"
                log.append({"stage": name, "value": res.entropy, "word_residual": res.word_residual})
                candidates.append((res.entropy, name, list(res.matrices), np.asarray(res.pi, dtype=float)))
                found += 1
        log.append({"stage": "belief-free HMM search", "k": list(ks), "starts": n_starts, "generators": found})

    length = _reproduction_length(forward)
    for _, name, matrices, weights in sorted(candidates, key=lambda c: c[0]):
        model = _model_from_matrices(symbols, matrices, weights, forward.observation_alphabet, 1e-9)
        error = float(_reproduction_error(model, forward, max_length=length))
        if error > reproduction_atol:
            continue
        start, model_mats = emission_tensors(model)
        start = np.asarray(start, dtype=float)
        drift = start @ sum(np.asarray(M, dtype=float) for M in model_mats.values()) - start
        if float(np.abs(drift).max()) > reproduction_atol:
            continue
        upper = _entropy(start)
        exhausted = end is not None and time.monotonic() >= end
        if end is not None and not exhausted and upper - lower > _CERT_TOL:
            entry = _second_window_pass(
                forward, explicit=explicit, k_max=k_max, deadline=end, source=lower_source, resume=resume
            )
            log.append(entry)
            if entry["value"] > lower:
                lower, lower_source = entry["value"], entry["stage"]
        return _finalize_result(
            GenerativeModelResult(
                model=model,
                upper=upper,
                lower=float(min(lower, upper)),
                upper_source=name,
                lower_source=lower_source,
                exact_common_information_estimate=None,
                separating_variables_generate=False,
                stages=log,
                budget_exhausted=exhausted,
                reproduction_error=error,
                word_bound=word_bound(model, forward),
                structure={
                    "n_states": len(start),
                    "weights": sorted((float(w) for w in start), reverse=True),
                    "functional": None,
                    "lifting_residual": None,
                    "lifted": None,
                },
            )
        )
    raise StochasticValidationError("generative_model: no generator of the forward ε-machine reproduces it")


def _channel_matrix(problem: _GeneratorProblem, channel: dict) -> np.ndarray:
    states = sorted({w for row in channel.values() for w in row}, key=repr)
    return np.array([[channel[pair].get(w, 0.0) for w in states] for pair in problem.lifted.pairs])


def _coverage_lower_bound(
    joint: dict[tuple, float],
    rng: np.random.Generator,
    *,
    mu_starts: int,
    certified: bool,
    k_max: int = 8,
    certified_only: bool = False,
) -> tuple[float, dict[str, float], bool]:
    from sofic.generators.coverage_bound import (
        coverage_bound,
        coverage_entropy_lower,
        joint_matrix,
        mu1_search,
        mu_k_bilinear,
    )

    m, _, _ = joint_matrix(joint)
    seed = int(rng.integers(0, 2**31))
    if certified:
        cov = coverage_bound(m, k_max=k_max, seed=seed)
        meta: dict[str, float | int | bool | tuple[float, ...]] = {
            "mu_1": cov.mu1,
            "k_used": cov.k_used,
            "caps": cov.caps,
            "certified": cov.certified,
        }
        if certified_only and not cov.certified:
            return float("-inf"), {**meta, "skipped": True}, False
        return cov.value, meta, cov.certified
    if certified_only:
        return float("-inf"), {"certified": False, "skipped": True}, False
    mu1 = mu1_search(m, seed=seed, maxiter=min(250, mu_starts * 8))
    mu2 = mu_k_bilinear(m, 2, starts=min(40, mu_starts))
    caps = (mu1, mu2)
    return coverage_entropy_lower(caps), {"mu_1": mu1, "mu_2": mu2, "certified": False}, False


def _try_best_candidate(
    problem: _GeneratorProblem,
    reference: Any,
    length: int,
    candidates: list[tuple[float, str, tuple[np.ndarray, ...]]],
    *,
    lower: float,
    lower_source: str,
    lower_certified: bool,
    g_estimate: float | None,
    theorem: bool,
    n_g_optima: int,
    n_generating: int,
    cg_exceeds_g: bool | None,
    log: list[dict[str, Any]],
    reproduction_atol: float,
    objective: str = "entropy",
) -> GenerativeModelResult | None:
    from sofic.generators.matrices import emission_tensors
    from sofic.generators.minimal_generative_model import _reproduction_error

    g_generates = n_generating > 0
    sep_gen = g_generates if n_g_optima > 0 else theorem

    for value, name, seed in sorted(candidates, key=lambda t: t[0]):
        pi, Q, R, K = seed
        result = CoupledSearchResult(pi, Q, R, K, _entropy(pi), problem.residual(pi, Q, R, K), name)
        model = _model_from_kernel(problem, result, 1e-9)
        error = float(_reproduction_error(model, reference, max_length=length))
        if error > reproduction_atol:
            continue
        # The reproduction check runs from the model's start vector; a reducible model (e.g. a near-zero-weight
        # absorbing state kept by the cutoff) can have other stationary vectors, so the upper bound must be the
        # entropy of that start vector, and the start vector must be stationary.
        start, mats = emission_tensors(model)
        start = np.asarray(start, dtype=float)
        if (
            float(np.abs(start @ sum(np.asarray(M, dtype=float) for M in mats.values()) - start).max())
            > reproduction_atol
        ):
            continue
        upper = float(value) if objective == "wyner" else _entropy(start)
        return GenerativeModelResult(
            model=model,
            upper=upper,
            lower=float(min(lower, upper)),
            upper_source=name,
            lower_source=lower_source,
            exact_common_information_estimate=g_estimate,
            separating_variables_generate=sep_gen,
            stages=log,
            persistent_crypticity_theorem_applies=theorem,
            n_g_optima=n_g_optima,
            n_g_optima_generating=n_generating,
            cg_exceeds_g=cg_exceeds_g,
            lower_certified=lower_certified,
            objective=objective,
            reproduction_error=error,
            word_bound=word_bound(model, reference),
            structure=_generator_structure(problem, seed, 1e-9),
            decomposition=_generator_decomposition(problem, seed, 1e-9),
        )
    return None


def _bracket_search(
    bidir: BidirectionalEpsilonMachine,
    *,
    objective: Literal["entropy", "wyner"],
    max_states: int | None = None,
    starts: int = 20,
    memory_starts: int = 10,
    residual_atol: float = 1e-7,
    reproduction_atol: float = 1e-5,
    stages: Sequence[str] = ("machines", "exact", "chains", "memory", "functional", "lifted", "coupled", "hmm"),
    large: int = 9,
    exact_starts: int = 30,
    dit_fallback: bool = True,
    coverage: Literal["off", "heuristic", "certified"] = "certified",
    coverage_mu_starts: int = 25,
    coverage_k_max: int = 8,
    coverage_certified_only: bool = False,
    generator_heaviest_term: bool = True,
    hmm_search: bool = True,
    hmm_search_starts: int = 8,
    simplex_chains: bool = True,
    global_bound: bool = False,
    global_bound_states: int | None = None,
    strassen_bound: bool = False,
    generator_caps: int = 2,
    targeted: bool = True,
    entropy_sweep_starts: int = 80,
    bilevel: bool = True,
    early_certified: bool = True,
    early_theorem_g_exit: bool = False,
    universal_coupled: bool = False,
    coupled_alternating: bool = False,
    coupled_dual_strategy: bool = True,
    time_budget: float | None = None,
    rng: np.random.Generator | None = None,
    window_lower: tuple[float, str] | None = None,
    window_resume: dict[int, tuple[_GeneratorProblem, dict[int, list]]] | None = None,
) -> GenerativeModelResult:
    """Generator search ranked by state entropy or by ``I[W : S+, S-]``; see the module docstring.

    ``window_lower`` is ``(value, source)`` of a lower bound on the process when ``bidir`` is a truncation; it
    replaces every lower bound computed on ``bidir``. ``window_resume`` is the state its second pass resumes
    (from :func:`_future_window_bound`).
    """
    from sofic.generators.functional_generators import functional_cover_search
    from sofic.generators.lifted_common_information import _unconstrained_channel
    from sofic.generators.minimal_generative_model import (
        _normalized_joint_distribution,
        minimal_generative_model,
        wyner_generative_model,
    )

    wyner = objective == "wyner"
    truncated = window_lower is not None
    rng = rng or np.random.default_rng()
    problem = _GeneratorProblem(bidir)
    lifted = problem.lifted
    log = _StageLog()
    end = None if time_budget is None else log.start + time_budget
    heaviest_last = (
        generator_heaviest_term
        and not truncated
        and problem.n_plus + problem.n_minus <= _GENERATOR_HEAVIEST_TERM_MAX_DIMS
    )
    reserve = (
        _GENERATOR_HEAVIEST_TERM_SHARE * time_budget
        if time_budget is not None and not wyner and (heaviest_last or truncated)
        else 0.0
    )
    deadline = end
    skipped: list[str] = []

    def out_of_time(stage: str) -> bool:
        """Whether the budget is spent; logs the skipped ``stage`` once."""
        if deadline is None or time.monotonic() < deadline:
            return False
        if stage not in skipped:
            skipped.append(stage)
            log.append({"stage": stage, "skipped": "time budget exhausted"})
        return True

    def share(fraction: float) -> float | None:
        """Deadline for a stage allowed ``fraction`` of the remaining budget."""
        if deadline is None:
            return None
        now = time.monotonic()
        return now + fraction * max(0.0, deadline - now)

    reference = bidir.forward_machine
    length = __import__(
        "sofic.generators.minimal_generative_model", fromlist=["_reproduction_length"]
    )._reproduction_length(reference)

    joint = {pair: float(m) for pair, m in zip(lifted.pairs, lifted.p, strict=True)}
    n_rect = len(maximal_rectangles(set(joint)))

    # ---- lower bounds -------------------------------------------------------------------------------
    if truncated:
        lower, lower_source = window_lower
        log.append({"stage": "lower bounds", "skipped": "the bidirectional machine is a truncation", "lower": lower})
    else:
        excess = _entropy(problem.p_plus) + _entropy(problem.p_minus) - _entropy(problem.p_pair)
        lower, lower_source = excess, "excess entropy"
        log.append({"stage": "excess entropy", "value": excess})
    lower_certified = True
    if wyner:
        log.append({"stage": "entropy lower bounds", "skipped": "they bound H[W], not I[W : S+, S-]"})

    if not wyner and not truncated and n_rect <= _MAX_RECTANGLES:
        exact_cover = support_exact_cover_bound(joint)
        if exact_cover is not None:
            log.append(
                {
                    "stage": "exact rectangle partition",
                    "value": exact_cover.value,
                    "certified": exact_cover.certified,
                }
            )
            if exact_cover.value > lower + 1e-9:
                lower, lower_source = exact_cover.value, "exact rectangle partition"
                lower_certified = True
        support, _, _ = support_type_bound(joint)
        log.append({"stage": "support bound", "value": support})
        if support > lower:
            lower, lower_source = support, "support-type bound"
            lower_certified = True
        for thresholds in _FLOW_THRESHOLDS:
            fb = flow_bound_result(bidir, thresholds=thresholds)
            log.append({"stage": f"flow bound {thresholds}", "value": fb.value, "certified": fb.certified})
            if fb.value > lower + 1e-9:
                lower, lower_source = fb.value, f"flow bound {thresholds}"
                lower_certified = fb.certified

    # Both ε-machines generate the process, so once the lower bound meets the smaller of their entropies the
    # machines stage certifies and the coverage stages cannot help.
    settled = (
        not wyner and not truncated and lower >= min(_entropy(problem.p_plus), _entropy(problem.p_minus)) - _CERT_TOL
    )
    if settled:
        log.append({"stage": "coverage bounds", "skipped": "the lower bound meets an ε-machine's entropy"})
    f_crit, r_crit = _persistent_criteria(problem)
    theorem = f_crit < 1e-10 and r_crit < 1e-10

    def generator_coverage() -> None:
        nonlocal lower, lower_source, lower_certified
        from sofic.generators.generator_caps import generator_coverage_bound

        gen = generator_coverage_bound(problem, k_max=coverage_k_max, explicit=generator_caps, deadline=share(0.3))
        log.append({"stage": "generator coverage bound (certified)", "value": gen.value, "caps": gen.caps})
        if gen.value > lower + 1e-9:
            lower, lower_source, lower_certified = gen.value, "generator coverage bound (certified)", True

    def heaviest_term_wanted() -> bool:
        return (
            not wyner
            and not truncated
            and coverage == "certified"
            and problem.n_plus + problem.n_minus <= _HEAVIEST_TERM_MAX_DIMS
        )

    def heaviest_term(aim: float) -> None:
        nonlocal lower, lower_source, lower_certified
        joint_matrix = problem.lifted.plus.T @ (problem.p_pair[:, None] * problem.lifted.minus)
        htb = heaviest_term_bound(joint_matrix, target=aim, deadline=share(0.15))
        log.append(
            {
                "stage": "heaviest-term bound (certified)",
                "value": htb.value,
                "nodes": htb.nodes,
                "reached": htb.reached,
            }
        )
        if htb.value > lower + 1e-9:
            lower, lower_source, lower_certified = htb.value, "heaviest-term bound (certified)", True

    # With p.chi+- = 0 the exact path below usually certifies C_g = G, so the generator coverage bound runs after it.
    want_generator_coverage = (
        not wyner and not truncated and coverage == "certified" and generator_caps > 0 and not settled
    )

    if (
        not settled
        and not wyner
        and not truncated
        and coverage in ("heuristic", "certified")
        and not out_of_time("coverage bound")
    ):
        try:
            use_certified = coverage == "certified"
            cov, meta, caps_ok = _coverage_lower_bound(
                joint,
                rng,
                mu_starts=coverage_mu_starts,
                certified=use_certified,
                k_max=coverage_k_max,
                certified_only=coverage_certified_only,
            )
            if cov > float("-inf"):
                stage = "coverage bound (certified)" if caps_ok else "coverage bound (heuristic)"
                if use_certified and not caps_ok and coverage_certified_only:
                    stage = "coverage bound (skipped: not certified)"
                log.append({"stage": stage, "value": cov, **meta})
                if cov > lower + 1e-9:
                    lower, lower_source = cov, stage
                    lower_certified = caps_ok if use_certified else False
            elif coverage_certified_only:
                log.append({"stage": "coverage bound", "skipped": True, "certified": False})
        except Exception as exc:  # pragma: no cover - defensive
            log.append({"stage": "coverage bound", "error": str(exc)})

    if want_generator_coverage and not theorem and not out_of_time("generator coverage bound"):
        generator_coverage()

    stage_deadline = share(0.1)
    kappa = _cryptic_orders(bidir, deadline=stage_deadline)
    log.append(
        {
            "stage": "persistent criteria",
            "value": (f_crit, r_crit),
            "theorem applies": theorem,
            "cryptic orders": kappa,
            "block persistent crypticities": _block_persistent_crypticities(problem, deadline=stage_deadline),
        }
    )
    P_joint = np.einsum("p,pa,pb->ab", lifted.p, lifted.plus, lifted.minus)
    K_P = support_bound_states(P_joint, tol=1e-12)

    # ---- upper search -------------------------------------------------------------------------------
    candidates: list[tuple[float, str, tuple[np.ndarray, ...]]] = []
    repair: list[tuple[str, tuple[np.ndarray, ...]]] = []
    small = len(lifted.pairs) <= large
    g_estimate: float | None = None
    n_g_optima = 0
    n_generating = 0
    cg_exceeds_g: bool | None = None
    optima: list[np.ndarray] = []
    systematic_channels: list[np.ndarray] = []

    def offer(name: str, seed: tuple[np.ndarray, ...]) -> None:
        residual = problem.residual(*seed)
        value = _wyner_information(problem, seed) if wyner else _entropy(seed[0])
        log.append({"stage": name, "value": value, "residual": residual})
        if residual <= residual_atol:
            candidates.append((value, name, seed))

    def maybe_return_early() -> GenerativeModelResult | None:
        if not early_certified or not candidates:
            return None
        if min(c[0] for c in candidates) - lower > _CERT_TOL:
            return None
        return _try_best_candidate(
            problem,
            reference,
            length,
            candidates,
            lower=lower,
            lower_source=lower_source,
            lower_certified=lower_certified,
            g_estimate=g_estimate,
            theorem=theorem,
            n_g_optima=n_g_optima,
            n_generating=n_generating,
            cg_exceeds_g=cg_exceeds_g,
            log=log,
            reproduction_atol=reproduction_atol,
            objective=objective,
        )

    if "machines" in stages:
        # the ε-machine always generates the process, so the bracket keeps an upper bound at any budget
        offer("epsilon machine", problem.epsilon_seed())
        machines = (
            ("reverse epsilon machine", problem.reverse_seed),
            ("bidirectional machine", problem.pair_seed),
            ("canonical RFSA generator", lambda: problem.residual_seed()[0]),
            ("maximized prime átomaton generator", lambda: problem.prime_atomaton_seed()[0]),
        )
        for name, seed in machines:
            if out_of_time("candidate machines"):
                break
            offer(name, seed())
        early = maybe_return_early()
        if early is not None and early.certified:
            return _finalize_result(early)

    if theorem and not wyner and "exact" in stages and not out_of_time("exact path"):
        stage_deadline = share(0.3)
        seconds = _EXACT_PATH_SECONDS if stage_deadline is None else 0.5 * (stage_deadline - time.monotonic())
        try:
            dec = separating_decomposition(P_joint, time_limit=max(seconds, 1.0), rng=rng)
        except RuntimeError as exc:
            log.append({"stage": "exact path", "error": str(exc)})
        else:
            A, R, _ = reduce_decomposition(P_joint, dec.pi[:, None] * dec.Q, dec.R)
            pi = A.sum(axis=1)
            seed = theorem_generator(problem, pi, A / pi[:, None], R)
            log.append(
                {
                    "stage": "exact path",
                    "value": dec.value,
                    "lower": dec.lower,
                    "exact": dec.exact,
                    "states": len(pi),
                    "support bound states": K_P,
                    "components": [part["method"] for part in dec.components],
                }
            )
            offer("theorem generator (cryptic order at most 1)", seed)
            if not truncated and dec.lower > lower + 1e-9:
                lower = dec.lower
                lower_source = "exact separating decomposition" if dec.exact else "separating global bound (numerical)"
                lower_certified = dec.exact
            early = maybe_return_early()
            if early is not None and early.certified:
                return _finalize_result(early)
        best = min((c[0] for c in candidates), default=np.inf)
        if (
            heaviest_term_wanted()
            and np.isfinite(best)
            and best - lower > _CERT_TOL
            and not out_of_time("heaviest-term bound")
        ):
            heaviest_term(best - 0.5 * _CERT_TOL)
            early = maybe_return_early()
            if early is not None and early.certified:
                return _finalize_result(early)

    if want_generator_coverage and theorem and not out_of_time("generator coverage bound"):
        generator_coverage()
        early = maybe_return_early()
        if early is not None and early.certified:
            return _finalize_result(early)

    # the stages above share the whole budget; the ones from here to the final bound leave the reserve
    deadline = None if end is None else end - reserve
    chains: list[SimplexChainResult] = []
    if simplex_chains and "chains" in stages and not wyner and not out_of_time("simplex-chain search"):
        stage_deadline = share(0.25)
        chains = simplex_chain_search(
            problem,
            seconds=_SIMPLEX_CHAIN_SECONDS if stage_deadline is None else math.inf,
            deadline=stage_deadline,
            kappa=math.inf if kappa is None else float(max(kappa)),
            target=lower + _CERT_TOL,
            rng=rng,
        )
        log.append({"stage": "simplex-chain search", "values": {res.side: res.entropy for res in chains}})
        # with a budget, a chain no lighter than the ε-machine (which generates the process) cannot lower the bracket
        # and a large one takes long to lift
        ceiling = min((c[0] for c in candidates if c[1] == "epsilon machine"), default=math.inf)
        for res in chains:
            if end is None or res.entropy < ceiling - 1e-9:
                offer(f"simplex chain ({res.side}, k={len(res.pi)})", coupled_seed_from_hmm(problem, res.matrices))
        early = maybe_return_early()
        if early is not None and early.certified:
            return _finalize_result(early)

    strassen_lower: dict[str, float] | None = None
    strassen_certified: dict[str, bool] | None = None
    if strassen_bound and (wyner or truncated):
        reason = "it bounds the state entropy" if wyner else "the bidirectional machine is a truncation"
        log.append({"stage": "Strassen bound", "skipped": reason})
    elif strassen_bound and not out_of_time("Strassen bound"):
        from sofic.generators.strassen_bound import strassen_lower_bound

        stage_deadline = share(0.25)
        bounds = strassen_lower_bound(
            problem,
            chains=chains,
            max_cuts=_STRASSEN_CUTS,
            seconds=_STRASSEN_SECONDS if stage_deadline is None else math.inf,
            deadline=stage_deadline,
        )
        strassen_lower = {b.side: b.lower for b in bounds}
        strassen_certified = {b.side: b.certified for b in bounds}
        log.append(
            {
                "stage": "Strassen bound",
                "lower": strassen_lower,
                "certified": strassen_certified,
                "cuts": {b.side: b.cuts for b in bounds},
                "stop": {b.side: b.stop for b in bounds},
                "skipped sides": [side for side in ("reverse", "forward") if side not in strassen_lower],
            }
        )

    kappa_plus = kappa[0] if kappa is not None else math.inf
    if (
        not wyner
        and "exact" in stages
        and 2 <= kappa_plus <= _LOOKAHEAD_MAX_KAPPA
        and problem.n_plus * problem.n_sym ** (int(kappa_plus) - 1) <= _LOOKAHEAD_MAX_STATES
        and not out_of_time("lookahead generator")
    ):
        stage_deadline = share(0.2)
        seconds = _EXACT_PATH_SECONDS if stage_deadline is None else 0.5 * (stage_deadline - time.monotonic())
        try:
            look = lookahead_generator(reference, int(kappa_plus), time_limit=max(seconds, 1.0), rng=rng)
        except (StochasticValidationError, ValueError, RuntimeError) as exc:
            log.append({"stage": "lookahead generator", "error": str(exc)})
        else:
            log.append(
                {
                    "stage": "lookahead generator",
                    "L": look.L,
                    "value": look.value,
                    "states": look.states,
                    "word error": look.word_error,
                }
            )
            index = {x: i for i, x in enumerate(look.symbols)}
            k = look.kernel.shape[0]
            mats = [look.kernel[:, index[x], :] if x in index else np.zeros((k, k)) for x in problem.symbols]
            offer(f"lookahead generator L={look.L}", coupled_seed_from_hmm(problem, mats))

    if "exact" in stages and not out_of_time("exact common information"):
        best, optima = separating_optima(problem, starts=exact_starts, deadline=share(0.25), rng=rng)
        if np.isfinite(best):
            g_estimate = best
        dit_small = len(lifted.pairs) <= _DIT_MAX_PAIRS
        if dit_fallback and not dit_small:
            log.append({"stage": "dit fallbacks", "skipped": f"more than {_DIT_MAX_PAIRS} causal-state pairs"})
        if dit_fallback and dit_small and not out_of_time("dit exact common information"):
            try:
                joint_n = _normalized_joint_distribution(bidir, cutoff=1e-10)
                c = _unconstrained_channel(
                    lifted,
                    joint_n,
                    "exact",
                    niter=10,
                    maxiter=1000,
                    polish=1e-8,
                    backend="numpy",
                    cutoff=1e-10,
                    rng=rng,
                    deadline=share(0.25),
                )
                if c is not None:
                    c = polish_separating_channel(problem, c)
                    separation = float(lifted.constraint_informations(c)[0])
                    value = _entropy(lifted.p @ c)
                    log.append({"stage": "dit exact common information", "value": value, "separation": separation})
                    if separation <= _SEPARATION_ATOL:
                        if g_estimate is None or value < g_estimate - 1e-9:
                            g_estimate, optima = value, [c]
                        elif value <= g_estimate + 1e-7:
                            optima.append(c)
            except (StochasticValidationError, ImportError):
                pass
            except TimeoutError as exc:
                log.append({"stage": "dit exact common information", "error": str(exc)})
        if wyner and dit_fallback and dit_small and not out_of_time("dit Wyner common information"):
            try:
                c = _unconstrained_channel(
                    lifted,
                    _normalized_joint_distribution(bidir, cutoff=1e-10),
                    "wyner",
                    niter=10,
                    maxiter=1000,
                    polish=1e-8,
                    backend="numpy",
                    cutoff=1e-10,
                    rng=rng,
                    deadline=share(0.25),
                )
            except (StochasticValidationError, ImportError):
                c = None
            except TimeoutError as exc:
                log.append({"stage": "dit Wyner common information", "error": str(exc)})
                c = None
            if c is not None:
                violation, K = generator_kernel(problem, c)
                log.append(
                    {
                        "stage": "Wyner common information",
                        "value": lifted.objective(c, "wyner")[0],
                        "kernel violation": violation,
                    }
                )
                pi, Q, R, _ = problem.channel_seed(c)
                if violation <= 1e-9:
                    offer("Wyner-common-information optimum", (pi, Q, R, K))
                else:
                    repair.append(("Wyner-common-information optimum (repair)", (pi, Q, R, K)))
        n_g_optima = len(optima)
        systematic_channels = list(optima)
        for i, c in enumerate(optima):
            violation, K = generator_kernel(problem, c)
            pi, Q, R, _ = problem.channel_seed(c)
            log.append(
                {
                    "stage": f"exact common information, optimum {i}",
                    "value": _entropy(pi),
                    "kernel violation": violation,
                }
            )
            if violation <= 1e-9:
                offer("exact-common-information optimum", (pi, Q, R, K))
                n_generating += 1
            else:
                repair.append((f"exact-common-information optimum {i} (repair)", (pi, Q, R, K)))
        if n_g_optima > 0:
            cg_exceeds_g = n_generating == 0
        log.append(
            {
                "stage": "exact common information",
                "value": g_estimate,
                "optima": n_g_optima,
                "generating optima": n_generating,
                "cg exceeds g": cg_exceeds_g,
            }
        )
        if (
            heaviest_term_wanted()
            and g_estimate is not None
            and lower < g_estimate - _CERT_TOL
            and not out_of_time("heaviest-term bound")
        ):
            # aim inside the certification tolerance of the best upper so far, so a closed bracket certifies
            heaviest_term(min(g_estimate, min((c[0] for c in candidates), default=np.inf)) - 0.5 * _CERT_TOL)
        if bilevel and n_generating == 0 and optima and not out_of_time("bilevel search"):
            for ent, viol, c in bilevel_search(bidir, optima[:8], deadline=share(0.15))[:4]:
                log.append({"stage": "bilevel search", "entropy": ent, "kernel violation": viol})
                systematic_channels.append(c)
                if viol <= 1e-9:
                    pi, Q, R, K = problem.channel_seed(c)
                    offer("bilevel feasible channel", (pi, Q, R, K))
                elif viol < 0.05:
                    pi, Q, R, K = problem.channel_seed(c)
                    repair.append(("bilevel near-feasible", (pi, Q, R, K)))

        sweep_channels = (
            []
            if out_of_time("entropy sweep")
            else separating_decomposition_channels(problem, starts=entropy_sweep_starts, deadline=share(0.2), rng=rng)
        )
        best_upper = min((c[0] for c in candidates), default=np.inf)
        hit = None
        if n_generating == 0 and sweep_channels:
            max_h = best_upper if np.isfinite(best_upper) and not wyner else None
            if lower_certified and not wyner:
                max_h = min(max_h, lower) if max_h is not None else lower
            hit = first_generating_separator(
                problem,
                sweep_channels,
                max_entropy=max_h,
            )
        log.append(
            {
                "stage": "entropy sweep (separating decompositions)",
                "channels tried": len(sweep_channels),
                "max entropy": best_upper if np.isfinite(best_upper) else None,
                "found generating separator": hit is not None,
            }
        )
        if hit is not None:
            entropy, c, K = hit
            systematic_channels.append(c)
            pi, Q, R, _ = problem.channel_seed(c)
            offer("entropy-sweep separating generator", (pi, Q, R, K))
            n_generating += 1
            cg_exceeds_g = False

        if early_theorem_g_exit and not wyner and theorem and n_generating > 0:
            early_g = _try_best_candidate(
                problem,
                reference,
                length,
                candidates,
                lower=lower,
                lower_source=lower_source,
                lower_certified=lower_certified,
                g_estimate=g_estimate,
                theorem=theorem,
                n_g_optima=n_g_optima,
                n_generating=n_generating,
                cg_exceeds_g=cg_exceeds_g,
                log=log,
                reproduction_atol=reproduction_atol,
            )
            if early_g is not None:
                return _finalize_result(early_g)

        repair.extend(systematic_coupled_seeds(problem, systematic_channels))
        log.append(
            {
                "stage": "systematic coupled seeds",
                "channels": len(systematic_channels),
                "seeds": len(repair),
            }
        )
        # Saturated logits freeze softmax gradients, so each seed is polished from several floors.
        # Line splits target low state entropy, so the Wyner search skips them.
        for name, seed in [] if wyner else line_split_seeds(problem, optima):
            if out_of_time("line-split seeds"):
                break
            k = len(seed[0])
            for floor in _LINE_SPLIT_FLOORS:
                if out_of_time("line-split seeds"):
                    break
                theta = problem.logits(*seed, floor=floor)
                theta = _optimize_coupled(problem, theta, k, 3000, residual_atol=residual_atol, deadline=deadline)
                offer(f"{name}, floor {floor:g}", problem.unpack(theta, k))

    if "memory" in stages and not out_of_time("memory lifts"):
        for _value, residual, nu in memory_lift_search(bidir, 2, starts=memory_starts, deadline=share(0.2), rng=rng)[
            :3
        ]:
            if residual <= residual_atol:
                offer("memory-1 lift", memory_lift(problem, nu))

    if "functional" in stages and not out_of_time("functional cover search"):
        try:
            cover = functional_cover_search(problem, deadline=share(0.3))
        except StochasticValidationError as exc:
            log.append({"stage": "functional cover search", "error": str(exc)})
        else:
            log.append(
                {
                    "stage": "functional cover search",
                    "value": cover.value,
                    "exact": cover.exact,
                    "rejected covers": cover.rejected,
                    "stopped": cover.stopped,
                }
            )
            if cover.stopped is None:
                offer(
                    "minimal functional generator", problem.channel_seed(np.eye(cover.labels.max() + 1)[cover.labels])
                )

    if "lifted" in stages and not out_of_time("lifted channel"):
        if small:
            builder = wyner_generative_model if wyner else minimal_generative_model
            try:
                model = builder(bidir, rng=rng, deadline=share(0.3))
                offer("lifted channel", problem.channel_seed(_channel_matrix(problem, model.pair_state_channel)))
            except (StochasticValidationError, ImportError) as exc:
                log.append({"stage": "lifted channel", "error": str(exc)})
        else:
            log.append({"stage": "lifted channel", "skipped": f"more than {large} causal-state pairs"})

    if "coupled" in stages and not out_of_time("coupled search"):
        hard_cap = max_states if max_states is not None else 8
        k_cap = generator_state_cap(problem, hard_cap=hard_cap)
        log.append({"stage": "coupled state cap", "k_max": k_cap})
        if universal_coupled:
            from sofic.generators.universal_optimizer import universal_generative_optimizer

            try:
                uni = universal_generative_optimizer(
                    bidir,
                    max_states=k_cap,
                    starts=starts,
                    maxiter=3000,
                    residual_atol=residual_atol,
                    reproduction_atol=reproduction_atol,
                    alternating=coupled_alternating,
                    dual_strategy=coupled_dual_strategy,
                    deadline=share(0.6),
                    rng=rng,
                )
            except StochasticValidationError as exc:
                log.append({"stage": "universal coupled search", "error": str(exc)})
            else:
                log.append(
                    {
                        "stage": "universal coupled search",
                        "value": uni.value,
                        "k": uni.k,
                        "start": uni.start,
                        "n_verified": uni.n_verified,
                        "by_k": uni.by_k,
                    }
                )
                if uni.search is not None:
                    s = uni.search
                    offer(f"universal coupled k={uni.k} ({s.start})", (s.pi, s.Q, s.R, s.K))
        else:
            extra = [(name, seed) for _v, name, seed in sorted(candidates, key=lambda t: t[0])[:6]] + repair
            for k in range(2, k_cap + 1):
                if out_of_time("coupled search"):
                    break
                for res in coupled_search(
                    bidir,
                    k,
                    starts=starts,
                    extra=extra,
                    residual_atol=residual_atol,
                    alternating=coupled_alternating,
                    dual_strategy=coupled_dual_strategy,
                    deadline=share(0.5),
                    rng=rng,
                )[: None if wyner else 2]:
                    offer(f"coupled k={k} ({res.start})", (res.pi, res.Q, res.R, res.K))

    if hmm_search and "hmm" in stages and not wyner and not out_of_time("belief-free HMM search"):
        stage_deadline = share(0.5)
        ks = range(problem.n_plus, problem.n_plus + (3 if stage_deadline is not None else 2))
        n_starts = hmm_search_starts if stage_deadline is not None else 2
        found = 0
        for k in ks:
            if out_of_time("belief-free HMM search") or (
                stage_deadline is not None and time.monotonic() >= stage_deadline
            ):
                break
            for res in hmm_generator_search(reference, k, starts=n_starts, rng=rng, deadline=stage_deadline)[:2]:
                offer(f"belief-free HMM k={k} (start {res.start})", coupled_seed_from_hmm(problem, res.matrices))
                found += 1
        log.append({"stage": "belief-free HMM search", "k": list(ks), "starts": n_starts, "generators": found})

    restricted_lower: float | None = None
    restricted_states: int | None = None
    if global_bound and not wyner and not out_of_time("restricted global bound"):
        from sofic.generators.global_bound import _model_size, generator_global_bound

        k = global_bound_states if global_bound_states is not None else K_P
        if global_bound_states is None:
            while k > 2 and _model_size(problem, k) > _GLOBAL_BOUND_MAX_VARS:
                k -= 1
        size = _model_size(problem, k)
        stage_deadline = share(0.5)
        limit = min((c[0] for c in candidates), default=None)
        if size > _GLOBAL_BOUND_MAX_VARS:
            log.append({"stage": "restricted global bound", "k": k, "skipped": f"{size} SCIP variables"})
        else:
            seconds = _GLOBAL_BOUND_SECONDS if stage_deadline is None else stage_deadline - time.monotonic()
            try:
                gb = generator_global_bound(problem, k, objective_limit=limit, time_limit=seconds)
            except ImportError as exc:
                log.append({"stage": "restricted global bound", "k": k, "skipped": str(exc)})
            else:
                if not truncated:
                    restricted_lower, restricted_states = gb.lower, k
                log.append(
                    {
                        "stage": "restricted global bound",
                        "k": k,
                        "value": gb.lower,
                        "status": gb.status,
                        "objective limit": limit,
                        "two-step": gb.two_step,
                        "nodes": gb.nodes,
                        "seconds": gb.seconds,
                    }
                )
                if theorem and not truncated and k >= K_P and gb.lower > lower + 1e-9:
                    lower, lower_source, lower_certified = (
                        gb.lower,
                        "restricted global bound at K(P) (numerical)",
                        False,
                    )
                if gb.seed is not None:
                    pi, _, _, K = gb.seed
                    keep = np.flatnonzero(pi > _GLOBAL_BOUND_MIN_WEIGHT)
                    T = [K[:, x, :][np.ix_(keep, keep)] for x in range(K.shape[1])]
                    rows = sum(T).sum(axis=1, keepdims=True)
                    polished = hmm_generator_search(
                        reference, len(keep), starts=0, initial=[[M / rows for M in T]], deadline=deadline
                    )
                    name = f"polished global-bound solution k={len(keep)}"
                    for res in polished:
                        offer(name, coupled_seed_from_hmm(problem, res.matrices))

    best_value = min((c[0] for c in candidates), default=np.inf)
    if targeted and optima and best_value - lower > _TARGETED_GAP and not out_of_time("targeted line-split search"):
        seeds = targeted_line_split_seeds(problem, optima, residual_atol=residual_atol, deadline=share(0.8), rng=rng)
        log.append({"stage": "targeted line-split search", "gap before": best_value - lower, "generators": len(seeds)})
        for name, seed in seeds:
            offer(name, seed)

    result = _try_best_candidate(
        problem,
        reference,
        length,
        candidates,
        lower=lower,
        lower_source=lower_source,
        lower_certified=lower_certified,
        g_estimate=g_estimate,
        theorem=theorem,
        n_g_optima=n_g_optima,
        n_generating=n_generating,
        cg_exceeds_g=cg_exceeds_g,
        log=log,
        reproduction_atol=reproduction_atol,
        objective=objective,
    )
    if result is None:
        raise StochasticValidationError(f"{objective} generator search: no candidate reproduced the source process")
    result.restricted_lower, result.restricted_states = restricted_lower, restricted_states
    result.strassen_lower, result.strassen_certified = strassen_lower, strassen_certified
    # last, so it aims at the verified upper bound and gets the whole remaining budget
    deadline = end
    max_dims = _HEAVIEST_TERM_MAX_DIMS if deadline is None else _GENERATOR_HEAVIEST_TERM_MAX_DIMS
    if (
        generator_heaviest_term
        and not wyner
        and not truncated
        and result.lower < result.upper - _CERT_TOL
        and problem.n_plus + problem.n_minus <= max_dims
        and not out_of_time("generator heaviest-term bound")
    ):
        stage_deadline = share(1.0)
        gtb = generator_heaviest_term_bound(
            problem,
            target=result.upper - 0.5 * _CERT_TOL,
            max_nodes=_GENERATOR_HEAVIEST_TERM_NODES if stage_deadline is None else 200_000,
            deadline=stage_deadline,
        )
        log.append(
            {
                "stage": "generator heaviest-term bound (certified)",
                "value": gtb.value,
                "nodes": gtb.nodes,
                "reached": gtb.reached,
            }
        )
        if gtb.value > result.lower + 1e-9:
            result.lower = float(min(gtb.value, result.upper))
            result.lower_source = "generator heaviest-term bound (certified)"
            result.lower_certified = True
    if (
        truncated
        and not wyner
        and end is not None
        and result.lower < result.upper - _CERT_TOL
        and not out_of_time("future-window generator coverage bound (second pass)")
    ):
        entry = _second_window_pass(
            reference,
            explicit=generator_caps,
            k_max=coverage_k_max,
            deadline=end,
            source=window_lower[1],
            resume=window_resume,
        )
        log.append(entry)
        if entry["value"] > result.lower + 1e-9:
            result.lower = float(min(entry["value"], result.upper))
            result.lower_source = entry["stage"]
    result.budget_exhausted = bool(skipped)
    return _finalize_result(result)


def generative_model_from_bidirectional(
    bidir: BidirectionalEpsilonMachine,
    *,
    max_states: int | None = None,
    starts: int = 20,
    memory_starts: int = 10,
    residual_atol: float = 1e-7,
    reproduction_atol: float = 1e-5,
    stages: Sequence[str] = ("machines", "exact", "chains", "memory", "functional", "lifted", "coupled", "hmm"),
    large: int = 9,
    exact_starts: int = 30,
    dit_fallback: bool = True,
    coverage: Literal["off", "heuristic", "certified"] = "certified",
    coverage_mu_starts: int = 25,
    coverage_k_max: int = 8,
    coverage_certified_only: bool = False,
    generator_heaviest_term: bool = True,
    hmm_search: bool = True,
    hmm_search_starts: int = 8,
    simplex_chains: bool = True,
    global_bound: bool = False,
    global_bound_states: int | None = None,
    strassen_bound: bool = False,
    generator_caps: int = 2,
    targeted: bool = True,
    entropy_sweep_starts: int = 80,
    bilevel: bool = True,
    early_certified: bool = True,
    early_theorem_g_exit: bool = False,
    universal_coupled: bool = False,
    coupled_alternating: bool = False,
    coupled_dual_strategy: bool = True,
    time_budget: float | None = None,
    rng: np.random.Generator | None = None,
) -> GenerativeModelResult:
    """Run the generator-search pipeline on an existing bidirectional machine; see the module docstring.

    ``global_bound`` (needs PySCIPOpt, ``pip install sofic[global]``) adds the restricted global bound for
    generators with at most ``global_bound_states`` states, reported as ``restricted_lower``; see
    :class:`GenerativeModelResult`. The default, :math:`\\min(|S^+|, |S^-|) + 1`, is a convention, not a bound:
    minimal generators can need more states. ``strassen_bound`` adds the Strassen bound on
    one-sided generators of every size, reported per side as ``strassen_lower`` and ``strassen_certified``. The lower
    bounds are computed on ``bidir``, so on a truncation they bound the truncation, not the process;
    :func:`generative_model` handles that case.
    """
    return _bracket_search(
        bidir,
        objective="entropy",
        max_states=max_states,
        starts=starts,
        memory_starts=memory_starts,
        residual_atol=residual_atol,
        reproduction_atol=reproduction_atol,
        stages=stages,
        large=large,
        exact_starts=exact_starts,
        dit_fallback=dit_fallback,
        coverage=coverage,
        coverage_mu_starts=coverage_mu_starts,
        coverage_k_max=coverage_k_max,
        coverage_certified_only=coverage_certified_only,
        generator_heaviest_term=generator_heaviest_term,
        hmm_search=hmm_search,
        hmm_search_starts=hmm_search_starts,
        simplex_chains=simplex_chains,
        global_bound=global_bound,
        global_bound_states=global_bound_states,
        strassen_bound=strassen_bound,
        generator_caps=generator_caps,
        targeted=targeted,
        entropy_sweep_starts=entropy_sweep_starts,
        bilevel=bilevel,
        early_certified=early_certified,
        early_theorem_g_exit=early_theorem_g_exit,
        universal_coupled=universal_coupled,
        coupled_alternating=coupled_alternating,
        coupled_dual_strategy=coupled_dual_strategy,
        time_budget=time_budget,
        rng=rng,
    )


def minimal_wyner_model(
    machine: BidirectionalEpsilonMachine | EpsilonMachine,
    *,
    reverse_max_states: int = 10_000,
    use_ladder: bool = True,
    max_states: int | None = None,
    starts: int = 20,
    memory_starts: int = 10,
    residual_atol: float = 1e-7,
    reproduction_atol: float = 1e-5,
    large: int = 9,
    exact_starts: int = 30,
    dit_fallback: bool = True,
    entropy_sweep_starts: int = 80,
    bilevel: bool = True,
    coupled_alternating: bool = False,
    coupled_dual_strategy: bool = True,
    time_budget: float | None = None,
    rng: np.random.Generator | None = None,
) -> GenerativeModelResult:
    r"""Generator minimizing :math:`\I{W : S^+, S^-}`, the Wyner analogue of :func:`generative_model`.

    Every generator state separates the causal states :cite:`Ellison2009`, so
    :math:`\I{W : S^+, S^-}` is at least the Wyner common information :math:`\op{C}{S^+ : S^-}`
    :cite:`Wyner1975`, which is at least the excess entropy :math:`\I{S^+ : S^-}`; when both
    persistent crypticities vanish the minimum over generators equals :math:`\op{C}{S^+ : S^-}`.

    The candidates are those of :func:`generative_model` (ε-machines, exact-common-information optima,
    the separator sweep, memory lifts, functional and lifted channels, coupled search) plus the lifted
    Wyner model and the unconstrained Wyner optimum when it passes the generator kernel. They are ranked
    by :math:`\I{W : S^+, S^-} = \H{S^+, S^-} - \sum_w \pi_w (\H{S^+ \mid w} + \H{S^- \mid w})` and
    word-verified. The state-entropy lower bounds do not apply, so ``lower`` is the excess entropy and
    the bracket is certified only when a candidate attains it. On a truncated build (the reverse ε-machine is
    infinite) that would be the truncation's excess entropy, so ``lower`` is 0.
    """
    start = time.monotonic()
    bidir, build_meta = resolve_bidirectional(
        machine, reverse_max_states=reverse_max_states, use_ladder=use_ladder, time_budget=time_budget
    )
    if time_budget is not None:
        time_budget = max(0.0, time_budget - (time.monotonic() - start))
    result = _bracket_search(
        bidir,
        objective="wyner",
        targeted=False,
        max_states=max_states,
        starts=starts,
        memory_starts=memory_starts,
        residual_atol=residual_atol,
        reproduction_atol=reproduction_atol,
        large=large,
        exact_starts=exact_starts,
        dit_fallback=dit_fallback,
        coverage="off",
        entropy_sweep_starts=entropy_sweep_starts,
        bilevel=bilevel,
        coupled_alternating=coupled_alternating,
        coupled_dual_strategy=coupled_dual_strategy,
        time_budget=time_budget,
        rng=rng,
        window_lower=(0.0, "trivial lower bound") if build_meta["bidir_class"] == "truncated" else None,
    )
    result.stages.insert(0, {"stage": "bidirectional build", **build_meta})
    return result


def generative_model(
    machine: BidirectionalEpsilonMachine | EpsilonMachine,
    *,
    reverse_max_states: int = 10_000,
    use_ladder: bool = True,
    max_states: int | None = None,
    starts: int = 20,
    memory_starts: int = 10,
    residual_atol: float = 1e-7,
    reproduction_atol: float = 1e-5,
    large: int = 9,
    exact_starts: int = 30,
    dit_fallback: bool = True,
    coverage: Literal["off", "heuristic", "certified"] = "certified",
    coverage_mu_starts: int = 25,
    coverage_k_max: int = 8,
    coverage_certified_only: bool = False,
    generator_heaviest_term: bool = True,
    hmm_search: bool = True,
    hmm_search_starts: int = 8,
    simplex_chains: bool = True,
    global_bound: bool = False,
    global_bound_states: int | None = None,
    strassen_bound: bool = False,
    generator_caps: int = 2,
    targeted: bool = True,
    entropy_sweep_starts: int = 80,
    bilevel: bool = True,
    early_certified: bool = True,
    coupled_alternating: bool = False,
    coupled_dual_strategy: bool = True,
    time_budget: float | None = None,
    rng: np.random.Generator | None = None,
) -> GenerativeModelResult:
    """Full generative-complexity search from a forward ε-machine or bidirectional presentation.

    1. Build a bidirectional ε-machine (preflight / optional retry ladder). On a truncation (the reverse ε-machine
       is infinite) the future-window generator coverage bound replaces the lower bounds computed on it; see
       "Truncated builds" in the module docstring. When the build explodes, the search falls back to the forward
       machine alone ("Exploding builds" there).
    2. Certified lower bounds and persistent-crypticity test on the edge.
    3. When :math:`p.\\chi^+ \\approx p.\\chi^- \\approx 0` (cryptic order at most 1), the exact path writes down
       the generator of a least-entropy separating decomposition with at most :math:`K(P)` terms
       (:mod:`~sofic.generators.separating_generators`), and the search returns once some
       :math:`\\op{G}{S^+ : S^-}` optimum generates (theorem path).
    4. Otherwise the simplex-chain search for exact one-sided generators, memory lifts, lifted channels on small
       joints, then
       :func:`~sofic.generators.universal_optimizer.universal_generative_optimizer`
       (full coupled equations).

    The final ``stages`` entry is a **reliability summary** (``certified``, ``gap``, sources, …).
    With ``time_budget`` (seconds) the search becomes anytime: every stage gets a share of the time left
    and stops at its deadline, the stages from the simplex-chain search on stop a fifth of the budget early
    so that the final generator heaviest-term bound (on a truncation, the second future-window pass) keeps
    that time, and once the budget is spent the rest are skipped and the best verified bracket so far is
    returned with ``budget_exhausted`` set. The coupled search's ε-machine seed, the first start of the exact
    common information search and the targeted line-split polish finish past their deadlines, so a run can
    still overrun by those. The bidirectional build counts against the budget: the first build stops at half
    of it, which counts as an explosion, and the retry ladder stops at the end of it
    (see :func:`~sofic.generators.bidirectional_build.try_build_bidirectional`).
    ``global_bound``, ``global_bound_states`` and ``strassen_bound`` are as in
    :func:`generative_model_from_bidirectional`.
    """
    start = time.monotonic()
    try:
        bidir, build_meta = resolve_bidirectional(
            machine, reverse_max_states=reverse_max_states, use_ladder=use_ladder, time_budget=time_budget
        )
    except _BuildExplosionError as exc:
        return _forward_only_result(
            exc.forward,
            exc.meta,
            explicit=generator_caps,
            k_max=coverage_k_max,
            hmm_search=hmm_search,
            hmm_search_starts=hmm_search_starts,
            global_bound=global_bound,
            strassen_bound=strassen_bound,
            reproduction_atol=reproduction_atol,
            time_budget=None if time_budget is None else max(0.0, time_budget - (time.monotonic() - start)),
            rng=rng,
        )
    window_lower, window_log, window_resume = None, [], None
    if build_meta["bidir_class"] == "truncated":
        stop = None
        if time_budget is not None:
            stop = time.monotonic() + _WINDOW_SHARE * max(0.0, time_budget - (time.monotonic() - start))
        value, source, window_log, window_resume = _future_window_bound(
            bidir.forward_machine, explicit=generator_caps, k_max=coverage_k_max, deadline=stop
        )
        window_lower = (value, source)
    if time_budget is not None:
        time_budget = max(0.0, time_budget - (time.monotonic() - start))
    result = _bracket_search(
        bidir,
        objective="entropy",
        max_states=max_states,
        starts=starts,
        memory_starts=memory_starts,
        residual_atol=residual_atol,
        reproduction_atol=reproduction_atol,
        stages=("machines", "exact", "chains", "memory", "functional", "lifted", "coupled", "hmm"),
        large=large,
        exact_starts=exact_starts,
        dit_fallback=dit_fallback,
        coverage=coverage,
        coverage_mu_starts=coverage_mu_starts,
        coverage_k_max=coverage_k_max,
        coverage_certified_only=coverage_certified_only,
        generator_heaviest_term=generator_heaviest_term,
        hmm_search=hmm_search,
        hmm_search_starts=hmm_search_starts,
        simplex_chains=simplex_chains,
        global_bound=global_bound,
        global_bound_states=global_bound_states,
        strassen_bound=strassen_bound,
        generator_caps=generator_caps,
        targeted=targeted,
        entropy_sweep_starts=entropy_sweep_starts,
        bilevel=bilevel,
        early_certified=early_certified,
        early_theorem_g_exit=True,
        universal_coupled=True,
        coupled_alternating=coupled_alternating,
        coupled_dual_strategy=coupled_dual_strategy,
        time_budget=time_budget,
        rng=rng,
        window_lower=window_lower,
        window_resume=window_resume,
    )
    result.stages[:0] = [{"stage": "bidirectional build", **build_meta}, *window_log]
    return result


def ultimate_generative_model(
    machine: BidirectionalEpsilonMachine | EpsilonMachine,
    **kwargs: Any,
) -> GenerativeModelResult:
    """Deprecated alias for :func:`generative_model`."""
    warnings.warn(
        "ultimate_generative_model is renamed to generative_model; update call sites",
        DeprecationWarning,
        stacklevel=2,
    )
    return generative_model(machine, **kwargs)


__all__ = [
    "GenerativeModelResult",
    "generative_model",
    "generative_model_from_bidirectional",
    "minimal_wyner_model",
    "resolve_bidirectional",
    "ultimate_generative_model",
]
