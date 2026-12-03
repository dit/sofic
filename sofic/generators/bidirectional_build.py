"""Preflight and retry-ladder construction of bidirectional ε-machines for surveys.

When the reverse mixed-state presentation does not close at the default cap,
``build_bidirectional_with_ladder`` raises ``max_states`` until the edge tensor
``Pe`` of :class:`~sofic.generators.coupled_generators._GeneratorProblem` stabilizes.
With a time budget every build has a deadline, checked in the mixed-state enumeration and in the ε-machine and
bidirectional constructions built on it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from sofic.exceptions import MixedStateDeadlineError, MixedStateExplosionError, StochasticValidationError
from sofic.generators.bidirectional_construction import (
    build_bidirectional_epsilon_machine,
    infer_reverse_epsilon_machine,
)
from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
from sofic.generators.epsilon_machine import EpsilonMachine

BidirClass = Literal["finite", "truncated", "explosion", "failed_build"]

_DEFAULT_CAPS = (10_000, 50_000, 200_000)


@dataclass(frozen=True)
class BidirPreflightResult:
    """Classification before or after attempting a bidirectional build.

    ``deadline_reached`` marks an ``"explosion"`` that is a build stopped at its deadline, not at its cap.
    """

    bidir_class: BidirClass
    reverse_max_states: int | None = None
    reverse_recurrence_finite: bool | None = None
    reverse_twins_finite: bool | None = None
    error: str | None = None
    deadline_reached: bool = False


@dataclass(frozen=True)
class BidirBuildResult:
    """Bidirectional machine plus build metadata for logging and surveys."""

    bidir: BidirectionalEpsilonMachine | None
    preflight: BidirPreflightResult
    pe_drift: float | None = None
    edge_stabilized: bool | None = None
    budget_exhausted: bool = False


def _edge_tensor(bidir: BidirectionalEpsilonMachine) -> np.ndarray:
    from sofic.generators.coupled_generators import _GeneratorProblem

    problem = _GeneratorProblem(bidir)
    return np.asarray(problem.Pe, float)


def _pe_max_drift(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return np.inf
    return float(np.max(np.abs(a - b)))


def preflight_bidir(forward: EpsilonMachine, *, reverse_max_states: int = 10_000) -> BidirPreflightResult:
    """Classify reverse presentation and whether a bidirectional machine builds at ``reverse_max_states``."""
    return _preflight(forward, reverse_max_states)[0]


def _preflight(
    forward: EpsilonMachine, reverse_max_states: int, deadline: float | None = None
) -> tuple[BidirPreflightResult, BidirectionalEpsilonMachine | None]:
    """:func:`preflight_bidir` plus the bidirectional machine it built (``None`` unless it built). The build stops
    at ``deadline`` (a :func:`time.monotonic` value), which counts as an explosion."""
    twins = forward.reverse_is_finite()
    recurrence = forward.reverse_epsilon_machine_is_finite()
    try:
        reverse = infer_reverse_epsilon_machine(forward, max_states=reverse_max_states, deadline=deadline)
        bidir = build_bidirectional_epsilon_machine(forward, reverse, deadline=deadline)
    except MixedStateExplosionError as exc:
        return BidirPreflightResult(
            "explosion",
            reverse_max_states=reverse_max_states,
            reverse_recurrence_finite=recurrence,
            reverse_twins_finite=twins,
            error=str(exc)[:300],
            deadline_reached=isinstance(exc, MixedStateDeadlineError),
        ), None
    except (StochasticValidationError, ValueError) as exc:
        return BidirPreflightResult(
            "failed_build",
            reverse_max_states=reverse_max_states,
            reverse_recurrence_finite=recurrence,
            reverse_twins_finite=twins,
            error=str(exc)[:300],
        ), None
    if recurrence:
        return BidirPreflightResult(
            "finite",
            reverse_max_states=reverse_max_states,
            reverse_recurrence_finite=True,
            reverse_twins_finite=twins,
        ), bidir
    return BidirPreflightResult(
        "truncated",
        reverse_max_states=reverse_max_states,
        reverse_recurrence_finite=False,
        reverse_twins_finite=twins,
    ), bidir


def build_bidirectional_with_ladder(
    forward: EpsilonMachine,
    *,
    caps: tuple[int, ...] = _DEFAULT_CAPS,
    edge_tol: float = 1e-8,
    time_budget: float | None = None,
    max_reverse_states: int | None = None,
    exploded: tuple[BidirPreflightResult, float] | None = None,
) -> BidirBuildResult:
    """Build a bidirectional machine, increasing reverse ``max_states`` until ``Pe`` stabilizes.

    With ``time_budget`` (seconds) the ladder stops before a cap whose forecast cost would overrun
    the budget, and ``budget_exhausted`` is set on the result. The forecast scales the previous cap's
    time by the square of the cap ratio (construction time grows faster than linearly in the cap), and
    every build stops at the end of the budget, which ends the ladder. A build whose reverse machine has
    more than ``max_reverse_states`` states is classified as an explosion: such truncated machines are far
    too large for any generator search.
    ``exploded`` is ``(preflight, seconds)`` of a build that already exploded: caps at or below its cap are
    not tried again, its time is the first forecast's, and its preflight is returned if no cap runs.
    """
    start = time.monotonic()
    end = None if time_budget is None else start + time_budget
    last_pe: np.ndarray | None = None
    last_bidir: BidirectionalEpsilonMachine | None = None
    last_preflight: BidirPreflightResult | None = None if exploded is None else exploded[0]
    ceiling = None if exploded is None else exploded[0].reverse_max_states
    previous = None if exploded is None or ceiling is None else (ceiling, exploded[1])
    exhausted = False

    for cap in caps:
        if ceiling is not None and cap <= ceiling:
            continue
        if time_budget is not None and previous is not None:
            prev_cap, prev_seconds = previous
            forecast = prev_seconds * (cap / prev_cap) ** 2
            if time.monotonic() - start + forecast > time_budget:
                exhausted = True
                break
        attempt = time.monotonic()
        pre, bidir = _preflight(forward, cap, deadline=end)
        if pre.deadline_reached:
            last_preflight = last_preflight if last_bidir is not None else pre
            exhausted = True
            break
        if bidir is not None and max_reverse_states is not None:
            size = len(list(bidir.reverse_machine.states()))
            if size > max_reverse_states:
                error = f"reverse machine has {size} states, more than max_reverse_states={max_reverse_states}"
                pre, bidir = replace(pre, bidir_class="explosion", error=error), None
        last_preflight = pre
        if bidir is None:
            previous = (cap, time.monotonic() - attempt)
            ceiling = cap if ceiling is None else max(ceiling, cap)
            continue
        pe = _edge_tensor(bidir)
        previous = (cap, time.monotonic() - attempt)
        if last_pe is not None:
            drift = _pe_max_drift(last_pe, pe)
            if drift <= edge_tol:
                return BidirBuildResult(
                    bidir,
                    pre,
                    pe_drift=drift,
                    edge_stabilized=True,
                )
        last_pe, last_bidir = pe, bidir

    if last_bidir is not None and last_preflight is not None:
        drift = None if last_pe is None else 0.0
        return BidirBuildResult(
            last_bidir,
            last_preflight,
            pe_drift=drift,
            edge_stabilized=False,
            budget_exhausted=exhausted,
        )

    if last_preflight is not None:
        return BidirBuildResult(None, last_preflight, budget_exhausted=exhausted)
    pre = preflight_bidir(forward, reverse_max_states=caps[-1])
    return BidirBuildResult(None, pre)


def try_build_bidirectional(
    forward: EpsilonMachine,
    *,
    reverse_max_states: int = 10_000,
    use_ladder: bool = False,
    caps: tuple[int, ...] = _DEFAULT_CAPS,
    edge_tol: float = 1e-8,
    time_budget: float | None = None,
    max_reverse_states: int | None = None,
) -> BidirBuildResult:
    """Single-cap build, or ladder when ``use_ladder`` and the default cap explodes.

    ``time_budget`` (seconds, including the first preflight) and ``max_reverse_states`` are passed on
    to :func:`build_bidirectional_with_ladder`, which skips the caps up to ``reverse_max_states``. With a
    budget the first build stops at half of it; a build stopped there counts as an explosion with
    ``budget_exhausted`` set and gets no ladder, so the caller keeps the rest of the budget.
    """
    start = time.monotonic()
    first = None if time_budget is None else start + 0.5 * time_budget
    pre, bidir = _preflight(forward, reverse_max_states, deadline=first)
    if pre.deadline_reached:
        return BidirBuildResult(None, pre, budget_exhausted=True)
    if pre.bidir_class == "explosion" and use_ladder:
        elapsed = time.monotonic() - start
        remaining = None if time_budget is None else max(0.0, time_budget - elapsed)
        return build_bidirectional_with_ladder(
            forward,
            caps=caps,
            edge_tol=edge_tol,
            time_budget=remaining,
            max_reverse_states=max_reverse_states,
            exploded=(pre, elapsed),
        )
    if bidir is None:
        return BidirBuildResult(None, pre)
    return BidirBuildResult(bidir, pre, edge_stabilized=True, pe_drift=0.0)


__all__ = [
    "BidirBuildResult",
    "BidirPreflightResult",
    "build_bidirectional_with_ladder",
    "preflight_bidir",
    "try_build_bidirectional",
]
