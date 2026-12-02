"""Certified caps on the heaviest generator states and the coverage bound they give."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sofic.examples.epsilon_machines import from_symbol_matrices, golden_mean_bidirectional
from sofic.generators import coupled_generators as cg
from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
from sofic.generators.coverage_bound import mu1_vertex
from sofic.generators.functional_generators import functional_cover_search
from sofic.generators.generator_caps import (
    certified_generator_weight_cap,
    generator_coverage_bound,
    generator_weight_cap,
    verify_weight_cap_certificate,
)
from tests.test_coupled_generators import _rll

_SURVEY_UPPER = 1.50195  # minimal functional generator of the survey process below


def _survey_machine() -> BidirectionalEpsilonMachine:
    """Survey process ((1, 1), (2, 0), (1, 0)): full-support joint, bracket [G ~ 1.097, 1.502] before these caps."""
    a, b, c = 0.6638466315183409, 0.7235161688504436, 0.5389064686238092
    mats = {
        0: np.array([[0.0, a, 0.0], [0.0, 0.0, b], [0.0, c, 0.0]]),
        1: np.array([[0.0, 1 - a, 0.0], [1 - b, 0.0, 0.0], [1 - c, 0.0, 0.0]]),
    }
    return BidirectionalEpsilonMachine.from_forward(from_symbol_matrices((0, 1, 2), (0, 1), mats))


def _joint(problem: cg._GeneratorProblem) -> np.ndarray:
    return problem.lifted.plus.T @ (problem.p_pair[:, None] * problem.lifted.minus)


def test_cap_meets_known_minimal_generators() -> None:
    golden = cg._GeneratorProblem(golden_mean_bidirectional(0.5))
    assert generator_weight_cap(golden, 1, max_nodes=200) == pytest.approx(2 / 3, abs=1e-6)
    rll = cg._GeneratorProblem(_rll())
    # the minimal (2, inf) generator has state weights (1/2, 1/4, 1/4)
    assert generator_weight_cap(rll, 1, max_nodes=200) >= 0.5 - 1e-9
    assert generator_weight_cap(rll, 2, max_nodes=200) >= 0.75 - 1e-9


def test_generator_coverage_meets_three_halves_on_rll() -> None:
    cov = generator_coverage_bound(_rll(), explicit=2, max_nodes=(200, 400))
    # caps (1/2, 3/4, 1) give H(1/2, 1/4, 1/4) = 3/2, the entropy of the known minimal generator
    assert cov.caps[:2] == pytest.approx((0.5, 0.75), abs=1e-6)
    assert cov.value == pytest.approx(1.5, abs=1e-6)


def test_forward_joint_stationarity_tightens_the_two_state_cap() -> None:
    problem = cg._GeneratorProblem(_survey_machine())
    cover = functional_cover_search(problem)
    weights = np.sort(np.bincount(cover.labels, weights=problem.p_pair))[::-1]
    cap2 = generator_weight_cap(problem, 2, max_nodes=600)
    # 0.918 without the forward joint-moment rows at this budget (0.907 with them on macOS)
    assert weights[:2].sum() <= cap2 + 1e-9 < 0.915


def test_rll_caps_are_exactly_one_half_and_three_quarters() -> None:
    rll = cg._GeneratorProblem(_rll())
    for k, nodes, cap in ((1, 200, Fraction(1, 2)), (2, 400, Fraction(3, 4))):
        cert = certified_generator_weight_cap(rll, k, max_nodes=nodes, data_denominator=10**6)
        # the true (2, inf) edge law has denominators <= 16, the unique such rationals this close
        assert cert.data_error < 1 / (2 * 10**12)
        assert cert.cap == cap and cert.failed == 0
        assert verify_weight_cap_certificate(rll, cert)


def test_verifier_rejects_tampered_certificates() -> None:
    rll = cg._GeneratorProblem(_rll())
    cert = certified_generator_weight_cap(rll, 1, max_nodes=60, data_denominator=10**6)
    assert verify_weight_cap_certificate(rll, cert)
    assert not verify_weight_cap_certificate(rll, replace(cert, cap=Fraction(49, 100)))
    assert not verify_weight_cap_certificate(rll, replace(cert, records=cert.records[1:]))


def test_caps_dominate_the_functional_generator_and_improve_on_mu1() -> None:
    problem = cg._GeneratorProblem(_survey_machine())
    cover = functional_cover_search(problem)
    weights = np.sort(np.bincount(cover.labels, weights=problem.p_pair))[::-1]
    cap1 = generator_weight_cap(problem, 1, max_nodes=300)
    cap2 = generator_weight_cap(problem, 2, max_nodes=300)
    assert weights[0] <= cap1 + 1e-9
    assert weights[:2].sum() <= cap2 + 1e-9
    assert cap1 < mu1_vertex(_joint(problem)).value - 0.05


def test_generator_coverage_exceeds_exact_common_information_on_survey_process() -> None:
    problem = cg._GeneratorProblem(_survey_machine())
    cov = generator_coverage_bound(problem, explicit=2, max_nodes=(300, 600))
    g_estimate, _ = cg.separating_optima(problem, starts=10, rng=np.random.default_rng(0))
    assert cov.certified
    assert g_estimate + 0.1 < cov.value <= _SURVEY_UPPER + 1e-9


def test_generative_model_reports_generator_coverage() -> None:
    from sofic.generators.generative_search import generative_model_from_bidirectional

    result = generative_model_from_bidirectional(
        _survey_machine(), stages=("machines", "functional"), generator_caps=1, rng=np.random.default_rng(0)
    )
    assert result.lower_source == "generator coverage bound (certified)"
    assert result.lower_certified
    assert 1.15 < result.lower <= result.upper + 1e-9


def test_expired_deadline_still_gives_a_valid_cap() -> None:
    import time

    rll = cg._GeneratorProblem(_rll())
    cap = generator_weight_cap(rll, 1, max_nodes=10_000, deadline=time.monotonic())
    assert 0.5 - 1e-9 <= cap <= 1.0
    cov = generator_coverage_bound(rll, explicit=2, deadline=time.monotonic())
    assert cov.value <= 1.5 + 1e-6


def test_a_resumed_coverage_bound_branches_as_one_search() -> None:
    from sofic.generators.generator_caps import _resumable_coverage_bound

    problem = cg._GeneratorProblem(_survey_machine())
    kwargs = {"k_max": 8, "explicit": 2, "deadline": None}
    first, leaves = _resumable_coverage_bound(problem, max_nodes=(40, 80), **kwargs)
    resumed, _ = _resumable_coverage_bound(problem, max_nodes=(80, 160), leaves=leaves, **kwargs)
    whole = generator_coverage_bound(problem, explicit=2, max_nodes=(120, 240))
    assert first.value < resumed.value
    assert resumed.caps == whole.caps and resumed.value == whole.value


def test_child_lps_get_the_time_left_and_keep_the_parent_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a deadline, a child LP that HiGHS stops at its time limit keeps the parent's bound."""
    import time
    from types import SimpleNamespace

    import sofic.generators.generator_caps as gc

    real = gc.linprog
    seen: list[dict | None] = []

    def fake(*args, options=None, **kwargs):
        seen.append(options)
        if options is not None:
            return SimpleNamespace(status=1, success=False, fun=None)
        return real(*args, **kwargs)

    monkeypatch.setattr(gc, "linprog", fake)
    relaxation = gc._HeaviestStatesRelaxation(cg._GeneratorProblem(golden_mean_bidirectional(0.5)), 1)
    leaves, infeasible = gc._branch_and_bound(relaxation, 4, deadline=time.monotonic() + 60)
    assert seen[0] is None
    assert len(seen) > 1 and all(o is not None and 0 < o["time_limit"] <= 60 for o in seen[1:])
    root = relaxation.bound(gc._root(relaxation))
    assert not infeasible
    assert max(b for b, _, _ in leaves) == pytest.approx(root)


def test_a_box_highs_presolve_calls_infeasible_keeps_its_generator_state() -> None:
    """A belief box holding the heaviest state (weight 0.4976862) of a 3-state generator of a 3-state process.

    scipy 1.17's HiGHS with presolve calls the box's one-explicit-state LP infeasible, which dropped the box at
    depth 81 of the branch and bound; without presolve the LP's optimum is 0.4976867.
    """
    import sofic.generators.generator_caps as gc

    mats = {
        0: np.array([[0.0, 0.10369669321827639, 0.0], [0.0, 0.0, 0.67213678972452], [0.0, 0.9987816335358809, 0.0]]),
        1: np.array(
            [[0.8963033067817237, 0.0, 0.0], [0.0, 0.0, 0.32786321027548004], [0.0012183664641191093, 0.0, 0.0]]
        ),
    }
    machine = BidirectionalEpsilonMachine.from_forward(
        from_symbol_matrices((0, 1, 2), (0, 1), mats), reverse_max_states=1000
    )
    u = 2.0**-10
    box = (
        np.array([u, 0.0, 1 - 2 * u]),
        np.array([2 * u, u, 1 - u]),
        np.array([0.0, 0.0, 0.0, 0.0, 1 - 6 * u, 0.0, 0.0, 0.0, 2 * u]),
        np.array([2 * u, 2 * u, 2 * u, 2 * u, 1 - 4 * u, 2 * u, 2 * u, 2 * u, 4 * u]),
    )
    relaxation = gc._HeaviestStatesRelaxation(cg._GeneratorProblem(machine), 1)
    assert relaxation.bound((box,)) >= 0.4976862 - 1e-7


def test_infeasible_verdicts_are_solved_again_without_presolve(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import sofic.generators.generator_caps as gc

    relaxation = gc._HeaviestStatesRelaxation(cg._GeneratorProblem(golden_mean_bidirectional(0.5)), 1)
    root = gc._root(relaxation)
    expected = relaxation.bound(root)
    real = gc.linprog
    seen: list[dict | None] = []

    def fake(*args, options=None, **kwargs):
        seen.append(options)
        if options is None:
            return SimpleNamespace(status=2, success=False, fun=None)
        return real(*args, options=options, **kwargs)

    monkeypatch.setattr(gc, "linprog", fake)
    assert relaxation.bound(root) == pytest.approx(expected)
    assert seen == [None, {"presolve": False}]


def test_a_box_is_dropped_only_with_a_farkas_certificate(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import sofic.generators.generator_caps as gc
    from sofic.generators.certificates import CertifiedLPResult

    relaxation = gc._HeaviestStatesRelaxation(cg._GeneratorProblem(golden_mean_bidirectional(0.5)), 1)
    root = gc._root(relaxation)
    monkeypatch.setattr(gc, "linprog", lambda *args, **kwargs: SimpleNamespace(status=2, success=False, fun=None))
    # the certificate's own solves are not patched; they find the LP feasible, so the box stays with the trivial bound
    assert relaxation.bound(root) == 1.0
    infeasible = CertifiedLPResult("infeasible", None, None)
    monkeypatch.setattr(gc._HeaviestStatesRelaxation, "certified_bound", lambda self, boxes: infeasible)
    assert relaxation.bound(root) is None


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 6).flatmap(lambda n: st.tuples(*[st.tuples(st.floats(0, 1), st.floats(0, 1))] * n)))
def test_tighten_matches_exact_rational_arithmetic(bounds):
    from sofic.generators.generator_caps import _tighten
    from tests.oracles import tighten_exact

    lo = np.array([min(a, b) for a, b in bounds])
    hi = np.array([max(a, b) for a, b in bounds])
    exact = tighten_exact(lo.copy(), hi.copy())
    fast = _tighten(lo.copy(), hi.copy())
    if exact is None:
        assert fast is None
    else:
        assert fast is not None
        np.testing.assert_array_equal(fast[0], exact[0])
        np.testing.assert_array_equal(fast[1], exact[1])
