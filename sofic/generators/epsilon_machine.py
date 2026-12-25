"""Epsilon machines (unifilar causal presentations)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self

from sofic.generators.mealy import MealyHMM
from sofic.generators.moore import MooreHMM

if TYPE_CHECKING:
    from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine
    from sofic.generators.block_entropy import BlockEntropyDiagram
    from sofic.generators.minimal_generative_model import (
        FunctionalGenerativeModel,
        GacsKornerGenerativeModel,
        MinimalGenerativeModel,
        WynerGenerativeModel,
    )
    from sofic.generators.synchronization_diagnostics import PredictiveSeparation, SynchronizationError


class EpsilonMachine(MealyHMM):
    """Unifilar Mealy HMM: minimal causal presentation of a stationary process.

    Validates row-unifilarity on emissions and exposes computational mechanics
    quantities (entropy rate, statistical complexity, synchronization orders).

    Examples
    --------
    >>> from sofic.examples import golden_mean
    >>> eps = golden_mean(0.5)
    >>> eps.markov_order()
    1
    """

    _bidirectional_machine: BidirectionalEpsilonMachine | None = None
    _bidirectional_machine_fingerprint: tuple[Any, ...] | None = None

    def validate(self) -> None:
        super().validate()
        self._check_unifilar()

    @classmethod
    def from_hmm(
        cls, hmm: MealyHMM | MooreHMM, *, max_states: int = 10_000, deadline: float | None = None
    ) -> EpsilonMachine:
        """Build the ε-machine of ``hmm``'s process.

        ``max_states`` caps the mixed-state enumeration used for non-unifilar
        input; exceeding it raises
        :class:`~sofic.exceptions.MixedStateExplosionError`. Past ``deadline`` (a
        :func:`time.monotonic` value) the enumeration or the minimization stops with
        :class:`~sofic.exceptions.MixedStateDeadlineError`, also an explosion.

        With floating-point probabilities, beliefs within the mixed-state
        tolerance (``rtol=1e-9``, ``atol=1e-12``) are merged. A belief set that
        converges to a limit point -- an infinite ε-machine -- can therefore
        close at a finite approximation instead of raising. Use exact
        (sympy) probabilities when the answer must be exact.
        """
        from sofic.generators.epsilon_construction import build_epsilon_machine

        return build_epsilon_machine(hmm, max_states=max_states, deadline=deadline)

    @classmethod
    def from_sequence(
        cls,
        sequence: Sequence[Any],
        *,
        method: Literal["cssr", "subtree", "spectral"] = "cssr",
        **kwargs: Any,
    ) -> EpsilonMachine:
        """Reconstruct an ε-machine from an observed symbol sequence.

        Parameters
        ----------
        sequence
            Observed process realization.
        method
            ``"cssr"`` for Causal-State Splitting Reconstruction,
            ``"subtree"`` for depth-``L`` subtree merging (pass ``L=...``), or
            ``"spectral"`` for Hankel-SVD learning followed by mixed-state
            extraction.
        **kwargs
            Forwarded to :func:`~sofic.inference.cssr.learn_epsilon_machine_cssr`,
            :func:`~sofic.inference.cssr.learn_epsilon_machine_subtree`, or
            :func:`~sofic.inference.spectral.learn_epsilon_machine_spectral`.
        """
        if method == "cssr":
            from sofic.inference.cssr.process import learn_epsilon_machine_cssr

            return learn_epsilon_machine_cssr(sequence, **kwargs)
        if method == "subtree":
            from sofic.inference.cssr.subtree import learn_epsilon_machine_subtree

            return learn_epsilon_machine_subtree(sequence, **kwargs)
        if method == "spectral":
            from sofic.inference.spectral import learn_epsilon_machine_spectral

            return learn_epsilon_machine_spectral(sequence, **kwargs)
        raise ValueError(f"unknown inference method {method!r}")

    def copy(self) -> Self:
        cloned = super().copy()
        cloned._bidirectional_machine = None
        cloned._bidirectional_machine_fingerprint = None
        return cloned

    def invalidate_bidirectional_cache(self) -> None:
        """Clear the cached bidirectional presentation."""
        self._bidirectional_machine = None
        self._bidirectional_machine_fingerprint = None

    def to_bidirectional(self) -> BidirectionalEpsilonMachine:
        """Return the bidirectional presentation, building and caching on first use."""
        fingerprint = self._bidirectional_cache_fingerprint()
        if self._bidirectional_machine is None or self._bidirectional_machine_fingerprint != fingerprint:
            from sofic.generators.bidirectional_epsilon_machine import BidirectionalEpsilonMachine

            self._bidirectional_machine = BidirectionalEpsilonMachine.from_forward(self)
            self._bidirectional_machine_fingerprint = fingerprint
        return self._bidirectional_machine

    def _bidirectional_cache_fingerprint(self) -> tuple[Any, ...]:
        states = tuple(
            (
                repr(state),
                tuple(sorted((repr(key), repr(value)) for key, value in self.graph.state_attrs(state).items())),
            )
            for state in sorted(self.states(), key=repr)
        )
        transitions = tuple(
            sorted(
                (
                    repr(transition.source),
                    repr(transition.target),
                    tuple(sorted((repr(key), repr(value)) for key, value in transition.data.items())),
                )
                for transition in self.transitions()
            )
        )
        initial = tuple(sorted((repr(state), float(mass)) for state, mass in self.initial_distribution.items()))
        alphabet = tuple(sorted(repr(symbol) for symbol in self.observation_alphabet))
        return (states, transitions, initial, alphabet)

    def statistical_complexity(self) -> float:
        """C_mu = H[causal state] under the stationary distribution."""
        return self.state_entropy()

    def bidirectional_statistical_complexity(self) -> float:
        """C± = H[S⁺, S⁻] under the bidirectional stationary distribution."""
        return self.to_bidirectional().statistical_complexity()

    def excess_entropy(self) -> float:
        """Excess entropy ``E`` from the bidirectional machine when available."""
        from sofic.generators.block_entropy import _excess_entropy

        return _excess_entropy(self)

    def predicted_information(self) -> float:
        """ρ_μ = I[X₀ : S⁺₀] — predicted information rate (James et al., 2013)."""
        return self.to_bidirectional().predicted_information()

    def bound_information(self) -> float:
        """b_μ = I[X₀ : S⁻₁ | S⁺₀] — bound information rate (James et al., 2013)."""
        return self.to_bidirectional().bound_information()

    def ephemeral_information(self) -> float:
        """r_μ = H[X₀ | S⁺₀, S⁻₁] — ephemeral information rate (James et al., 2013)."""
        return self.to_bidirectional().ephemeral_information()

    def structural_ephemeral_information(self) -> float:
        """r_μ^struct = H[S⁺₁ | S⁺₀, S⁻₁] — structural (branching) part of r_μ."""
        return self.to_bidirectional().structural_ephemeral_information()

    def parallel_edge_information(self) -> float:
        """r_μ^par = H[X₀ | S⁺₀, S⁺₁, S⁻₁] — parallel-edge (gauge) part of r_μ."""
        return self.to_bidirectional().parallel_edge_information()

    def reverse_structural_ephemeral_information(self) -> float:
        """r̄_μ^struct = H[S⁻₀ | S⁺₀, S⁻₁] — reverse structural (branching) part of r_μ."""
        return self.to_bidirectional().reverse_structural_ephemeral_information()

    def forward_only_structural_ephemeral(self) -> float:
        """r_μ^fwd = H[S⁺₁ | S⁺₀, S⁻₁, S⁻₀] — forward-only ephemeral branch."""
        return self.to_bidirectional().forward_only_structural_ephemeral()

    def reverse_only_structural_ephemeral(self) -> float:
        """r_μ^rev = H[S⁻₀ | S⁺₀, S⁻₁, S⁺₁] — reverse-only ephemeral branch."""
        return self.to_bidirectional().reverse_only_structural_ephemeral()

    def joint_structural_ephemeral(self) -> float:
        """r_μ^joint = I[S⁺₁ : S⁻₀ | S⁺₀, S⁻₁] — joint ephemeral branch."""
        return self.to_bidirectional().joint_structural_ephemeral()

    def pure_gauge_information(self) -> float:
        """r_μ^gauge = H[X₀ | S⁺₀, S⁻₁, S⁺₁, S⁻₀] — pure-gauge ephemeral branch."""
        return self.to_bidirectional().pure_gauge_information()

    def bound_structural_information(self) -> float:
        """b_μ^struct = I[S⁺₁ : S⁻₁ | S⁺₀] — structural (branching) part of b_μ."""
        return self.to_bidirectional().bound_structural_information()

    def bound_parallel_edge_information(self) -> float:
        """b_μ^par = I[X₀ : S⁻₁ | S⁺₀, S⁺₁] — parallel-edge (gauge) part of b_μ."""
        return self.to_bidirectional().bound_parallel_edge_information()

    def reverse_bound_information(self) -> float:
        """b̄_μ = I[X₀ : S⁺₀ | S⁻₁] — reverse (retrodictive) bound information (= b_μ)."""
        return self.to_bidirectional().reverse_bound_information()

    def reverse_bound_structural_information(self) -> float:
        """b̄_μ^struct = I[S⁻₀ : S⁺₀ | S⁻₁] — structural part of the reverse bound."""
        return self.to_bidirectional().reverse_bound_structural_information()

    def reverse_bound_gauge_information(self) -> float:
        """b̄_μ^gauge = I[X₀ : S⁺₀ | S⁻₁, S⁻₀] — reverse bound-gauge (Theorem A′, ≈ 0)."""
        return self.to_bidirectional().reverse_bound_gauge_information()

    def information_anatomy(self) -> dict[str, float]:
        """Return ρ_μ, b_μ, r_μ, h_μ, E, χ = C_μ − E, and χ± = C± − E for this ε-machine."""
        return self.to_bidirectional().information_anatomy()

    def five_variable_anatomy(self) -> dict[str, float]:
        """Full five-variable anatomy: four-atom ephemeral partition + reverse bound mirror."""
        return self.to_bidirectional().five_variable_anatomy()

    def internal_markov_entropy_rate(self) -> float:
        """h_μ^imc = H[S⁺₁ | S⁺₀] — entropy rate of the internal (causal-state) chain."""
        return self.to_bidirectional().internal_markov_entropy_rate()

    def reverse_internal_markov_entropy_rate(self) -> float:
        """h̄_μ^imc = H[S⁻₀ | S⁻₁] — entropy rate of the reverse causal-state chain."""
        return self.to_bidirectional().reverse_internal_markov_entropy_rate()

    def information_diagram(
        self,
        *,
        show_zero: bool = False,
        atoms: str | None = None,
        tol: float = 1e-9,
    ) -> Any:
        """Five-variable information-anatomy I-diagram (31 atoms) over the step joint."""
        return self.to_bidirectional().information_diagram(show_zero=show_zero, atoms=atoms, tol=tol)

    def plot_information_diagram(self, **kwargs: Any) -> Any:
        """Draw the five-variable information anatomy as a colour-coded UpSet plot."""
        return self.to_bidirectional().plot_information_diagram(**kwargs)

    def caekl_causal_information(self) -> float:
        """J[S⁺₀ : X₀ : S⁻₁] — CAEKL mutual info among past, present, and future causal states."""
        return self.to_bidirectional().caekl_causal_information()

    def block_entropy_diagram(self, max_length: int) -> BlockEntropyDiagram:
        """Compute finite-block entropy convergence curves up to ``max_length``."""
        from sofic.generators.block_entropy import block_entropy_diagram

        return block_entropy_diagram(self, max_length)

    def block_entropy_estimates(
        self,
        max_length: int,
        *,
        entropy_rate: float | None = None,
        use_exact: bool = True,
    ) -> Any:
        """Approximate information quantities from finite block entropies.

        With ``use_exact`` (the default) the asymptotic ``h_mu`` and excess entropy
        use the exact closed-form/bidirectional values, matching the diagram and
        block-convergence entry points. Pass ``use_exact=False`` for genuinely
        finite-length estimates (see :meth:`approximate_entropy_rate`).
        """
        from sofic.generators.block_entropy import block_entropy_estimates

        return block_entropy_estimates(self, max_length, entropy_rate=entropy_rate, use_exact=use_exact)

    def approximate_entropy_rate(self, max_length: int) -> float:
        """Approximate ``h_mu`` as the last finite-block entropy difference."""
        return self.block_entropy_estimates(max_length, use_exact=False).entropy_rate

    def approximate_excess_entropy(self, max_length: int, *, entropy_rate: float | None = None) -> float:
        """Approximate ``E`` from finite-block entropy lower/upper estimates."""
        return self.block_entropy_estimates(max_length, entropy_rate=entropy_rate, use_exact=False).excess_entropy

    def approximate_information_anatomy(
        self,
        max_length: int,
        *,
        entropy_rate: float | None = None,
    ) -> dict[str, float]:
        """Approximate anatomy rates without constructing a bidirectional machine."""
        return self.block_convergence_estimates(max_length, entropy_rate=entropy_rate).information_anatomy()

    def plot_block_entropy_diagram(self, max_length: int, ax: Any | None = None, **kwargs: Any) -> Any:
        """Compute and plot finite-block entropy convergence curves."""
        from sofic.generators.block_entropy import plot_block_entropy_diagram

        return plot_block_entropy_diagram(self, max_length, ax=ax, **kwargs)

    def block_convergence_diagram(self, max_length: int, **kwargs: Any) -> Any:
        """James et al. (2011) block convergence curves up to ``max_length``."""
        from sofic.generators.block_convergence import block_convergence_diagram

        return block_convergence_diagram(self, max_length, **kwargs)

    def block_convergence_estimates(
        self,
        max_length: int,
        *,
        entropy_rate: float | None = None,
        use_exact: bool = True,
        max_caekl_length: int | None = None,
    ) -> Any:
        """Finite-block anatomy estimates including TC, DTC, coinformation, and CAEKL."""
        from sofic.generators.block_convergence import block_convergence_estimates

        return block_convergence_estimates(
            self,
            max_length,
            entropy_rate=entropy_rate,
            use_exact=use_exact,
            max_caekl_length=max_caekl_length,
        )

    def caekl_block_information(self, length: int) -> float:
        """Block CAEKL mutual information ``J(ℓ)`` from exact word probabilities."""
        from sofic.generators.block_convergence import block_caekl

        return block_caekl(self, length)

    def caekl_rate(self, max_length: int, **kwargs: Any) -> float:
        """Asymptotic CAEKL rate ``j_μ`` from finite-block convergence.

        When :attr:`~sofic.generators.block_convergence.BlockConvergenceEstimates.caekl_rate_converged`
        is ``True``, the returned rate equals ``J(ℓ) - J(ℓ-1)`` for all sufficiently
        large ``ℓ`` in the affine tail.
        """
        return float(self.block_convergence_estimates(max_length, **kwargs).caekl_rate)

    def caekl_intercept(self, max_length: int, **kwargs: Any) -> float:
        """Subextensive intercept ``J_∞`` in ``J(ℓ) ≈ J_∞ + j_μ ℓ``."""
        return float(self.block_convergence_estimates(max_length, **kwargs).caekl_intercept_scalar)

    def caekl_rate_converged(self, max_length: int, **kwargs: Any) -> bool:
        """Whether ``j_μ`` is certified from a stable affine tail of ``J(ℓ)``."""
        return bool(self.block_convergence_estimates(max_length, **kwargs).caekl_rate_converged)

    def plot_block_convergence_diagram(self, max_length: int, ax: Any | None = None, **kwargs: Any) -> Any:
        """Compute and plot James et al. (2011) block convergence curves."""
        from sofic.generators.block_convergence import plot_block_convergence_diagram

        return plot_block_convergence_diagram(self, max_length, ax=ax, **kwargs)

    def bidirectional_crypticity(self) -> float:
        """χ = C± − E (bidirectional statistical complexity minus excess entropy)."""
        return self.to_bidirectional().bidirectional_crypticity()

    def minimal_generative_model(self, **kwargs: Any) -> MinimalGenerativeModel:
        """Construct the minimal-state-entropy generative presentation."""
        return self.to_bidirectional().minimal_generative_model(**kwargs)

    def wyner_generative_model(self, **kwargs: Any) -> WynerGenerativeModel:
        """Construct the Wyner-common-information generative presentation."""
        return self.to_bidirectional().wyner_generative_model(**kwargs)

    def functional_generative_model(self, **kwargs: Any) -> FunctionalGenerativeModel:
        """Construct the functional-common-information generative presentation."""
        return self.to_bidirectional().functional_generative_model(**kwargs)

    def gacs_korner_generative_model(self, **kwargs: Any) -> GacsKornerGenerativeModel:
        """Construct the Gács-Körner (deterministic meet) generative presentation."""
        return self.to_bidirectional().gacs_korner_generative_model(**kwargs)

    def generative_complexity(self, **kwargs: Any) -> float:
        """C_g = H[G] for the minimal generative model."""
        return self.to_bidirectional().generative_complexity(**kwargs)

    def generative_model(self, **kwargs: Any) -> Any:
        """Search for a verified minimal generator and bracket on generative complexity."""
        from sofic.generators.generative_search import generative_model

        return generative_model(self, **kwargs)

    def minimal_wyner_model(self, **kwargs: Any) -> Any:
        """Search for a verified generator minimizing ``I[W : S+, S-]`` and a bracket on it."""
        from sofic.generators.generative_search import minimal_wyner_model

        return minimal_wyner_model(self, **kwargs)

    def minimal_functional_generator(self, **kwargs: Any) -> Any:
        """Least-state-entropy generator whose state is a function of ``(S+, S-)``, with a bracket."""
        from sofic.generators.functional_generators import minimal_functional_generator

        return minimal_functional_generator(self, **kwargs)

    def canonical_rfsa_hmm(self, **kwargs: Any) -> Any:
        """Canonical-RFSA analogue; see :func:`~sofic.generators.canonical_generators.canonical_rfsa_hmm`."""
        from sofic.generators.canonical_generators import canonical_rfsa_hmm

        return canonical_rfsa_hmm(self, **kwargs)

    def maximized_prime_atomaton_hmm(self, **kwargs: Any) -> Any:
        """Prime-átomaton analogue; see :func:`~sofic.generators.canonical_generators.maximized_prime_atomaton_hmm`."""
        from sofic.generators.canonical_generators import maximized_prime_atomaton_hmm

        return maximized_prime_atomaton_hmm(self, **kwargs)

    def atomaton_hmm(self, **kwargs: Any) -> Any:
        """Átomaton analogue (reverse ε-machine run forward); see :func:`~sofic.generators.canonical_generators.atomaton_hmm`."""
        from sofic.generators.canonical_generators import atomaton_hmm

        return atomaton_hmm(self, **kwargs)

    def crypticity(self) -> float:
        """χ = C_μ − E (forward statistical complexity minus excess entropy)."""
        return self.statistical_complexity() - self.excess_entropy()

    def causal_irreversibility(self) -> float:
        """ΔC_μ = C_μ − C_μ^rev (Crutchfield et al., 2009)."""
        reverse = self.from_time_reversed(self)
        return self.statistical_complexity() - reverse.statistical_complexity()

    def stored_information_decomposition(self) -> dict[str, float]:
        """Bidirectional stored-information quantities (Ellison et al., 2009)."""
        bidir = self.to_bidirectional()
        forward = self.statistical_complexity()
        reverse = self.from_time_reversed(self).statistical_complexity()
        bidirectional = bidir.statistical_complexity()
        return {
            "forward_complexity": forward,
            "reverse_complexity": reverse,
            "bidirectional_complexity": bidirectional,
            "causal_irreversibility": forward - reverse,
            "excess_entropy": bidir.excess_entropy(),
            "crypticity": self.crypticity(),
            "bidirectional_crypticity": bidir.bidirectional_crypticity(),
        }

    def transient_information(self, max_length: int) -> float:
        """Finite-block transient information TI(L) (Ellison et al., 2009)."""
        estimates = self.block_entropy_estimates(max_length)
        return float(estimates.transient_information_estimate[max_length])

    def oracular_information(self, max_length: int) -> float:
        """Finite-block oracular information Ω(L) (Ellison et al., 2009)."""
        estimates = self.block_entropy_estimates(max_length)
        return float(estimates.oracular_information_estimate[max_length])

    def gauge_information(self, max_length: int) -> float:
        """Finite-block gauge information Γ(L) (Ellison et al., 2009)."""
        estimates = self.block_entropy_estimates(max_length)
        return float(estimates.gauge_information_estimate[max_length])

    def predictability_gain(self, max_length: int) -> float:
        """Excess ``PG(L) = h_mu(L) - h_mu`` of the length-``L`` entropy-rate estimate over the entropy rate.

        This is the discrete learning curve :math:`\\Lambda(N)` of Bialek, Nemenman & Tishby
        :cite:`bialek2001predictability` and the per-symbol redundancy :math:`r(L)` of Crutchfield & Feldman
        :cite:`CrutchfieldFeldman2003` (their eq. 35). Crutchfield & Feldman reserve "predictability gain" for the
        first difference :math:`\\Delta^2 H(L) = h_\\mu(L) - h_\\mu(L - 1)` (their eq. 36); the method keeps its name.
        """
        if max_length < 1:
            raise ValueError("max_length must be at least 1 for predictability gain")
        estimates = self.block_entropy_estimates(max_length)
        return float(estimates.predictability_gain_estimate[max_length])

    def structural_information(self) -> float:
        """Asymptotic structural information (Feldman & Crutchfield, 2003)."""
        from sofic.generators.alternative_complexity import structural_information

        return structural_information(self)

    def thermodynamic_depth(self) -> float:
        """Thermodynamic depth of causal states (Shalizi & Crutchfield, 1999)."""
        from sofic.generators.alternative_complexity import thermodynamic_depth

        return thermodynamic_depth(self)

    def spectral_complexity(self) -> float:
        """Spectral entropy of mixed-state transition eigenvalues (Riechers & Crutchfield, 2017)."""
        from sofic.generators.alternative_complexity import spectral_complexity

        return spectral_complexity(self)

    def markov_order(self) -> int | float:
        """Markov order ``R``: longest prefix-free synchronizing word length.

        Topological (probability-independent); see James et al., arXiv:1010.5545.
        Returns ``math.inf`` when no finite ``R`` exists.
        """
        from sofic.generators.synchronization import graph_from_epsilon_machine, markov_order_from_graph

        return markov_order_from_graph(graph_from_epsilon_machine(self))

    def is_markov(self) -> bool:
        """Return whether the process has finite Markov order."""
        import math

        order = self.markov_order()
        return not isinstance(order, float) or math.isfinite(order)

    def wheeler_presentation(self, **kwargs: Any) -> Any:
        """Return a Wheeler presentation of this process.

        Returns ``self`` when :meth:`~sofic.base.StateMachine.is_wheeler`,
        otherwise the smallest edge-machine refinement whose states sort
        co-lexicographically. See
        :func:`sofic.generators.wheeler_epsilon.wheeler_presentation` --
        original, uncited work.
        """
        from sofic.generators.wheeler_epsilon import wheeler_presentation

        return wheeler_presentation(self, **kwargs)

    def wheeler_statistical_complexity(self, **kwargs: Any) -> float:
        """``C_W``: state entropy of a Wheeler presentation, in bits.

        Always at least :meth:`statistical_complexity`, with equality exactly
        when the epsilon-machine is already Wheeler. The gap is the memory
        spent making the causal states intervals of the recency order on pasts.
        See :func:`sofic.generators.wheeler_epsilon.wheeler_statistical_complexity`
        -- original, uncited work.
        """
        from sofic.generators.wheeler_epsilon import wheeler_statistical_complexity

        return wheeler_statistical_complexity(self, **kwargs)

    def cryptic_order(self, *, deadline: float | None = None) -> int | float:
        """Cryptic order ``k_chi``: retrodiction depth after synchronization.

        Distinct from :meth:`crypticity` (``χ = C_μ − E``) and from
        :meth:`~sofic.generators.bidirectional_epsilon_machine.BidirectionalEpsilonMachine.bidirectional_crypticity`
        (``χ = C± − E``). See James et al., arXiv:1010.5545. Past ``deadline`` (a
        :func:`time.monotonic` value) it raises :class:`TimeoutError`.
        """
        from sofic.generators.synchronization import cryptic_order_from_graph, graph_from_epsilon_machine

        return cryptic_order_from_graph(graph_from_epsilon_machine(self), deadline=deadline)

    def reset_threshold(self) -> int | float:
        """Reset threshold: shortest synchronizing (reset) word length.

        The complement of :meth:`markov_order` (shortest vs longest start-to-
        singleton path); ``math.inf`` when not exactly synchronizable. See
        James et al., arXiv:1010.5545, and (for the Cerny bound, which applies
        only to complete automata) Volkov (2008).
        """
        from sofic.generators.synchronization import graph_from_epsilon_machine, reset_threshold_from_graph

        return reset_threshold_from_graph(graph_from_epsilon_machine(self))

    def synchronizing_word(self) -> list[Any] | None:
        """Return a shortest synchronizing word, or ``None`` if not exactly synchronizable.

        The list of emitted symbols has length :meth:`reset_threshold`
        (Travers & Crutchfield, arXiv:1008.4182).
        """
        from sofic.generators.synchronization import graph_from_epsilon_machine, shortest_synchronizing_word_from_graph

        return shortest_synchronizing_word_from_graph(graph_from_epsilon_machine(self))

    def synchronizing_words(self, *, max_subsets: int = 100_000) -> dict[Hashable, tuple[Any, ...] | None]:
        """Shortest word to each target, or None :cite:`Wieczynski2026`, Section 3.1.

        Unlike :meth:`synchronizing_word`, this reports every target. Positive
        support only; exceeding ``max_subsets`` raises rather than truncates.
        """
        from sofic.generators.synchronization_diagnostics import synchronizing_words

        return synchronizing_words(self, max_subsets=max_subsets)

    def target_synchronization_radius(self, *, max_subsets: int = 100_000) -> int | float:
        """Maximum shortest target-word length :cite:`Wieczynski2026`, Section 3.1.

        See :func:`~sofic.generators.synchronization_diagnostics.target_synchronization_radius`.
        This is not the reset threshold; nonexact models return infinity.
        """
        from sofic.generators.synchronization_diagnostics import target_synchronization_radius

        return target_synchronization_radius(self, max_subsets=max_subsets)

    def predictive_separation(self, horizon: int, *, max_words: int = 1_000_000) -> PredictiveSeparation:
        """Minimum state-pair future-TV margin :cite:`Wieczynski2026`.

        See :func:`~sofic.generators.synchronization_diagnostics.predictive_separation`.
        """
        from sofic.generators.synchronization_diagnostics import predictive_separation

        return predictive_separation(self, horizon, max_words=max_words)

    def synchronization_error(self, length: int, **kwargs: Any) -> SynchronizationError:
        """Finite-history endpoint classification error :cite:`Wieczynski2026`.

        See :func:`~sofic.generators.synchronization_diagnostics.synchronization_error`
        for enumeration, Monte Carlo, budgets and error-estimate semantics.
        """
        from sofic.generators.synchronization_diagnostics import synchronization_error

        return synchronization_error(self, length, **kwargs)

    def is_exactly_synchronizable(self) -> bool:
        """Return whether the machine is exactly synchronizable (Travers & Crutchfield, arXiv:1008.4182).

        True iff a finite synchronizing word exists (equivalently, the reset
        threshold is finite; ``Pr(SYN) = 1``). Strictly weaker than finite
        Markov order: see :meth:`is_definite`.
        """
        from sofic.generators.synchronization import graph_from_epsilon_machine, is_exactly_synchronizable

        return is_exactly_synchronizable(graph_from_epsilon_machine(self))

    def is_asymptotically_synchronizable(self) -> bool:
        """Return whether the machine is asymptotically synchronizable (``Pr(WSYN) = 1``).

        True for every finite-state ε-machine (Travers & Crutchfield,
        arXiv:1008.4182); theorem-backed rather than computed.
        """
        from sofic.generators.synchronization import (
            graph_from_epsilon_machine,
            is_asymptotically_synchronizable_from_graph,
        )

        return is_asymptotically_synchronizable_from_graph(graph_from_epsilon_machine(self))

    def reverse_is_finite(self) -> bool:
        """Return whether the reverse mixed-state presentation is finite.

        Decided in polynomial time by the twins property rather than by
        enumerating beliefs; see
        :func:`~sofic.generators.reversal.reverse_is_finite`. ``True``
        guarantees that :meth:`from_time_reversed` and
        :meth:`causal_irreversibility` succeed. ``False`` means infinitely many
        reverse beliefs, which may still converge to a finite reverse
        ε-machine; those methods raise
        :class:`~sofic.exceptions.MixedStateExplosionError` only when the
        recurrent part does not close.
        """
        from sofic.generators.reversal import reverse_is_finite

        return reverse_is_finite(self)

    def reverse_epsilon_machine_is_finite(self) -> bool:
        """Return whether the reverse ε-machine has finitely many recurrent causal states.

        Experimental; see
        :func:`~sofic.generators.reversal.reverse_epsilon_machine_is_finite`.
        Unlike :meth:`reverse_is_finite` it ignores transient beliefs, so it is
        ``True`` for alternating biased coins.
        """
        from sofic.generators.reversal import reverse_epsilon_machine_is_finite

        return reverse_epsilon_machine_is_finite(self)

    def is_definite(self) -> bool:
        """Return whether the ε-machine is a definite automaton (finite Markov order).

        Definiteness (Perles-Rabin-Shamir) means the state is fixed by the last
        ``R`` symbols; equivalent to finite Markov order. Synonym of
        :meth:`is_markov`. Implies :meth:`is_exactly_synchronizable`.
        """
        from sofic.generators.synchronization import graph_from_epsilon_machine, is_definite_from_graph

        return is_definite_from_graph(graph_from_epsilon_machine(self))

    @classmethod
    def from_time_reversed(cls, forward: EpsilonMachine) -> EpsilonMachine:
        """Build a reverse ε-machine presentation from ``forward``.

        Raises
        ------
        MixedStateExplosionError
            If the reverse belief set does not close. A finite forward
            ε-machine does not imply a finite reverse one -- the "explosive
            irreversibility" of :cite:`Ellison2011` -- and when the reverse is
            infinite there is no presentation to return.

        Warns
        -----
        RuntimeWarning
            If the belief set closed only because numeric beliefs merge within
            tolerance while
            :func:`~sofic.generators.reversal.reverse_epsilon_machine_is_finite`
            says the reverse machine is infinite; the result is then a finite
            approximation.
        """
        from sofic.exceptions import (
            MixedStateExplosionError,
            StochasticValidationError,
            UnifilarityError,
        )
        from sofic.generators.reversal import time_reverse_stochastic, warn_if_reverse_truncated

        rev_hmm = time_reverse_stochastic(forward)
        try:
            reverse = cls.from_hmm(rev_hmm)
        except MixedStateExplosionError:
            # Row-normalizing would return a non-unifilar machine whose state
            # entropy coincides with the forward C_mu, reporting Delta C_mu = 0
            # for a process whose reverse machine is infinite.
            raise
        except (StochasticValidationError, UnifilarityError):
            return _row_normalized_presentation(rev_hmm)
        warn_if_reverse_truncated(forward)
        return reverse


def _row_normalized_presentation(hmm: MealyHMM) -> EpsilonMachine:
    from sofic.generators.prob import as_prob, simplify_prob
    from sofic.generators.stochastic import normalize_row_weights
    from sofic.graph import ATTR_EMISSION, ATTR_PROB, TransitionGraph

    graph = TransitionGraph()
    for state in hmm.states():
        graph.add_state(state)
    for state in hmm.states():
        outgoing = list(hmm.graph.out_transitions(state))
        merged: dict[tuple[Hashable, Any], Any] = {}
        for transition in outgoing:
            prob = as_prob(transition.data.get(ATTR_PROB, 0.0))
            emission = transition.data.get(ATTR_EMISSION)
            key = (transition.target, emission)
            if key in merged:
                merged[key] = simplify_prob(as_prob(merged[key]) + as_prob(prob))
            else:
                merged[key] = prob
        merged = normalize_row_weights(merged)
        for (target, emission), prob in merged.items():
            attrs = {ATTR_PROB: as_prob(prob)}
            if emission is not None:
                attrs[ATTR_EMISSION] = emission
            graph.add_transition(state, target, **attrs)

    eps = EpsilonMachine(
        graph=graph,
        initial_distribution=dict(hmm.initial_distribution),
        observation_alphabet=hmm.observation_alphabet,
    )
    eps.validate_stochastic()
    return eps
