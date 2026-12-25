.. py:module:: sofic.inference.reconstruction_stability

*********************************
Conditional reconstruction bounds
*********************************

:func:`reconstruction_stability` implements the inverse-stability inequalities
of Wieczyński :cite:`Wieczynski2026`, not a new learner. It compares two
**supplied** irreducible, numeric, unifilar Mealy models in their stationary
laws. The models' initial distributions are ignored, and periodic hidden
chains are allowed. Predictive distinctness is checked through a finite-future
TV margin; a zero margin at the requested horizon is inconclusive, not a proof
that two states are equivalent.

.. warning::

   Every report has ``rigorous=False``. These are float64 evaluations of
   analytic inequalities, not interval-verified certificates, bootstrap
   confidence levels, or guarantees about an unknown data-generating source.
   In particular, good fit and repeated recovery of one topology from
   resampled data do not establish the regularity bounds needed here.

Exact synchronization
=====================

For a common regular class, let K bound the state count, A bound the length of
shortest synchronizing words to **each target**, D be the predictive horizon,
xi the minimum positive emission probability, pi_min the minimum stationary
state probability, and gamma the minimum pairwise length-D predictive TV.
Theorem 18 recovers the labeled graph when the length-N block TV is below tau:

.. math::

   N = 2A+D+1, \qquad
   \tau = \frac{\pi_{\min}\xi^{2A+1}\gamma}{1+\xi}.

Once the graphs match, Theorem 17 bounds the stationary-edge metric from
:doc:`machine_distance` using the shorter length-(A+1) block TV times

.. math:: C = \frac{1}{2\pi_{\min}\xi^{A+1}}.

.. code-block:: python

   from sofic.examples import golden_mean
   from sofic.inference import reconstruction_stability

   source = golden_mean(0.5)
   candidate = golden_mean(0.500001)
   report = reconstruction_stability(source, candidate)
   assert report.graph_recovered       # conditional, not a numerical certificate
   assert report.graph_horizon == 4
   assert report.edge_horizon == 2
   assert report.edge_error_bound < 1e-5
   assert not report.rigorous

By default :class:`RecoveryMargins` are measured from the pair, and the
conclusion describes this pair. To prescribe a class, supply ``margins=``;
the stated floors, horizon and radius are checked against both models
numerically. Do not estimate them from one fitted model and assume they also
hold for an unknown source. Contradictory supplied margins raise ``ValueError``.
The class's D overrides ``separation_horizon``. Choose a larger D if distinct
states have the same one-step predictions.

``mode="known_graph"`` checks predictive distinctness at successive horizons
through ``max(1, n_states - 1)`` for each model, stopping once it is established,
then checks isomorphism of the
positive-support symbol-labeled graphs and applies Theorem 17. No prescribed
uniform gamma margin is required, but the generator ε-machine minimality
precondition still is. These checks use float64 and the word-prefix budget;
a zero computed margin makes minimality inconclusive, not disproven, because
rounding or underflow may hide distinctions.
The graph check ignores state names and edge probabilities but not symbol
labels. Its
failure gives an inconclusive report, not an application of the known-graph
bound to different topologies. All exact modes require a finite target radius;
nonexact models should use the next mode.

Beyond exact synchronization
============================

``mode="asymptotic"`` requires ``history_length=L`` and uses Proposition 27
and Theorem 28 :cite:`Wieczynski2026`. Put

.. math::

   h = \frac{2u_P(L)+2u_Q(L)+3\varepsilon}{\pi_{\min}}, \qquad
   \theta_G = \frac{\gamma\xi}{1+\xi}, \qquad
   \theta_E = \min\left\{\theta_G,\frac{\xi}{16(L+2K-1)}\right\}.

Here epsilon is the length-(L+D+1) block TV. Graph matching needs h < theta_G,
whereas the edge bound needs the **stronger** h < theta_E. After it holds,
length-(L+1) block TV controls the edge error with constant

.. math::

   C = \left(1+\frac{K-1}{2\xi}\right)\frac{8}{3\pi_{\min}}.

Reports keep the graph and numerical thresholds separate. If an inequality
fails, the report is inconclusive; it does not imply different graphs. The
uncertainty terms default to the exponential upper bound from Lemma 24 (see
:doc:`../generators/synchronization_diagnostics`); ``uncertainty_method="enumerate"``
uses finite-word sums instead. Monte Carlo point estimates are deliberately
not accepted as upper bounds in recovery reports.

For nonexact sources such as ``alternating_biased_coins``, these bounds can be
informative even though no finite word identifies the state with certainty.
They still do not make CSSR consistent on nonexact models or provide an
efficient algorithm for minimizing block discrepancy over all topologies.
The paper leaves computationally practical reconstruction, data-driven class
selection and finite-sample/PAC bounds open.

Resource limits and externally bounded discrepancies
====================================================

Word enumeration is exponential in horizon. ``max_words`` bounds visited
prefixes per comparison; ``max_subsets`` bounds the target-word search.
Budget exhaustion raises instead of returning a partial result as an exact
bound. A callable ``block_tv_upper_bound(n)`` can replace enumeration. For
example, reuse :func:`sofic.generators.word_bound.word_bound`:

.. code-block:: python

   from sofic.generators.word_bound import word_bound

   # Work on copies: WordBound uses the models' specified initial laws.
   p, q = source.copy(), candidate.copy()
   for model in (p, q):
       model.initial_distribution = dict(zip(
           model.reindex().states, model.stationary_distribution(), strict=True
       ))
   bound = word_bound(p, q)
   report = reconstruction_stability(
       p, q, block_tv_upper_bound=lambda n: bound(n) / 2
   )

``WordBound`` controls L1 deviation, **twice TV**, for the supplied matrices and
starts. This adapter assumes its inputs have the correct stationary starts;
the callback contract is not automatically verified. Exact constants in
``WordBound`` do not certify numerical stationarity or lower bounds on the
regularity margins. The resulting recovery report is still non-rigorous.
Upper bounds above 1 are clipped to 1. The shorter-horizon TV may also use the
longer-horizon upper bound by marginalization.

API
===

.. autofunction:: reconstruction_stability

.. autoclass:: RecoveryMargins
   :members:

.. autoclass:: RecoveryReport
   :members:
