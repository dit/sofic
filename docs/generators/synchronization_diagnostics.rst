Quantitative synchronization diagnostics
========================================

These diagnostics implement the target synchronization radius and predictive
separation of :cite:`Wieczynski2026`, §3.1, and the stationary endpoint-state
classification error and bound of Definition 22 and Lemma 24 of the same paper.
The input must be a numeric, irreducible, positive-support unifilar
``MealyHMM`` (including ``EpsilonMachine``). Periodic chains are allowed.
The stationary distribution is solved independently of the model's initial
law; the model is not modified. Predictive minimality is not assumed or proven.

``synchronizing_words`` gives a shortest word for each target, or ``None``
when no such word exists; ``target_synchronization_radius`` is the maximum
length, or infinity if any target is unreachable. Only positive-probability
edges count. The subset search can be exponential in the number of states;
``max_subsets`` bounds discovered subsets and exceeding it raises ``ValueError``
instead of returning an inconclusive result as infinity.

``predictive_separation`` gives the minimum total variation distance between
state-conditioned future-word laws and a minimizing state pair. The profile
contains results from horizon zero through the requested maximum. A zero margin
at a short horizon does **not** imply the presentation is nonminimal. For one
state the vacuous margin is one and the pair is ``None``. Support is tracked
independently of floating-point word masses: when two laws have overlapping
support but their computed TV rounds to one, their distance is capped at the
largest float below one. This avoids a spurious zero Lemma 24 bound in that
case but does not make margins rigorously certified lower bounds.

``synchronization_error`` is the expected minimum probability of classifying
the *endpoint* state incorrectly from the observed word. It is not conditional
Shannon entropy. Enumeration sums unnormalized endpoint masses without a rare
word cutoff. It and predictive separation can take exponential time;
``max_words`` bounds supported prefix nodes (including the empty prefix), not
just leaves, and raises ``ValueError`` on exhaustion. Profile budgets apply
independently at each horizon; one-state separation needs no word enumeration.
The caps and other integer parameters reject booleans. Floating-point underflow
and rounding can affect even enumerated results, including rare words.

The ``monte_carlo`` method draws independent stationary words and uses scaled
posteriors. Pass a seed or NumPy generator as ``rng`` for reproducibility. Its
sample standard error (sample standard deviation divided by the square root of
``n_samples``; ``None`` for one sample) describes sampling variability, not a
confidence guarantee. Enumeration reports ``n_samples=None`` and
``standard_error=None``. ``max_words`` is validated for Monte Carlo but does
not limit its work; ``n_samples`` must be positive for either method.

``synchronization_error_bound`` evaluates the Lemma 24 bound capped at one;
its interpretation depends on the paper's hypotheses, including a valid
lower bound on predictive separation. Numerical separation values and
stationary solutions here are estimates, not rigorously rounded certificates.

Example
-------

The even process distinguishes the target radius from the ordinary reset
threshold. Alternating biased coins show why the classification-error diagnostic
is also useful without an exact synchronizing word::

    from sofic.examples import alternating_biased_coins, even_process
    from sofic.generators import (
        predictive_separation,
        synchronization_error,
        synchronization_error_bound,
        synchronizing_words,
        target_synchronization_radius,
    )

    even = even_process(0.5)
    witnesses = synchronizing_words(even)
    radius = target_synchronization_radius(even)  # 2, while reset threshold is 1

    coins = alternating_biased_coins(0.8, 0.2)
    separation = predictive_separation(coins, 1)  # margin approximately 0.6
    error = synchronization_error(coins, 10)  # approximately 0.01958144
    bound = synchronization_error_bound(2, 10, separation=separation.margin, horizon=1)
    sampled = synchronization_error(coins, 10, method="monte_carlo", n_samples=10000, rng=0)

These numerical calculations do not certify that a supplied lower bound on
separation satisfies the paper's hypotheses.

.. automodule:: sofic.generators.synchronization_diagnostics
   :members: PredictiveSeparation, SynchronizationError, synchronizing_words, target_synchronization_radius, predictive_separation, predictive_separation_profile, synchronization_error, synchronization_error_bound
