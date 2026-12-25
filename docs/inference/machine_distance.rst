Stationary edge distance
========================

The stationary edge distribution assigns ``pi[s] * T_x[s,t]`` to each
``(s, x, t)``. The distance is half the L1 distance between these distributions,
minimized over simultaneous source and target state relabelings
:cite:`Wieczynski2026`, §2.3, equation (5). Symbols are aligned by equality,
not relabeled. The smaller state space is padded with zero-mass states.

This is an exhaustive small-model calculation: it searches all ``max(n,m)!``
permutations, including those that do not preserve topology. A positive integer
``max_permutations`` bounds that cost; exceeding it raises an error rather than
returning a partial minimum. Ties choose the first permutation in the input
reindex order. The result reports matched and unmatched actual labels.

Inputs must be nonempty numeric stochastic unifilar Mealy HMMs with irreducible
positive support. Periodic models are allowed and initial distributions are
ignored. This compares presentations, not automatically processes: the paper's
process interpretation requires minimal epsilon machines, which are not checked.
Float64 arithmetic and harmless clipping to [0, 1] do not provide a rigorous
numerical certificate.

.. code-block:: python

   from sofic.examples import golden_mean
   from sofic.inference.machine_distance import stationary_edge_distance

   result = stationary_edge_distance(golden_mean(0.5), golden_mean(1 / 3))
   result.value  # approximately 2/15

API
---

.. automodule:: sofic.inference.machine_distance

.. autofunction:: sofic.inference.machine_distance.stationary_edge_distribution

.. autofunction:: sofic.inference.machine_distance.stationary_edge_distance

.. autoclass:: sofic.inference.machine_distance.StationaryEdgeDistance
