.. wheeler.rst
.. py:module:: sofic.automata.wheeler

********************************
Co-lexicographic (Wheeler) order
********************************

A labeled graph is *Wheeler* when its states admit a total order in which the
states with no incoming edges come first and, for edges ``(u, v)`` labeled
``a`` and ``(u', v')`` labeled ``a'``,

* ``a < a'`` implies ``v < v'``, and
* ``a == a'`` and ``u < u'`` imply ``v <= v'``

:cite:`Gagie2017`. Equivalently, the words reaching each state form an
interval of the co-lexicographically sorted prefixes of the language
:cite:`Alanko2020`. Co-lex order compares words from the last symbol backwards,
so a Wheeler presentation is one whose states partition history space into
*bands of recency* rather than arbitrary sets.

Wheeler orders are the width-one case of the co-lexicographic partial orders of
:cite:`CotumaccioPrezza2021`. :func:`colex_width` measures how far a machine is
from being Wheeler; the width bounds the cost of indexing it, storing it, and
determinizing it.

Presentations versus languages
==============================

:func:`is_wheeler` asks whether *this presentation* is Wheeler. For a
deterministic presentation that is a sorting question, answerable in polynomial
time; for a general labeled graph, recognizing Wheelerness is NP-complete
:cite:`GibneyThankachan2019`. Whether the *language* is Wheeler — whether any
equivalent automaton is — is harder still: ``O(mn)`` for a DFA
:cite:`Becker2023`, improving the first polynomial algorithm
:cite:`Alanko2021`, and PSPACE-complete for an NFA :cite:`DAgostino2023`.
:func:`~sofic.shifts.wheeler.wheeler_cover` and
:func:`~sofic.generators.wheeler_epsilon.wheeler_presentation` search over
presentations for the process-level question.

Wheeler is not a restatement of finite memory. The golden mean process is
Wheeler; so is
:func:`~sofic.examples.epsilon_machines.wheeler_infinite_order_process`, whose
Markov order is infinite. Conversely the even process is not Wheeler in any
presentation, because Wheeler languages are star-free
:cite:`ShyrThierrin1974` :cite:`Alanko2021` and the even process counts
``1``\ s modulo two.

.. ipython::

   In [1]: from sofic.examples import golden_mean, even_process, wheeler_infinite_order_process

   In [2]: golden_mean().wheeler_order().states

   In [3]: even_process().is_wheeler(), even_process().colex_width()

   In [4]: machine = wheeler_infinite_order_process(); machine.is_wheeler(), machine.markov_order()

Every graph-backed model inherits :meth:`~sofic.base.StateMachine.is_wheeler`,
:meth:`~sofic.base.StateMachine.wheeler_order`, and
:meth:`~sofic.base.StateMachine.colex_width`, so automata, shifts, and
ε-machines all answer the same questions.

What the order buys
===================

* A canonical state numbering, hence canonical transition matrices and
  ``O(m)`` equality by comparing Burrows-Wheeler strings
  (:func:`wheeler_canonical_form`, :func:`wheeler_isomorphic`).
* Path coherence: the states reachable from an interval on a given symbol are
  again an interval. :func:`~sofic.generators.synchronization.power_automaton`
  uses this to replace ``2^n`` subsets with ``n(n+1)/2`` intervals, which makes
  the Markov order, cryptic order, and reset threshold polynomial.
* Determinization to at most ``2n - 1 - |Sigma|`` states
  (:func:`determinize_wheeler`) and a unique minimal WDFA (:func:`minimize_wheeler`),
  both of which fail for general automata.
* A succinct index — see below.

Order
=====

.. autoclass:: WheelerOrder
   :members: validate
.. autoclass:: LabeledGraph
.. autoexception:: WheelerError

.. autofunction:: labeled_graph
.. autofunction:: wheeler_order
.. autofunction:: wheeler_order_of_graph
.. autofunction:: is_wheeler
.. autofunction:: is_input_consistent
.. autofunction:: check_wheeler_axioms

Width
=====

.. autofunction:: colex_width
.. autofunction:: maximum_colex_relation
.. autofunction:: maximum_colex_relation_of_graph

Canonical forms and minimization
================================

.. autofunction:: minimize_wheeler
.. autofunction:: determinize_wheeler
.. autofunction:: wheeler_canonical_form
.. autofunction:: wheeler_isomorphic
.. autofunction:: wheeler_state_index

Constructing a minimum Wheeler DFA from a DFA
=============================================

.. py:currentmodule:: sofic.automata.wheeler_construction

:func:`minimum_wheeler_dfa` accepts an ordinary DFA, not necessarily a Wheeler
presentation, and constructs the minimum partial Wheeler DFA of its language
using the state-copying construction of :cite:`Becker2026Wheeler`. Minimum is
among partial Wheeler DFAs with a unique initial state that is a **source**
(no incoming edges), following that paper. The existing graph-level Wheeler
predicate does not require an initial source. For example, a single accepting
unary self-loop is Wheeler under the graph predicate, but this constructor
returns two states: an accepting source and an accepting loop state. It trims
unreachable and dead states and minimizes the input before constructing the
ordered spanning tree and inserting the remaining transitions. The original
DFA is not modified.

This is different from :func:`~sofic.automata.wheeler.minimize_wheeler`, which
requires an already Wheeler DFA. It also differs from the bounded higher-block
search used for symbolic shifts: the new constructor uses finite-word language
semantics with a distinguished initial state.

.. code-block:: python

   from sofic.automata import minimum_wheeler_dfa

   # dfa may be a non-Wheeler presentation of a Wheeler language.
   wd = minimum_wheeler_dfa(dfa, max_states=5_000, max_steps=100_000)

The implementation follows the paper's construction but uses explicit lists,
scans and transition dictionaries, not its dynamic indexing data structures.
It does **not** claim the paper's output-sensitive time bound. Output size can
be exponential, and a non-Wheeler language can make the construction continue
indefinitely. Input, intermediate-size and iteration budgets therefore raise
:class:`WheelerConstructionLimitError`; this means **undecided**, not that the
language is non-Wheeler. No complete language-level Wheeler recognizer is
provided by this constructor.

.. autofunction:: minimum_wheeler_dfa
.. autoexception:: WheelerConstructionLimitError

Wheeler bisimulation quotients
==============================

.. py:currentmodule:: sofic.automata.wheeler_bisimulation

:func:`wheeler_bisimulation` computes the maximum convex forward-bisimulation
partition for a fixed Wheeler order, and :func:`minimize_wheeler_bisimulation`
builds its quotient :cite:`Cotumaccio2026Bisimulations`. Finality is preserved;
within a block, transitions on every label reach the same set of quotient
blocks. Blocks must be intervals of the supplied order. This is **not** a
smallest language-equivalent NFA search.

.. important::

   The cited paper uses a broader Wheeler convention than the existing
   :mod:`sofic.automata.wheeler` graph routines: its edge axioms compare
   **distinct targets**, allowing multiple incoming labels at one state.
   It also permits merging the initial state with other states. Consequently,
   the quotient can fail the existing :func:`~sofic.automata.wheeler.is_wheeler`
   check while satisfying the paper's axioms. These routines deliberately
   preserve that distinction rather than silently changing existing APIs.

An explicit ``order=`` avoids searching for an order. On trimmed single-start
inputs, the partition uses the paper's boundary-propagation algorithm; other
inputs use stable convex refinement. Order validation currently costs
quadratic time in the number of edges, so the complete API does not claim a
linear-time bound. Different orders can produce different quotients. The paper
assumes one least initial state;
multiple or absent initial states are supported as a language-preserving
extension, not as an application of that single-start theorem. See the
function documentation for validation costs and order-search limits.

.. autofunction:: wheeler_bisimulation
.. autofunction:: minimize_wheeler_bisimulation

Burrows-Wheeler index
=====================

.. py:currentmodule:: sofic.automata.wheeler_index

:class:`WheelerIndex` stores a Wheeler machine as the out-degree, in-degree,
and label arrays of :cite:`Gagie2017`. Because the Wheeler axioms make the
edges sorted by ``(label, source)`` coincide with the edges sorted by target,
following a symbol maps one node interval onto another — FM-index backward
search, generalized to labeled graphs. Rank is served by binary search over
per-symbol position arrays, which costs a logarithmic factor but adds no
dependency beyond numpy.

A shift presents its factor language with every state both initial and
accepting, the case :cite:`Gagie2017` Theorem 6 covers explicitly, so the same
index answers membership and enumeration queries for shifts.

.. ipython::

   In [1]: from sofic.examples import golden_mean

   In [2]: from sofic.automata.wheeler_index import WheelerIndex

   In [3]: index = WheelerIndex.from_model(golden_mean()); index.bits()

   In [4]: index.contains(("0", "1", "0")), index.contains(("1", "1"))

   In [5]: list(index.words_of_length(3))

   In [6]: index.unrank_word(index.rank_word(("0", "1", "0")), 3)

Words are listed in co-lexicographic order, so :meth:`WheelerIndex.rank_word`
and :meth:`WheelerIndex.unrank_word` invert one another and
:meth:`WheelerIndex.sample_word` draws uniformly from the words of a length
without enumerating them.

.. autoclass:: WheelerIndex
   :members: from_model, bits, step, forward_search, contains, count_states,
             states_reached, count_words, words_of_length, rank_word,
             unrank_word, sample_word

.. autofunction:: wheeler_index
