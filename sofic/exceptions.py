"""Exceptions raised by sofic."""


class SoficError(Exception):
    """Base class for sofic errors."""


class SoficValidationError(SoficError):
    """Raised when a model fails structural or semantic validation."""


class NonDeterministicError(SoficValidationError):
    """Raised when a DFA determinism invariant is violated."""


class StochasticValidationError(SoficValidationError):
    """Raised when probability masses are invalid."""


class MixedStateExplosionError(StochasticValidationError):
    """Raised when the mixed-state presentation does not close within ``max_states``.

    This is distinct from a malformed model: the belief set may be genuinely
    infinite. A process can have a finite forward ε-machine and infinitely many
    retrodictive causal states, in which case the reverse mixed-state
    presentation never closes no matter how large the cap. This is the
    "explosive irreversibility" of :cite:`Ellison2011`; see
    :cite:`Crutchfield2009` for :math:`\\Delta C_\\mu`.
    """


class MixedStateDeadlineError(MixedStateExplosionError):
    """Raised when a mixed-state presentation, or an ε-machine or bidirectional machine built from one, reaches
    its ``deadline`` before it is finished.

    Callers that handle :class:`MixedStateExplosionError` treat it as an explosion: the construction did
    not finish within the time it was given.
    """


class UnifilarityError(SoficValidationError):
    """Raised when a unifilarity invariant is violated."""


class QuasiStochasticValidationError(SoficValidationError):
    """Raised when quasi-stochastic invariants are violated."""


class LumpabilityError(SoficValidationError):
    """Raised when a partition is not strongly lumpable for a model."""


class SemigroupTooLargeError(SoficError):
    """Raised when a transformation semigroup or cascade exceeds its size cap.

    A semigroup on ``n`` states can have up to ``n**n`` elements, so the caps
    are a guard against accidental exponential blow-up, not a sign that the
    input is malformed.
    """


class InfiniteTransductionError(SoficError):
    """Raised when a finite input has infinitely many transducer outputs."""


class NonWellMatchedLanguageError(SoficValidationError):
    """Raised when a construction defined for well-matched languages meets a pending call or return."""


class RegexSyntaxError(SoficError, ValueError):
    """Raised when a regular expression cannot be parsed."""

    def __init__(self, message: str, text: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in {text!r}")
        self.text = text
        self.position = position
