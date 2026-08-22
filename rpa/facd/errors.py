"""FACD-specific exception hierarchy."""


class FACDError(RuntimeError):
    """Base class for failures in the FACD pipeline."""


class FACDConfigurationError(FACDError, ValueError):
    """Raised when a component or decoder configuration is invalid."""


class FACDClassifierError(FACDError):
    """Raised when the morality classifier cannot produce valid decisions."""


class FACDProfileError(FACDError):
    """Raised when a profile cannot satisfy FACD's filtering invariants."""


class FACDDecoderError(FACDError):
    """Raised when dual-branch contrastive decoding cannot continue."""
