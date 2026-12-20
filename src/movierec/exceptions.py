"""Custom exceptions with actionable messages."""


class MovieRecError(Exception):
    """Base class for all project errors."""


class DataValidationError(MovieRecError):
    """Raised when the raw data does not match the expected schema."""


class ArtifactNotFoundError(MovieRecError):
    """Raised when the model has not been trained yet."""


class MovieNotFoundError(MovieRecError):
    """Raised when a requested title is not in the catalog."""
