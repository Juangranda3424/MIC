"""Domain: the error raised when an extract rule or config is invalid."""


class ExtractError(ValueError):
    """An extract check failed; the run must stop with a non-zero exit code."""
