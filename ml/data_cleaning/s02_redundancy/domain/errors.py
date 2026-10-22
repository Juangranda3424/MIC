"""Domain: the error raised when a redundancy rule or config is invalid."""


class RedundancyError(ValueError):
    """A redundancy check failed; the run must stop with a non-zero exit code."""
