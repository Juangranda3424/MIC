"""Domain: the error raised when a split rule is violated."""


class SplitError(ValueError):
    """A split check failed; the run must stop with a non-zero exit code."""
