"""Domain errors of the detector recall stage."""


class RecallError(ValueError):
    """An invalid recall input or parameter (the CLI maps it to exit code 2)."""
