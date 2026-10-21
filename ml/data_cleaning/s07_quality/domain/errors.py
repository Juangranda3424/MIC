"""Domain errors of the quality stage."""


class QualityError(ValueError):
    """An invalid quality config or input (the CLI maps it to exit code 2)."""
