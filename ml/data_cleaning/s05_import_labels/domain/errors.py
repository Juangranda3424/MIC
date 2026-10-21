"""Domain: the error raised when labels cannot be imported from the given inputs."""


class ImportLabelsError(ValueError):
    """Inputs or settings make the import impossible; the run stops with exit code 2."""
