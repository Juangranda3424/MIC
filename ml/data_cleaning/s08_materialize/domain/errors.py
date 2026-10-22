"""Domain errors of the materialize stage."""


class MaterializeError(ValueError):
    """Invalid config, inputs or label geometry for materialization."""
