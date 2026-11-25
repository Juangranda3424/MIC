"""Domain errors of the ONP inventory stage."""


class InventoryError(ValueError):
    """An invalid inventory input or minimum (the CLI maps it to exit code 2)."""
