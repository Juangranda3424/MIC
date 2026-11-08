"""Domain: the error raised when proposals or CVAT exports break the review exchange rules."""


class ReviewError(Exception):
    """An input breaks an export / import rule; the run exits 2 and writes nothing."""
