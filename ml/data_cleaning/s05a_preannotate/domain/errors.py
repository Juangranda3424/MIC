"""Domain: the error raised when pre-annotation cannot run or a detector misbehaves."""


class PreannotateError(Exception):
    """Detector setup failed or a detection breaks the object list; the run exits 2."""
