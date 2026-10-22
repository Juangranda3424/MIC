"""Domain: the manifest row model and its fixed column order."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from .criteria import round_or_blank


@dataclass
class VideoRecord:
    """One registered video, i.e. one manifest.csv row.

    ``category`` is the unified category (blank when unknown) and
    ``source_category`` the raw label it was mapped from. ``take_id`` is blank
    when the profile's name regex has no ``take`` group.
    Probe fields hold ``""`` when ffprobe failed or reported nothing.
    License/consent is not a column: it is stated only in the final dataset card.
    """

    video_id: str
    category: str
    source_category: str
    rel_path: str
    sha256: str
    camera_id: str
    location_id: str
    subject_id: str
    take_id: str
    source: str
    environment: str
    has_label_json: str
    duplicate_of: str = ""
    fps: float | str = ""
    width: int | str = ""
    height: int | str = ""
    duration_s: float | str = ""
    codec: str = ""
    status: str = ""
    exclusion_reason: str = ""

    def apply_probe(self, probed: dict | None) -> None:
        """Copy probe results into the record (fps/duration rounded to 3 decimals).

        Args:
            probed: Probe result dict, or None/empty when probing failed.
        """
        probed = probed or {}
        self.fps = round_or_blank(probed.get("fps"))
        self.width = probed.get("width") if probed.get("width") is not None else ""
        self.height = probed.get("height") if probed.get("height") is not None else ""
        self.duration_s = round_or_blank(probed.get("duration_s"))
        self.codec = probed.get("codec") or ""

    def to_row(self) -> dict:
        """Return the record as a dict whose keys follow ``COLUMNS`` order."""
        return asdict(self)


COLUMNS = [f.name for f in fields(VideoRecord)]
