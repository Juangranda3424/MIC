"""Adapter: read one Pascal VOC xml (one image) into a ``LabelDocument``; find the xml of a folder.

Only ``size`` (width, height) and each ``object`` (``name``, ``bndbox``
xmin/ymin/xmax/ymax) are used. The document holds a single image with id 0;
box annotation ids are the object positions in the file (``"0"``, ``"1"``,
...). Files that declare a DOCTYPE are refused, so no entity is ever expanded.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from ..domain.labels import LabelBox, LabelDocument, LabelImage

VOC_SUFFIX = ".xml"


def read_voc(path: Path) -> LabelDocument | None:
    """Return the parsed VOC file at ``path``, or None when it does not exist.

    Raises:
        ValueError: Not well-formed xml, a DOCTYPE, or an invalid structure
            (no ``annotation`` root or ``size``, a size that is not a positive
            integer, an object without ``name`` or a ``bndbox`` value, a
            non-finite coordinate, ``xmax < xmin`` or ``ymax < ymin``); the
            message names the file.
        OSError: The file exists but cannot be read.
    """
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
        if "<!DOCTYPE" in text.upper():
            raise ValueError("DOCTYPE not allowed")
        root = ET.fromstring(text)
        return _parse(root)
    except ET.ParseError as exc:
        raise ValueError(f"{path}: not well-formed xml ({exc})") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: invalid VOC file ({exc})") from exc


def find_voc_files(folder: Path, file_regex: str) -> dict[tuple[str, int], Path]:
    """Return ``(segment, frame number) → xml path`` for the xml files of ``folder``.

    A file counts when its lowercase suffix is ``.xml`` and its stem fully
    matches ``file_regex`` (groups ``segment`` and ``frame``, as in the
    profile's ``frames.file_regex``). A missing folder gives an empty map.
    """
    if not folder.is_dir():
        return {}
    pattern = re.compile(file_regex)
    found = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() != VOC_SUFFIX:
            continue
        match = pattern.fullmatch(path.stem)
        if match is not None:
            found[(match["segment"], int(match["frame"]))] = path
    return found


def _parse(root: ET.Element) -> LabelDocument:
    if root.tag != "annotation":
        raise ValueError(f"root element is {root.tag!r}, not 'annotation'")
    size = root.find("size")
    if size is None:
        raise ValueError("missing size")
    width, height = _positive_int(size, "width"), _positive_int(size, "height")
    image = LabelImage(image_id=0, width=width, height=height)
    for position, obj in enumerate(root.findall("object")):
        name = (obj.findtext("name") or "").strip()
        if not name:
            raise ValueError(f"object {position} has no name")
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"object {position} has no bndbox")
        x0, y0, x1, y1 = (_coordinate(box, key, position)
                          for key in ("xmin", "ymin", "xmax", "ymax"))
        if x1 < x0 or y1 < y0:
            raise ValueError(f"object {position} has xmax < xmin or ymax < ymin")
        image.boxes.append(LabelBox(annotation_id=str(position), class_name=name,
                                    x=x0, y=y0, width=x1 - x0, height=y1 - y0))
    return LabelDocument(images={0: image})


def _positive_int(size: ET.Element, key: str) -> int:
    text = (size.findtext(key) or "").strip()
    if not text.isdigit() or int(text) <= 0:
        raise ValueError(f"size {key} {text!r} is not a positive integer")
    return int(text)


def _coordinate(box: ET.Element, key: str, position: int) -> float:
    text = (box.findtext(key) or "").strip()
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"object {position} {key} {text!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"object {position} {key} {text!r} is not finite")
    return value
