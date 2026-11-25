"""Cross-check the object declared for each own ``ONP`` take against its reviewed boxes.

The manifest of ``s00_register --take-objects`` holds ``onp_object``, the
object declared for the video's take. A take is flagged when its video has
no reviewed ``onp_review`` box of that object: either the object was missed
in the CVAT review, the wrong object was declared, or the video is not
reviewed yet (``reviewed_frames`` tells them apart). Rows without
``onp_object`` (other categories) and excluded videos (never extracted) are
not checked.
"""

from __future__ import annotations

from ...common.onp_objects import ONP_OBJECTS
from .errors import InventoryError
from .inventory import NOT_REVIEWED, ONP_SOURCE, DatasetLabels

TAKE_CHECK_COLUMNS = ["dataset", "video_id", "take_id", "object", "reviewed_frames",
                      "instances"]
MANIFEST_COLUMNS = ["video_id", "take_id", "status", "onp_object"]
EXCLUDED = "excluded"


def check_takes(dataset: DatasetLabels, manifest_rows: list[dict]) -> tuple[int, list[dict]]:
    """Return how many takes were checked and the rows (TAKE_CHECK_COLUMNS) of those flagged.

    Raises:
        InventoryError: An ``onp_object`` that is not an object of the list.
    """
    keys = {obj.key for obj in ONP_OBJECTS}
    checked, flagged = 0, []
    for row in manifest_rows:
        video, declared = row["video_id"], row["onp_object"]
        if not declared or row["status"] == EXCLUDED:
            continue
        if declared not in keys:
            raise InventoryError(f"{dataset.name} manifest video {video}: onp_object "
                                 f"'{declared}' is not an object of the list "
                                 "(common/onp_objects.py)")
        checked += 1
        instances = sum(1 for box in dataset.box_rows
                        if box["video_id"] == video and box["box_source"] == ONP_SOURCE
                        and box["original_class"] == declared)
        if instances:
            continue
        reviewed = sum(1 for frame in dataset.frame_rows
                       if frame["video_id"] == video and frame["label_state"] not in NOT_REVIEWED)
        flagged.append({"dataset": dataset.name, "video_id": video, "take_id": row["take_id"],
                        "object": declared, "reviewed_frames": reviewed, "instances": 0})
    return checked, flagged
