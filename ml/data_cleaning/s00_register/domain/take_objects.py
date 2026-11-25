"""Domain: the non-dangerous object declared for each own ``ONP`` take.

The declared objects come from a take table (the filled
``recording_plan/shot_list.csv``: ``take_id`` -> ``object_used``). Every video
of an ``objeto_no_peligroso`` take must declare one object of the list
(``common/onp_objects.py``); a video of any other category must declare none.
Takes of the table without a registered video are ignored (not recorded).
"""

from __future__ import annotations

from ...common.onp_objects import ONP_OBJECTS

ONP_CATEGORY = "objeto_no_peligroso"
ONP_OBJECT_COLUMN = "onp_object"
TAKE_OBJECT_COLUMNS = ["take_id", "object_used"]
"""Columns read from the take table; any other column is ignored."""


def parse_take_objects(rows: list[dict], source: str) -> tuple[dict[str, str], list[str]]:
    """Return ``{take_id: object}`` for the rows with an object, and the errors.

    Errors: a take listed twice, an ``object_used`` that is not an object of
    the list. ``source`` names the table in the messages.
    """
    keys = {obj.key for obj in ONP_OBJECTS}
    objects: dict[str, str] = {}
    seen: set[str] = set()
    errors: list[str] = []
    for row in rows:
        take, used = row["take_id"].strip(), row["object_used"].strip()
        if take in seen:
            errors.append(f"{source}: take {take} is listed more than once")
            continue
        seen.add(take)
        if not used:
            continue
        if used not in keys:
            errors.append(f"{source}: take {take}: object_used '{used}' is not an object of "
                          "the list (common/onp_objects.py)")
            continue
        objects[take] = used
    return objects, errors


def assign_onp_objects(rows: list[dict], objects: dict[str, str], source: str) -> list[str]:
    """Set ``onp_object`` on every manifest row; return the errors.

    Errors: a non-ONP video whose take declares an object, an ONP video whose
    take (or blank take id) declares none.
    """
    errors: list[str] = []
    for row in rows:
        take = row["take_id"]
        declared = objects.get(take, "") if take else ""
        if row["category"] == ONP_CATEGORY:
            if not declared:
                errors.append(f"video {row['video_id']}: ONP take {take or '(no take id)'} "
                              f"has no object_used in {source}")
        elif declared:
            errors.append(f"video {row['video_id']}: take {take} declares object '{declared}' "
                          f"but its category is {row['category'] or '(blank)'}, not "
                          f"{ONP_CATEGORY}")
            declared = ""
        row[ONP_OBJECT_COLUMN] = declared
    return errors
