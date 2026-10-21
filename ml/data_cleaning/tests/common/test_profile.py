"""Tests for dataset profiles: strict validation, round trip and loading."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.common.profile import PROFILES_DIR, DatasetProfile, load_profile


def valid_dict() -> dict:
    """Return a minimal valid profile as a plain dict."""
    return {
        "name": "demo",
        "description": "Demo dataset.",
        "source": "public",
        "video_extensions": [".mp4", ".avi"],
        "video_id_rule": {"generic_file_stem": "video"},
        "name_regex": r"^X_(?P<camera>C\d+)_(?P<location>P\d+)_(?P<subject>V\d+)(?:_(?P<take>T\d+))?$",
        "category_map": {"Gun": "arma_de_fuego", "None": "sin_objeto"},
        "category_resolution": ["folder", "name_prefix"],
        "category_case_sensitive": True,
        "labels": {"format": "coco", "file_name": "label.json", "location": "beside_video",
                   "frame_id_offset": 1, "coordinate_space": "declared_image_size"},
        "acceptance": {"min_width": 640, "min_height": 480, "min_fps": 15},
    }


def with_change(path: tuple, value) -> dict:
    """Return ``valid_dict()`` with the value at ``path`` replaced (or deleted when value is ...)."""
    data = copy.deepcopy(valid_dict())
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is ...:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


class FromDictTest(unittest.TestCase):
    def assertInvalid(self, data: dict, fragment: str):
        with self.assertRaises(ValueError) as ctx:
            DatasetProfile.from_dict(data)
        self.assertIn(fragment, str(ctx.exception))

    def test_valid_profile_round_trips(self):
        profile = DatasetProfile.from_dict(valid_dict())
        self.assertEqual(profile.name, "demo")
        self.assertEqual(profile.video_extensions, (".mp4", ".avi"))
        self.assertEqual(profile.category_resolution, ("folder", "name_prefix"))
        self.assertEqual(profile.labels.file_name, "label.json")
        self.assertEqual(profile.acceptance.min_fps, 15)
        self.assertEqual(profile.to_dict(), valid_dict())

    def test_optional_fields_default(self):
        data = valid_dict()
        for key in ("description", "labels", "category_case_sensitive"):
            del data[key]
        profile = DatasetProfile.from_dict(data)
        self.assertEqual(profile.description, "")
        self.assertIsNone(profile.labels)
        self.assertTrue(profile.category_case_sensitive)

    def test_null_labels_allowed(self):
        self.assertIsNone(DatasetProfile.from_dict(with_change(("labels",), None)).labels)

    def test_unknown_key_rejected(self):
        self.assertInvalid(with_change(("colour",), "red"), "unknown key")
        self.assertInvalid(with_change(("acceptance", "max_fps"), 60), "unknown key")
        self.assertInvalid(with_change(("labels", "extra"), 1), "unknown key")

    def test_license_is_not_a_profile_field(self):
        self.assertInvalid(with_change(("license_or_consent",), "CC BY 4.0"), "unknown key")

    def test_missing_required_key_rejected(self):
        self.assertInvalid(with_change(("name_regex",), ...), "missing key")
        self.assertInvalid(with_change(("acceptance", "min_fps"), ...), "missing key")

    def test_bad_category_value_rejected(self):
        self.assertInvalid(with_change(("category_map", "Gun"), "pistola"), "unified category")

    def test_bad_labels_rejected(self):
        self.assertInvalid(with_change(("labels", "format"), "yolo"), "labels.format")
        self.assertInvalid(with_change(("labels", "location"), "sidecar_dir"), "labels.location")
        self.assertInvalid(with_change(("labels",), "label.json"), "labels")

    def test_labels_import_options(self):
        labels = DatasetProfile.from_dict(valid_dict()).labels
        self.assertEqual((labels.frame_id_offset, labels.coordinate_space), (1, "declared_image_size"))
        native = DatasetProfile.from_dict(with_change(("labels", "coordinate_space"), "native"))
        self.assertEqual(native.labels.coordinate_space, "native")

    def test_labels_import_options_default(self):
        data = valid_dict()
        del data["labels"]["frame_id_offset"], data["labels"]["coordinate_space"]
        labels = DatasetProfile.from_dict(data).labels
        self.assertEqual((labels.frame_id_offset, labels.coordinate_space), (0, "declared_image_size"))

    def test_bad_labels_import_options_rejected(self):
        self.assertInvalid(with_change(("labels", "frame_id_offset"), -1), "labels.frame_id_offset")
        self.assertInvalid(with_change(("labels", "frame_id_offset"), 1.5), "labels.frame_id_offset")
        self.assertInvalid(with_change(("labels", "frame_id_offset"), True), "labels.frame_id_offset")
        self.assertInvalid(with_change(("labels", "coordinate_space"), "normalized"),
                           "labels.coordinate_space")

    def test_bool_is_not_a_number(self):
        self.assertInvalid(with_change(("acceptance", "min_fps"), True), "acceptance.min_fps")
        self.assertInvalid(with_change(("acceptance", "min_width"), False), "acceptance.min_width")

    def test_wrong_types_rejected(self):
        self.assertInvalid(with_change(("acceptance", "min_width"), 640.5), "acceptance.min_width")
        self.assertInvalid(with_change(("acceptance", "min_fps"), "15"), "acceptance.min_fps")
        self.assertInvalid(with_change(("name",), 3), "name")
        self.assertInvalid(with_change(("category_case_sensitive",), "yes"), "category_case_sensitive")
        self.assertInvalid(with_change(("video_extensions",), ".mp4"), "video_extensions")

    def test_bad_values_rejected(self):
        self.assertInvalid(with_change(("source",), "private"), "source")
        self.assertInvalid(with_change(("video_extensions",), ["MP4"]), "video_extensions")
        self.assertInvalid(with_change(("video_extensions",), []), "video_extensions")
        self.assertInvalid(with_change(("category_resolution",), ["path"]), "category_resolution")
        self.assertInvalid(with_change(("category_resolution",), ["folder", "folder"]), "category_resolution")
        self.assertInvalid(with_change(("acceptance", "min_height"), -1), "acceptance.min_height")
        self.assertInvalid(with_change(("name",), ""), "name")

    def test_name_regex_checked(self):
        self.assertInvalid(with_change(("name_regex",), "(unclosed"), "name_regex")
        self.assertInvalid(with_change(("name_regex",), r"^(?P<camera>C\d)_(?P<location>P\d)$"), "subject")
        self.assertInvalid(
            with_change(("name_regex",), r"^(?P<camera>C\d)_(?P<location>P\d)_(?P<subject>V\d)_(?P<clip>\d)$"),
            "clip",
        )

    def test_case_insensitive_collision_rejected(self):
        data = with_change(("category_case_sensitive",), False)
        data["category_map"] = {"Gun": "arma_de_fuego", "GUN": "sin_objeto"}
        self.assertInvalid(data, "category_map")

    def test_not_a_mapping_rejected(self):
        self.assertInvalid([], "object")


class LoadProfileTest(unittest.TestCase):
    def test_bare_name_resolves_to_profiles_dir(self):
        profile = load_profile("uclm")
        self.assertEqual(profile.name, "uclm")
        self.assertTrue((PROFILES_DIR / "uclm.json").is_file())

    def test_uclm_label_import_options(self):
        """Verified on the 279 UCLM label files: image_id = source_frame + 1, boxes in the
        declared image size (1920x1080 for C2, 640x480 for C1, equal to the video size)."""
        labels = load_profile("uclm").labels
        self.assertEqual((labels.frame_id_offset, labels.coordinate_space), (1, "declared_image_size"))

    def test_path_to_json_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mine.json"
            path.write_text(json.dumps(valid_dict()), encoding="utf-8")
            self.assertEqual(load_profile(str(path)).name, "demo")
            self.assertEqual(load_profile(path).name, "demo")

    def test_unknown_name_lists_available(self):
        with self.assertRaises(ValueError) as ctx:
            load_profile("no_such_dataset")
        self.assertIn("uclm", str(ctx.exception))

    def test_missing_path_and_bad_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_profile(str(Path(tmp) / "missing.json"))
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_profile(str(bad))
            self.assertIn("bad.json", str(ctx.exception))

    def test_shipped_profiles_are_valid(self):
        for path in sorted(PROFILES_DIR.glob("*.json")):
            profile = load_profile(path)
            self.assertEqual(profile.name, path.stem, path)


if __name__ == "__main__":
    unittest.main()
