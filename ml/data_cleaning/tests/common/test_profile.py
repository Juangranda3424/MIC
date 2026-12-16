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


FRAME_REGEX = r"^(?P<segment>.+)_frame_(?P<frame>\d+)$"


def frames_dict() -> dict:
    """Return a valid image-sequence (``input_kind: frames``) profile as a plain dict."""
    data = valid_dict()
    data["labels"] = None
    data["input_kind"] = "frames"
    data["frames"] = {"file_regex": FRAME_REGEX, "image_extensions": [".jpg", ".png"], "fps": 2}
    return data


def frames_with(path: tuple, value) -> dict:
    """Return ``frames_dict()`` with the value at ``path`` replaced (or deleted when value is ...)."""
    data = frames_dict()
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is ...:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


class InputKindTest(unittest.TestCase):
    def assertInvalid(self, data: dict, fragment: str):
        with self.assertRaises(ValueError) as ctx:
            DatasetProfile.from_dict(data)
        self.assertIn(fragment, str(ctx.exception))

    def test_default_is_video_and_json_form_unchanged(self):
        profile = DatasetProfile.from_dict(valid_dict())
        self.assertEqual(profile.input_kind, "video")
        self.assertIsNone(profile.frames)
        self.assertNotIn("input_kind", profile.to_dict())
        self.assertNotIn("frames", profile.to_dict())
        self.assertEqual(load_profile("uclm").input_kind, "video")
        self.assertEqual(load_profile("own_recordings").input_kind, "video")

    def test_explicit_video_is_accepted(self):
        profile = DatasetProfile.from_dict(with_change(("input_kind",), "video"))
        self.assertEqual(profile.input_kind, "video")
        self.assertIsNone(profile.frames)

    def test_valid_frames_profile_round_trips(self):
        profile = DatasetProfile.from_dict(frames_dict())
        self.assertEqual(profile.input_kind, "frames")
        self.assertEqual(profile.frames.file_regex, FRAME_REGEX)
        self.assertEqual(profile.frames.image_extensions, (".jpg", ".png"))
        self.assertEqual(profile.frames.fps, 2)
        self.assertEqual(profile.to_dict(), frames_dict())
        self.assertEqual(DatasetProfile.from_dict(profile.to_dict()), profile)

    def test_fractional_fps_accepted(self):
        self.assertEqual(DatasetProfile.from_dict(frames_with(("frames", "fps"), 2.5)).frames.fps, 2.5)

    def test_bad_input_kind_rejected(self):
        self.assertInvalid(with_change(("input_kind",), "images"), "input_kind")
        self.assertInvalid(with_change(("input_kind",), None), "input_kind")

    def test_frames_spec_required_only_for_frames(self):
        self.assertInvalid(frames_with(("frames",), ...), "frames")
        self.assertInvalid(frames_with(("frames",), None), "frames")
        video_with_frames = frames_with(("input_kind",), "video")
        self.assertInvalid(video_with_frames, "frames")
        no_kind = frames_with(("input_kind",), ...)
        self.assertInvalid(no_kind, "frames")

    def test_frames_keys_checked(self):
        self.assertInvalid(frames_with(("frames", "extra"), 1), "unknown key")
        self.assertInvalid(frames_with(("frames", "fps"), ...), "missing key")
        self.assertInvalid(frames_with(("frames", "file_regex"), ...), "missing key")
        self.assertInvalid(frames_with(("frames", "image_extensions"), ...), "missing key")
        self.assertInvalid(frames_with(("frames",), ["x"]), "frames")

    def test_bad_file_regex_rejected(self):
        self.assertInvalid(frames_with(("frames", "file_regex"), "(unclosed"), "frames.file_regex")
        self.assertInvalid(frames_with(("frames", "file_regex"), ""), "frames.file_regex")
        self.assertInvalid(frames_with(("frames", "file_regex"), r"^(?P<segment>.+)_\d+$"),
                           "frames.file_regex")
        self.assertInvalid(frames_with(("frames", "file_regex"), r"^(?P<frame>\d+)$"),
                           "frames.file_regex")
        self.assertInvalid(
            frames_with(("frames", "file_regex"), r"^(?P<segment>.+)_(?P<cam>C\d)_(?P<frame>\d+)$"),
            "cam")

    def test_bad_image_extensions_rejected(self):
        self.assertInvalid(frames_with(("frames", "image_extensions"), []), "frames.image_extensions")
        self.assertInvalid(frames_with(("frames", "image_extensions"), ".jpg"), "frames.image_extensions")
        self.assertInvalid(frames_with(("frames", "image_extensions"), ["JPG"]), "frames.image_extensions")
        self.assertInvalid(frames_with(("frames", "image_extensions"), [".JPG"]), "frames.image_extensions")

    def test_bad_fps_rejected(self):
        for value in (0, -1, True, "2", None):
            with self.subTest(fps=value):
                self.assertInvalid(frames_with(("frames", "fps"), value), "frames.fps")

    def test_coco_beside_video_labels_rejected_with_frames(self):
        data = frames_with(("labels",), valid_dict()["labels"])
        self.assertInvalid(data, "labels.location")


VOC_LABELS = {"format": "voc", "location": "beside_image",
              "coordinate_space": "declared_image_size"}


class VocLabelsTest(unittest.TestCase):
    def assertInvalid(self, data: dict, fragment: str):
        with self.assertRaises(ValueError) as ctx:
            DatasetProfile.from_dict(data)
        self.assertIn(fragment, str(ctx.exception))

    def test_voc_beside_image_with_frames_round_trips(self):
        data = frames_with(("labels",), dict(VOC_LABELS))
        profile = DatasetProfile.from_dict(data)
        labels = profile.labels
        self.assertEqual((labels.format, labels.location, labels.file_name),
                         ("voc", "beside_image", None))
        self.assertEqual((labels.frame_id_offset, labels.coordinate_space),
                         (0, "declared_image_size"))
        self.assertEqual(profile.to_dict()["labels"], {**VOC_LABELS, "frame_id_offset": 0})
        self.assertEqual(DatasetProfile.from_dict(profile.to_dict()), profile)

    def test_coco_json_form_unchanged(self):
        self.assertEqual(DatasetProfile.from_dict(valid_dict()).to_dict()["labels"],
                         valid_dict()["labels"])
        self.assertEqual(load_profile("uclm").to_dict()["labels"],
                         {"format": "coco", "file_name": "label.json", "location": "beside_video",
                          "frame_id_offset": 1, "coordinate_space": "declared_image_size"})

    def test_format_and_location_must_pair(self):
        self.assertInvalid(frames_with(("labels",), {**VOC_LABELS, "format": "coco"}),
                           "labels.format")
        self.assertInvalid(with_change(("labels", "format"), "voc"), "labels.format")

    def test_beside_image_only_with_frames_input(self):
        data = with_change(("labels",), dict(VOC_LABELS))
        self.assertInvalid(data, "labels.location")

    def test_file_name_required_beside_video_and_rejected_beside_image(self):
        self.assertInvalid(with_change(("labels", "file_name"), ...), "labels.file_name")
        self.assertInvalid(frames_with(("labels",), {**VOC_LABELS, "file_name": "a.xml"}),
                           "labels.file_name")

    def test_frame_id_offset_not_allowed_beside_image(self):
        self.assertInvalid(frames_with(("labels",), {**VOC_LABELS, "frame_id_offset": 1}),
                           "labels.frame_id_offset")

    def test_mock_attack_imports_voc_beside_each_image(self):
        labels = load_profile("mock_attack").labels
        self.assertEqual((labels.format, labels.location, labels.coordinate_space),
                         ("voc", "beside_image", "declared_image_size"))


class DefaultCategoryTest(unittest.TestCase):
    def assertInvalid(self, data: dict, fragment: str):
        with self.assertRaises(ValueError) as ctx:
            DatasetProfile.from_dict(data)
        self.assertIn(fragment, str(ctx.exception))

    def test_absent_is_none_and_json_form_unchanged(self):
        profile = DatasetProfile.from_dict(valid_dict())
        self.assertIsNone(profile.default_category)
        self.assertNotIn("default_category", profile.to_dict())
        self.assertEqual(profile.to_dict(), valid_dict())
        self.assertIsNone(load_profile("uclm").default_category)
        self.assertIsNone(load_profile("own_recordings").default_category)

    def test_null_is_none_and_omitted(self):
        profile = DatasetProfile.from_dict(with_change(("default_category",), None))
        self.assertIsNone(profile.default_category)
        self.assertNotIn("default_category", profile.to_dict())

    def test_unified_category_accepted_and_round_trips(self):
        data = with_change(("default_category",), "arma_de_fuego")
        profile = DatasetProfile.from_dict(data)
        self.assertEqual(profile.default_category, "arma_de_fuego")
        self.assertEqual(profile.to_dict(), data)
        self.assertEqual(DatasetProfile.from_dict(profile.to_dict()), profile)

    def test_non_unified_category_rejected(self):
        for value in ("pistola", "Handgun", "", 1, True, ["arma_de_fuego"]):
            with self.subTest(value=value):
                self.assertInvalid(with_change(("default_category",), value), "default_category")


def excluding_dict(**overrides) -> dict:
    """``valid_dict()`` that also excludes two long firearm labels."""
    data = valid_dict()
    data["excluded_labels"] = {"Long_Gun": "long_firearm", "Rifle": "long_firearm"}
    data.update(overrides)
    return data


class ExcludedLabelsTest(unittest.TestCase):
    def assertInvalid(self, data: dict, fragment: str):
        with self.assertRaises(ValueError) as ctx:
            DatasetProfile.from_dict(data)
        self.assertIn(fragment, str(ctx.exception))

    def test_default_is_empty_and_omitted_from_json(self):
        profile = DatasetProfile.from_dict(valid_dict())
        self.assertEqual(profile.excluded_labels, {})
        self.assertNotIn("excluded_labels", profile.to_dict())
        self.assertEqual(profile.exclusion_reason("Gun"), "")

    def test_round_trip_and_reason_lookup(self):
        profile = DatasetProfile.from_dict(excluding_dict())
        self.assertEqual(profile.to_dict(), excluding_dict())
        self.assertEqual(profile.exclusion_reason("Rifle"), "long_firearm")
        for label in ("Gun", "rifle", "", None):
            self.assertEqual(profile.exclusion_reason(label), "", label)

    def test_case_insensitive_profile_matches_any_case(self):
        profile = DatasetProfile.from_dict(excluding_dict(category_case_sensitive=False))
        self.assertEqual(profile.exclusion_reason("rIFLE"), "long_firearm")

    def test_invalid_shapes(self):
        for value in (["Rifle"], "Rifle", 1, None, {"": "long_firearm"}, {"Rifle": ""},
                      {"Rifle": True}):
            with self.subTest(value=value):
                self.assertInvalid(excluding_dict(excluded_labels=value), "excluded_labels")

    def test_label_cannot_be_mapped_and_excluded(self):
        self.assertInvalid(excluding_dict(excluded_labels={"Gun": "long_firearm"}),
                           "category_map")
        self.assertInvalid(excluding_dict(excluded_labels={"gun": "long_firearm"},
                                          category_case_sensitive=False), "category_map")

    def test_case_insensitive_duplicates_need_one_reason(self):
        self.assertInvalid(excluding_dict(excluded_labels={"Rifle": "a", "rifle": "b"},
                                          category_case_sensitive=False), "excluded_labels")


class ShippedExclusionTest(unittest.TestCase):
    def test_long_firearm_labels_of_every_shipped_profile(self):
        expected = {
            "uclm": {"Machine_Gun": "long_firearm", "Short_rifle": "long_firearm"},
            "mock_attack": {"Short_rifle": "long_firearm"},
            "own_recordings": {},
            "sohas": {},  # pistol boxes only: no long firearm label
        }
        shipped = {path.stem: load_profile(path.stem).excluded_labels
                   for path in PROFILES_DIR.glob("*.json")}
        self.assertEqual(shipped, expected)


class MockAttackProfileTest(unittest.TestCase):
    def test_shipped_mock_attack_profile(self):
        profile = load_profile("mock_attack")
        self.assertEqual(profile.name, "mock_attack")
        self.assertEqual(profile.source, "public")
        self.assertIn("Mock Attack", profile.description)
        self.assertIn("10.1016/j.neunet.2020.09.013", profile.description)
        self.assertEqual(profile.input_kind, "frames")
        self.assertEqual(profile.frames.file_regex, FRAME_REGEX)
        self.assertEqual(profile.frames.image_extensions, (".jpg",))
        self.assertEqual(profile.frames.fps, 2)
        self.assertEqual(profile.category_map, {
            "Handgun": "arma_de_fuego", "Knife": "cuchillo",
        })
        self.assertEqual(profile.excluded_labels, {"Short_rifle": "long_firearm"})
        self.assertEqual(profile.default_category, "arma_de_fuego")
        self.assertEqual((profile.labels.format, profile.labels.location), ("voc", "beside_image"))
        self.assertEqual(profile.acceptance.min_fps, 2)

    def test_mock_attack_name_metadata(self):
        """Location is the camera view, subject is the continuous recording window."""
        from ml.data_cleaning.s00_register.domain.naming import parse_name

        pattern = load_profile("mock_attack").name_regex
        cases = {
            "Cam1-From09-23-00To10-03-25_Segment_0_x264": ("Cam1", "Cam1", "From09-23-00To10-03-25"),
            "Cam5-From09-24-18To09-26-43-Guns_x264_Segment_1_x264": ("Cam5", "Cam5", "From09-24-18To09-26-43"),
            "Cam7-From09-05-50To10-09-24_Segment_13_x264": ("Cam7", "Cam7", "From09-05-50To10-09-24"),
        }
        for video_id, expected in cases.items():
            with self.subTest(video_id=video_id):
                parts = parse_name(video_id, pattern)
                self.assertIsNotNone(parts)
                self.assertEqual((parts["camera_id"], parts["location_id"], parts["subject_id"]), expected)


if __name__ == "__main__":
    unittest.main()


def native_dict(**overrides) -> dict:
    """``valid_dict()`` that also maps two native labels to ONP objects."""
    data = valid_dict()
    data["onp_native_labels"] = {"phone": "celular", "banknote": "billete"}
    data.update(overrides)
    return data


class OnpNativeLabelsTest(unittest.TestCase):
    def assertInvalid(self, data: dict, fragment: str):
        with self.assertRaises(ValueError) as ctx:
            DatasetProfile.from_dict(data)
        self.assertIn(fragment, str(ctx.exception))

    def test_default_is_empty_and_omitted_from_json(self):
        profile = DatasetProfile.from_dict(valid_dict())
        self.assertEqual(profile.onp_native_labels, {})
        self.assertNotIn("onp_native_labels", profile.to_dict())
        self.assertIsNone(profile.onp_native_object("phone"))

    def test_round_trip_and_lookup(self):
        profile = DatasetProfile.from_dict(native_dict())
        self.assertEqual(profile.to_dict(), native_dict())
        self.assertEqual(profile.onp_native_object("phone"), "celular")
        for label in ("Phone", "Gun", "", None):
            self.assertIsNone(profile.onp_native_object(label), label)

    def test_case_insensitive_profile_matches_any_case(self):
        profile = DatasetProfile.from_dict(native_dict(category_case_sensitive=False))
        self.assertEqual(profile.onp_native_object("PHONE"), "celular")

    def test_invalid_shapes(self):
        for value in (["phone"], "phone", 1, None, {"": "celular"}, {"phone": 3}):
            with self.subTest(value=value):
                self.assertInvalid(native_dict(onp_native_labels=value), "onp_native_labels")

    def test_object_must_be_in_the_catalog(self):
        self.assertInvalid(native_dict(onp_native_labels={"phone": "zeppelin"}), "zeppelin")

    def test_label_cannot_also_be_mapped_or_excluded(self):
        self.assertInvalid(native_dict(onp_native_labels={"Gun": "celular"}), "category_map")
        self.assertInvalid(native_dict(onp_native_labels={"gun": "celular"},
                                       category_case_sensitive=False), "category_map")
        self.assertInvalid(native_dict(onp_native_labels={"Rifle": "celular"},
                                       excluded_labels={"Rifle": "long_firearm"}),
                           "excluded_labels")

    def test_case_insensitive_duplicates_need_one_object(self):
        self.assertInvalid(native_dict(onp_native_labels={"Phone": "celular", "phone": "billete"},
                                       category_case_sensitive=False), "onp_native_labels")

    def test_needs_a_labels_block(self):
        self.assertInvalid(native_dict(labels=None), "labels")
