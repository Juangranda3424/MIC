"""Register tests driven by dataset profiles (uclm, own_recordings, custom)."""

from __future__ import annotations

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.common.profile import DatasetProfile, load_profile
from ml.data_cleaning.s00_register.application.build_manifest import build_manifest
from ml.data_cleaning.s00_register.cli import main
from ml.data_cleaning.s00_register.domain.categories import resolve_category
from ml.data_cleaning.s00_register.domain.criteria import evaluate_row
from ml.data_cleaning.s00_register.domain.naming import DEFAULT_NAME_REGEX, parse_name
from ml.data_cleaning.s00_register.domain.video_record import COLUMNS

from .helpers import fake_probe, make_video, probe_with
from .test_criteria import base_row

OWN_ID = "AF_C01_P003_V02_T004"


def profile_like(base: str, **changes) -> DatasetProfile:
    """Return the shipped profile ``base`` with top-level fields replaced."""
    data = load_profile(base).to_dict()
    data.update(changes)
    return DatasetProfile.from_dict(data)


class _TmpRootCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.root = self.base / "in"
        self.root.mkdir()
        self.addCleanup(self._tmp.cleanup)

    def make_flat(self, rel: str, data: bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def build_with(self, profile: DatasetProfile, probe=fake_probe):
        return build_manifest(self.root, profile.source, profile.name_regex, probe=probe, profile=profile)


class ColumnTest(unittest.TestCase):
    def test_take_id_right_after_subject_id(self):
        idx = COLUMNS.index("subject_id")
        self.assertEqual(COLUMNS[idx + 1], "take_id")


class DomainParametersTest(unittest.TestCase):
    def test_parse_name_take_group(self):
        own = load_profile("own_recordings")
        self.assertEqual(parse_name(OWN_ID, own.name_regex), {
            "camera_id": "C01", "location_id": "P003", "subject_id": "V02", "take_id": "T004",
        })
        self.assertEqual(parse_name("PAH1_C1_P1_V1_HB_3", DEFAULT_NAME_REGEX)["take_id"], "")

    def test_own_regex_rejects_other_shapes(self):
        regex = load_profile("own_recordings").name_regex
        for bad in ("AF_C1_P003_V02_T004", "AF_C01_P003_V02", "PAH1_C1_P1_V1_HB_3", "AF_C01_P003_V02_T0041"):
            self.assertIsNone(parse_name(bad, regex), bad)

    def test_resolve_category_with_profile_values(self):
        mapping = {"AF": "arma_de_fuego", "Knife": "cuchillo"}
        self.assertEqual(
            resolve_category("Knife", OWN_ID, mapping, ("name_prefix", "folder")),
            ("AF", "arma_de_fuego"),
        )
        self.assertEqual(resolve_category("Knife", OWN_ID, mapping, ("folder",)), ("Knife", "cuchillo"))
        self.assertEqual(resolve_category("", "af_C01", mapping, ("name_prefix",)), ("af", ""))
        self.assertEqual(
            resolve_category("", "af_C01", mapping, ("name_prefix",), case_sensitive=False),
            ("af", "arma_de_fuego"),
        )
        self.assertEqual(resolve_category("Other", "XX_C01", mapping, ("name_prefix", "folder")), ("XX", ""))

    def test_resolve_category_falls_back_to_default(self):
        mapping = {"Handgun": "arma_de_fuego"}
        segment = "Cam1-From09-23-00To10-03-25_Segment_0_x264"
        self.assertEqual(
            resolve_category("", segment, mapping, ("folder", "name_prefix"),
                             default_category="arma_de_fuego"),
            ("Cam1-From09-23-00To10-03-25", "arma_de_fuego"),
        )
        self.assertEqual(resolve_category("", "nounderscore", mapping, ("folder", "name_prefix"),
                                          default_category="sin_objeto"), ("", "sin_objeto"))
        # A mapped candidate still wins over the default.
        self.assertEqual(
            resolve_category("Handgun", segment, mapping, ("folder",), default_category="cuchillo"),
            ("Handgun", "arma_de_fuego"),
        )
        # Without a default the result is unchanged.
        self.assertEqual(resolve_category("", segment, mapping, ("folder", "name_prefix")),
                         ("Cam1-From09-23-00To10-03-25", ""))
        self.assertEqual(resolve_category("", segment, mapping, ("folder", "name_prefix"),
                                          default_category=None),
                         ("Cam1-From09-23-00To10-03-25", ""))

    def test_evaluate_row_with_profile_thresholds(self):
        row = base_row(width=1280, height=720, fps=25.0)
        self.assertEqual(evaluate_row(row), ("accepted", ""))
        self.assertEqual(evaluate_row(row, min_width=1920, min_height=1080, min_fps=15),
                         ("excluded", "low_resolution"))
        self.assertEqual(evaluate_row(row, min_width=640, min_height=480, min_fps=30),
                         ("excluded", "low_fps"))


class UclmProfileTest(_TmpRootCase):
    def populate(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a", "x")
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_2", b"a", "x")
        make_video(self.root, "Knife", "PAK1_C2_P2_V3_KN_1", b"k")
        make_video(self.root, "No_Gun", "N10_C1_P1_V1_HB_1", b"n")
        make_video(self.root, "Rifle", "R1_C1_P1_V1_X_1", b"r")
        make_video(self.root, "No_Gun", "weird", b"w")

    def test_reproduces_built_in_behavior(self):
        self.populate()
        uclm = load_profile("uclm")
        legacy, legacy_stats = build_manifest(self.root, "public", DEFAULT_NAME_REGEX, probe=fake_probe)
        rows, stats = self.build_with(uclm)
        self.assertEqual(rows, legacy)
        self.assertEqual(stats, legacy_stats)
        self.assertEqual({r["take_id"] for r in rows}, {""})

    def test_uclm_values(self):
        uclm = load_profile("uclm")
        self.assertEqual(uclm.name_regex, DEFAULT_NAME_REGEX)
        self.assertEqual(uclm.source, "public")
        self.assertEqual(uclm.labels.file_name, "label.json")
        self.assertEqual((uclm.acceptance.min_width, uclm.acceptance.min_height, uclm.acceptance.min_fps),
                         (640, 480, 15))


class OwnRecordingsProfileTest(_TmpRootCase):
    def test_flat_recording_parsed(self):
        self.make_flat(f"{OWN_ID}.mp4", b"a")
        row = self.build_with(load_profile("own_recordings"))[0][0]
        self.assertEqual(
            {k: row[k] for k in ("video_id", "category", "source_category", "camera_id",
                                 "location_id", "subject_id", "take_id", "source")},
            {"video_id": OWN_ID, "category": "arma_de_fuego", "source_category": "AF",
             "camera_id": "C01", "location_id": "P003", "subject_id": "V02", "take_id": "T004",
             "source": "own"},
        )

    def test_name_prefix_wins_over_folder(self):
        self.make_flat(f"Knife/{OWN_ID}.mp4", b"a")
        row = self.build_with(load_profile("own_recordings"))[0][0]
        self.assertEqual((row["category"], row["source_category"]), ("arma_de_fuego", "AF"))

    def test_no_labels_means_pending_label(self):
        path = self.make_flat(f"{OWN_ID}.mp4", b"a")
        (path.parent / "label.json").write_text("{}")
        row = self.build_with(load_profile("own_recordings"))[0][0]
        self.assertEqual(row["has_label_json"], "false")
        self.assertEqual(row["status"], "pending_label")

    def test_accepted_without_license_or_consent(self):
        self.make_flat("SO_C01_P003_V02_T001.mp4", b"s")
        row = self.build_with(load_profile("own_recordings"))[0][0]
        self.assertEqual((row["status"], row["exclusion_reason"]), ("accepted", ""))
        self.assertNotIn("license_or_consent", row)


class CustomProfileTest(_TmpRootCase):
    def test_video_extensions_filter(self):
        self.make_flat("SO_C01_P003_V02_T001.mp4", b"a")
        self.make_flat("SO_C01_P003_V02_T002.avi", b"b")
        profile = profile_like("own_recordings", video_extensions=[".avi"])
        rows, _ = self.build_with(profile)
        self.assertEqual([r["video_id"] for r in rows], ["SO_C01_P003_V02_T002"])

    def test_generic_file_stem(self):
        self.make_flat("Knife/PAK1_C2_P2_V3_KN_1/clip.mp4", b"a")
        profile = profile_like("uclm", video_id_rule={"generic_file_stem": "clip"})
        row = self.build_with(profile)[0][0]
        self.assertEqual(row["video_id"], "PAK1_C2_P2_V3_KN_1")

    def test_label_file_name(self):
        self.make_flat("Knife/PAK1_C2_P2_V3_KN_1/video.mp4", b"a")
        (self.root / "Knife/PAK1_C2_P2_V3_KN_1/annotations.json").write_text("{}")
        labels = {"format": "coco", "file_name": "annotations.json", "location": "beside_video"}
        row = self.build_with(profile_like("uclm", labels=labels))[0][0]
        self.assertEqual((row["has_label_json"], row["status"]), ("true", "accepted"))

    def test_acceptance_from_profile(self):
        self.make_flat("SO_C01_P003_V02_T001.mp4", b"a")
        profile = profile_like("own_recordings", acceptance={"min_width": 1280, "min_height": 720, "min_fps": 15})
        row = self.build_with(profile, probe=probe_with(width=640, height=480))[0][0]
        self.assertEqual(row["exclusion_reason"], "low_resolution")

    def test_case_insensitive_categories(self):
        self.make_flat("af_C01_P003_V02_T001.mp4", b"a")
        sensitive = self.build_with(load_profile("own_recordings"))[0][0]
        self.assertEqual(sensitive["category"], "")
        insensitive = profile_like("own_recordings", category_case_sensitive=False,
                                   name_regex=load_profile("own_recordings").name_regex)
        row = self.build_with(insensitive)[0][0]
        self.assertEqual((row["category"], row["source_category"]), ("arma_de_fuego", "af"))

    def test_default_category_for_videos(self):
        self.make_flat("XX_C01_P003_V02_T001.mp4", b"a")
        with_default = profile_like("own_recordings", default_category="sin_objeto")
        row = self.build_with(with_default)[0][0]
        self.assertEqual((row["category"], row["source_category"], row["status"]),
                         ("sin_objeto", "XX", "accepted"))


class ProfileCliTest(_TmpRootCase):
    def run_main(self, out: Path, *extra: str) -> int:
        return main(["--input", str(self.root), "--output", str(out), *extra], probe=fake_probe)

    def read(self, out: Path) -> list[dict]:
        with out.open(newline="") as fh:
            return list(csv.DictReader(fh))

    def test_default_profile_is_uclm(self):
        make_video(self.root, "No_Gun", "N10_C1_P1_V1_HB_1", b"n")
        out = self.base / "m.csv"
        self.assertEqual(self.run_main(out), 0)
        row = self.read(out)[0]
        self.assertEqual((row["source"], row["status"]), ("public", "accepted"))

    def test_own_recordings_end_to_end(self):
        self.make_flat(f"{OWN_ID}.mp4", b"a")
        self.make_flat("SO_C01_P003_V02_T001.mp4", b"s")
        out = self.base / "m.csv"
        self.assertEqual(self.run_main(out, "--profile", "own_recordings"), 0)
        rows = {r["video_id"]: r for r in self.read(out)}
        self.assertEqual(rows[OWN_ID]["take_id"], "T004")
        self.assertEqual(rows[OWN_ID]["status"], "pending_label")
        self.assertEqual(rows["SO_C01_P003_V02_T001"]["status"], "accepted")
        self.assertEqual(rows["SO_C01_P003_V02_T001"]["source"], "own")

    def test_profile_path_and_overrides(self):
        self.make_flat(f"{OWN_ID}.mp4", b"a")
        profile_path = self.base / "own.json"
        profile_path.write_text(
            (Path(__file__).resolve().parents[2] / "profiles/own_recordings.json").read_text(),
            encoding="utf-8",
        )
        out = self.base / "m.csv"
        code = self.run_main(out, "--profile", str(profile_path), "--source", "public",
                             "--name-regex", r"^AF_(?P<camera>C\d+)_(?P<location>P\d+)_(?P<subject>V\d+)_.+$")
        self.assertEqual(code, 0)
        row = self.read(out)[0]
        self.assertEqual((row["source"], row["take_id"]), ("public", ""))

    def test_license_option_removed(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            self.run_main(self.base / "m.csv", "--license", "x")
        self.assertEqual(ctx.exception.code, 2)

    def test_invalid_profile_exits_2(self):
        out = self.base / "m.csv"
        self.assertEqual(self.run_main(out, "--profile", "no_such_dataset"), 2)
        bad = self.base / "bad.json"
        bad.write_text('{"name": "bad"}', encoding="utf-8")
        self.assertEqual(self.run_main(out, "--profile", str(bad)), 2)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
