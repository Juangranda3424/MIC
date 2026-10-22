"""Application tests: the build_manifest use case with a fake probe."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.s00_register.application.build_manifest import build_manifest, summary_lines
from ml.data_cleaning.s00_register.domain.naming import DEFAULT_NAME_REGEX
from ml.data_cleaning.s00_register.domain.video_record import COLUMNS

from .helpers import failing_probe, fake_probe, make_video, probe_with


class _TmpRootCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "in"
        self.root.mkdir()
        self.addCleanup(self._tmp.cleanup)

    def build(self, probe=fake_probe, **kwargs):
        kwargs.setdefault("license_or_consent", "CC BY-NC 3.0")
        return build_manifest(self.root, "public", DEFAULT_NAME_REGEX, probe=probe, **kwargs)


class BuildManifestTest(_TmpRootCase):
    def test_label_json_present_vs_absent(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a", "CC BY NC 3.0")
        make_video(self.root, "No_Gun", "PAH1_C1_P2_V1_NG_1", b"b")
        rows, _ = self.build()
        by_id = {r["video_id"]: r for r in rows}
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["has_label_json"], "true")
        self.assertEqual(by_id["PAH1_C1_P2_V1_NG_1"]["has_label_json"], "false")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["rel_path"], "Handgun/PAH1_C1_P1_V1_HB_1/video.mp4")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["category"], "arma_de_fuego")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["source_category"], "Handgun")
        self.assertEqual(by_id["PAH1_C1_P2_V1_NG_1"]["category"], "sin_objeto")
        self.assertEqual(by_id["PAH1_C1_P2_V1_NG_1"]["source_category"], "No_Gun")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["source"], "public")

    def test_duplicates_by_hash(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"same")
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_2", b"same")
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_3", b"other")
        rows, stats = self.build()
        by_id = {r["video_id"]: r for r in rows}
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["duplicate_of"], "")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_2"]["duplicate_of"], "PAH1_C1_P1_V1_HB_1")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_3"]["duplicate_of"], "")
        self.assertEqual(stats["duplicates"], 1)

    def test_deterministic_order(self):
        for vid in ("PAH1_C1_P3_V1_X_1", "PAH1_C1_P1_V1_X_1", "PAH1_C1_P2_V1_X_1"):
            make_video(self.root, "Handgun", vid, vid.encode())
        rows, _ = self.build()
        ids = [r["video_id"] for r in rows]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(rows, self.build()[0])

    def test_unparsed_name_blank_fields(self):
        make_video(self.root, "No_Gun", "weird_name", b"x")
        rows, stats = self.build()
        self.assertEqual(rows[0]["camera_id"], "")
        self.assertEqual(rows[0]["location_id"], "")
        self.assertEqual(rows[0]["subject_id"], "")
        self.assertEqual(stats["unparsed"], 1)

    def test_probe_failure_keeps_row(self):
        make_video(self.root, "No_Gun", "PAH1_C1_P1_V1_NG_1", b"x")
        rows, stats = self.build(probe=failing_probe)
        self.assertEqual(len(rows), 1)
        self.assertEqual(stats["probe_failures"], 1)

    def test_environment_applied_to_every_row(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a")
        make_video(self.root, "No_Gun", "PAH1_C1_P2_V1_NG_1", b"b")
        rows, _ = self.build(environment="interior")
        self.assertEqual({r["environment"] for r in rows}, {"interior"})
        self.assertEqual({r["environment"] for r in self.build()[0]}, {""})

    def test_license_applied_to_every_row(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a", "x")
        make_video(self.root, "No_Gun", "PAH1_C1_P2_V1_NG_1", b"b")
        rows, _ = self.build(license_or_consent="CC BY-NC 3.0")
        self.assertEqual({r["license_or_consent"] for r in rows}, {"CC BY-NC 3.0"})
        self.assertEqual({r["status"] for r in rows}, {"accepted"})

    def test_blank_license_excludes_rows(self):
        make_video(self.root, "No_Gun", "PAH1_C1_P2_V1_NG_1", b"b")
        row = self.build(license_or_consent="")[0][0]
        self.assertEqual(row["license_or_consent"], "")
        self.assertEqual((row["status"], row["exclusion_reason"]), ("excluded", "missing_license"))

    def test_columns_fixed(self):
        make_video(self.root, "No_Gun", "PAH1_C1_P1_V1_NG_1", b"x")
        rows, _ = self.build()
        self.assertEqual(list(rows[0].keys()), COLUMNS)


class CategoryResolutionTest(_TmpRootCase):
    def make_flat(self, rel: str, data: bytes) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def test_folder_label_wins(self):
        make_video(self.root, "Knife", "AF_C01_P003_V02_T004", b"k", "x")
        row = self.build()[0][0]
        self.assertEqual((row["category"], row["source_category"]), ("cuchillo", "Knife"))

    def test_name_prefix_for_flat_own_recordings(self):
        for i, code in enumerate(("AF", "CU", "ONP", "SO")):
            self.make_flat(f"{code}_C01_P003_V02_T00{i}.mp4", code.encode())
        rows, _ = self.build()
        got = {r["source_category"]: r["category"] for r in rows}
        self.assertEqual(got, {
            "AF": "arma_de_fuego", "CU": "cuchillo",
            "ONP": "objeto_no_peligroso", "SO": "sin_objeto",
        })

    def test_name_prefix_when_folder_unmapped(self):
        self.make_flat("grabaciones/SO_C01_P003_V02_T004.mp4", b"s")
        row = self.build()[0][0]
        self.assertEqual((row["category"], row["source_category"]), ("sin_objeto", "SO"))
        self.assertEqual(row["status"], "accepted")

    def test_unknown_category_keeps_folder_value(self):
        make_video(self.root, "Rifle", "XX_C01_P003_V02_T004", b"r", "x")
        row = self.build()[0][0]
        self.assertEqual((row["category"], row["source_category"]), ("", "Rifle"))
        self.assertEqual((row["status"], row["exclusion_reason"]), ("excluded", "unknown_category"))

    def test_unknown_category_flat_keeps_prefix(self):
        self.make_flat("XX_C01_P003_V02_T004.mp4", b"r")
        row = self.build()[0][0]
        self.assertEqual((row["category"], row["source_category"]), ("", "XX"))
        self.assertEqual(row["exclusion_reason"], "unknown_category")

    def test_summary_by_unified_category(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a", "x")
        make_video(self.root, "Machine_Gun", "PAH1_C1_P1_V1_MG_1", b"m", "x")
        make_video(self.root, "No_Gun", "PAH1_C1_P2_V1_NG_1", b"b")
        rows, stats = self.build()
        lines = summary_lines(rows, stats)
        self.assertIn("by category: {'arma_de_fuego': 2, 'sin_objeto': 1}", lines)


class ProbeColumnsTest(_TmpRootCase):
    def test_probe_values_written(self):
        make_video(self.root, "No_Gun", "PAH1_C1_P1_V1_NG_1", b"x")
        rows, _ = self.build(probe=probe_with(fps=30000 / 1001, duration_s=2.123456))
        row = rows[0]
        self.assertEqual(row["fps"], 29.97)
        self.assertEqual(row["width"], 640)
        self.assertEqual(row["height"], 480)
        self.assertEqual(row["duration_s"], 2.123)
        self.assertEqual(row["codec"], "h264")

    def test_probe_failure_unreadable_with_empty_fields(self):
        make_video(self.root, "No_Gun", "PAH1_C1_P1_V1_NG_1", b"x")
        rows, _ = self.build(probe=failing_probe)
        row = rows[0]
        for key in ("fps", "width", "height", "duration_s", "codec"):
            self.assertEqual(row[key], "")
        self.assertEqual((row["status"], row["exclusion_reason"]), ("excluded", "unreadable"))

    def test_duplicate_excluded_after_marking(self):
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"same", "x")
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_2", b"same", "x")
        rows, _ = self.build()
        by_id = {r["video_id"]: r for r in rows}
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["status"], "accepted")
        self.assertEqual(
            (by_id["PAH1_C1_P1_V1_HB_2"]["status"], by_id["PAH1_C1_P1_V1_HB_2"]["exclusion_reason"]),
            ("excluded", "duplicate"),
        )


if __name__ == "__main__":
    unittest.main()
