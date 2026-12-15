"""Register tests: videos whose raw label is excluded by the profile."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.common.profile import DatasetProfile, load_profile
from ml.data_cleaning.s00_register.application.build_manifest import build_manifest, summary_lines
from ml.data_cleaning.s00_register.domain.categories import resolve_category

from .helpers import failing_probe, fake_probe, make_video

MAP = {"Handgun": "arma_de_fuego", "AF": "arma_de_fuego"}
EXCLUDED = {"Long_Gun": "long_firearm"}


def excluding_profile(**overrides) -> DatasetProfile:
    data = load_profile("uclm").to_dict()
    data["category_map"] = {"Handgun": "arma_de_fuego", "No_Gun": "sin_objeto",
                            "AF": "arma_de_fuego"}
    data["excluded_labels"] = dict(EXCLUDED)
    data.update(overrides)
    return DatasetProfile.from_dict(data)


class ResolveCategoryExclusionTest(unittest.TestCase):
    def resolve(self, folder: str, video_id: str, **options):
        return resolve_category(folder, video_id, MAP, excluded_labels=EXCLUDED, **options)

    def test_excluded_folder_has_no_category(self):
        self.assertEqual(self.resolve("Long_Gun", "x_1"), ("Long_Gun", ""))

    def test_exclusion_beats_a_mapped_candidate_and_the_default(self):
        self.assertEqual(self.resolve("Long_Gun", "AF_1"), ("Long_Gun", ""))
        self.assertEqual(self.resolve("Handgun", "Long_1", resolution=("name_prefix",),
                                      default_category="arma_de_fuego"),
                         ("Long", "arma_de_fuego"))
        self.assertEqual(resolve_category("", "Rifle_1", MAP, default_category="arma_de_fuego",
                                          excluded_labels={"Rifle": "long_firearm"}),
                         ("Rifle", ""))

    def test_case_insensitive(self):
        self.assertEqual(self.resolve("long_gun", "x_1", case_sensitive=False),
                         ("long_gun", ""))


class BuildManifestExclusionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"gun", "x")
        make_video(self.root, "Long_Gun", "PAH1_C1_P1_V1_HB_2", b"long", "x")

    def build(self, probe=fake_probe):
        rows, stats = build_manifest(self.root, "public", excluding_profile().name_regex,
                                     probe=probe, profile=excluding_profile())
        return {row["video_id"]: row for row in rows}, rows, stats

    def test_excluded_video_is_excluded_with_the_profile_reason(self):
        by_id, rows, stats = self.build()
        long_gun = by_id["PAH1_C1_P1_V1_HB_2"]
        self.assertEqual((long_gun["status"], long_gun["exclusion_reason"],
                          long_gun["category"], long_gun["source_category"]),
                         ("excluded", "long_firearm", "", "Long_Gun"))
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["status"], "accepted")
        self.assertIn("by exclusion_reason: {'long_firearm': 1}", summary_lines(rows, stats))

    def test_exclusion_is_reported_before_any_other_rule(self):
        by_id, _, _ = self.build(probe=failing_probe)
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_2"]["exclusion_reason"], "long_firearm")
        self.assertEqual(by_id["PAH1_C1_P1_V1_HB_1"]["exclusion_reason"], "unreadable")


if __name__ == "__main__":
    unittest.main()
