"""Merged datasets (``s08b_merge`` output): per-source card sections, meta and quality dirs."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s08_materialize.adapters.output_tree import MARKER
from ml.data_cleaning.s10_export.application.export import precondition_errors
from ml.data_cleaning.s10_export.cli import main

from .helpers import Materialized, Merged, metrics, write_json

# The export_meta.json keys of a single-source export (unchanged by the merge support).
SINGLE_META_KEYS = ["schema_version", "name", "version", "created_at", "git_commit", "profile",
                    "labels_version", "classes", "anonymized", "counts", "configs", "quality",
                    "leakage_status", "files"]


def run(dataset: Path, card: Path, *extra: str) -> tuple[int, str, str]:
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(["--dataset", str(dataset), "--card-config", str(card), *extra])
    return code, out.getvalue(), err.getvalue()


def section(card: str, title: str) -> str:
    """The text of one ``## title`` section (up to the next ``## ``)."""
    start = card.index(f"## {title}\n")
    end = card.find("\n## ", start + 1)
    return card[start:] if end == -1 else card[start:end]


class MergedExportTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.data = Merged(self.base)
        self.quality = {
            "a": write_json(self.base / "reports_a/metrics.json", metrics(1, "a tiny")).parent,
            "b": write_json(self.base / "reports_b/metrics.json", metrics(0, "b ok")).parent}

    def export(self, *extra: str) -> tuple[int, str, str]:
        return run(self.data.dir, self.data.card, *extra)

    def card(self) -> str:
        return (self.data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")

    def meta(self) -> dict:
        return json.loads((self.data.dir / "export_meta.json").read_text(encoding="utf-8"))

    def named_quality(self) -> list[str]:
        return [arg for name, path in self.quality.items()
                for arg in ("--quality-dir", f"{name}={path}")]

    def test_summary_lists_sources_with_profile_and_frames(self):
        code, _, err = self.export()
        self.assertEqual(code, 0, err)
        summary = section(self.card(), "Summary")
        self.assertNotIn("Profile:", summary)
        self.assertIn("- Sources (merged by `s08b_merge`): a (profile pa, 3 images), "
                      "b (profile pb, 3 images)", summary)

    def test_counts_per_dataset_and_split(self):
        self.assertEqual(self.export()[0], 0)
        counts = section(self.card(), "Counts")
        self.assertIn("| Dataset | Split | Images | positive | empty | negative | arma_de_fuego |"
                      " cuchillo | objeto_no_peligroso |", counts)
        self.assertIn("| a | train | 2 | 1 | 0 | 1 | 1 | 0 | 0 |", counts)
        self.assertIn("| a | val | 0 | 0 | 0 | 0 | 0 | 0 | 0 |", counts)
        self.assertIn("| b | val | 2 | 1 | 1 | 0 | 1 | 0 | 0 |", counts)
        self.assertIn("| b | test | 1 | 0 | 0 | 1 | 0 | 0 | 0 |", counts)

    def test_leakage_shows_combined_and_per_source_checks(self):
        self.assertEqual(self.export()[0], 0)
        leakage = section(self.card(), "Leakage checks")
        self.assertIn("| group:video_id | pass | combined ok |", leakage)
        self.assertIn("| a | warn | group:camera_id | warn | camera warn |", leakage)
        self.assertIn("| b | pass | group:camera_id | pass | camera pass |", leakage)

    def test_processing_has_merge_row_instead_of_pipeline_configs(self):
        self.assertEqual(self.export()[0], 0)
        processing = section(self.card(), "Processing")
        self.assertIn("| s08b_merge |", processing)
        self.assertIn(f"sources a={self.data.sources['a']}, b={self.data.sources['b']}",
                      processing)
        self.assertIn("link hardlink 6 / copy 0, status warn", processing)
        self.assertIn("| s10_export_card |", processing)
        for stage in ("s00_split", "s01_extract", "s05_import_labels", "s08_materialize"):
            self.assertNotIn(f"| {stage} |", processing)

    def test_reproduce_runs_each_pipeline_then_merge_then_export(self):
        self.assertEqual(self.export(*self.named_quality())[0], 0)
        reproduce = section(self.card(), "How to reproduce")
        self.assertIn("python -m ml.data_cleaning.run --pipeline a\n", reproduce)
        self.assertIn("python -m ml.data_cleaning.run --pipeline b\n", reproduce)
        self.assertIn(f"python -m ml.data_cleaning.s08b_merge --source a={self.data.sources['a']}"
                      f" --source b={self.data.sources['b']} --config {self.data.config} "
                      f"--output {self.data.dir}\n", reproduce)
        self.assertIn(f"--quality-dir a={self.quality['a']} --quality-dir b={self.quality['b']}",
                      reproduce)
        self.assertNotIn("s00_register", reproduce)

    def test_version_history_and_capture_point_to_sources(self):
        self.assertEqual(self.export()[0], 0)
        card = self.card()
        self.assertIn("merge of a, b by `ml.data_cleaning.s08b_merge`",
                      section(card, "Version history"))
        capture = section(card, "Capture conditions")
        self.assertNotIn("No manifest given", capture)
        self.assertIn(f"- a: {self.data.sources['a'] / 'DATASET_CARD.md'}", capture)

    def test_per_source_quality_gate_tables(self):
        code, _, err = self.export(*self.named_quality())
        self.assertEqual(code, 0, err)
        quality = section(self.card(), "Quality gates")
        self.assertIn("### a\n", quality)
        self.assertIn("| tiny_boxes | warning | warn | a tiny |", quality)
        self.assertIn("### b\n", quality)
        self.assertIn("| tiny_boxes | warning | pass | b ok |", quality)
        meta = self.meta()
        self.assertEqual(meta["datasets"]["a"]["quality"]["gate_summary"]["warnings"], 1)
        self.assertIsNone(meta["quality"])

    def test_missing_source_quality_is_stated(self):
        code, _, err = self.export("--quality-dir", f"a={self.quality['a']}")
        self.assertEqual(code, 0, err)
        quality = section(self.card(), "Quality gates")
        self.assertIn("### b\n\nNo metrics.json given for b", quality)

    def test_export_meta_has_per_dataset_info(self):
        self.assertEqual(self.export()[0], 0)
        meta = self.meta()
        self.assertEqual(meta["datasets"]["a"]["profile"], "pa")
        self.assertEqual(meta["datasets"]["b"]["profile"], "pb")
        self.assertEqual(meta["datasets"]["a"]["frames"], 3)
        self.assertEqual(meta["datasets"]["b"]["status"], "pass")
        self.assertEqual(meta["datasets"]["b"]["counts"]["val"]["label_states"]["empty"], 1)
        self.assertEqual(meta["datasets"]["a"]["path"], str(self.data.sources["a"]))
        self.assertEqual(sorted(meta["configs"]), ["s08b_merge", "s10_export_card"])
        self.assertEqual(len(meta["configs"]["s08b_merge"]["sha256"]), 64)

    def test_unknown_quality_name_exits_2(self):
        code, _, err = self.export("--quality-dir", f"zzz={self.quality['a']}")
        self.assertEqual(code, 2)
        self.assertIn("zzz", err)
        self.assertFalse((self.data.dir / "export_meta.json").exists())

    def test_mixed_or_repeated_plain_quality_dirs_exit_2(self):
        plain = str(self.quality["a"])
        self.assertEqual(self.export("--quality-dir", plain, "--quality-dir", plain)[0], 2)
        self.assertEqual(self.export("--quality-dir", plain,
                                     "--quality-dir", f"b={self.quality['b']}")[0], 2)

    def test_plain_quality_dir_on_merged_keeps_one_table(self):
        code, _, err = self.export("--quality-dir", str(self.quality["a"]))
        self.assertEqual(code, 0, err)
        quality = section(self.card(), "Quality gates")
        self.assertIn("| tiny_boxes | warning | warn | a tiny |", quality)
        self.assertNotIn("### a", quality)

    def test_check_only_on_merged(self):
        before = self.data.files()
        code, out, err = self.export("--check-only", *self.named_quality())
        self.assertEqual(code, 0, err)
        self.assertEqual(self.data.files(), before)

    def test_missing_marker_names_merge_stage(self):
        (self.data.dir / MARKER).unlink()
        code, _, err = self.export()
        self.assertEqual(code, 1)
        self.assertIn("not written by s08b_merge", err)
        self.assertNotIn("s08_materialize", err)


class SingleSourceUnchangedTest(unittest.TestCase):
    """Regression: a single-source export shows no merge sections and keeps its meta keys."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Materialized(Path(self._tmp.name))

    def test_single_source_card_and_meta(self):
        code, _, err = run(self.data.dir, self.data.card)
        self.assertEqual(code, 0, err)
        card = (self.data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")
        self.assertIn("- Profile: unknown\n", card)
        self.assertIn("No manifest given (`--manifest`)", card)
        for stage in ("s00_split", "s08_materialize", "s10_export_card"):
            self.assertIn(f"| {stage} |", card)
        for text in ("s08b_merge", "| Dataset |", "### "):
            self.assertNotIn(text, card)
        self.assertIn("exported by `ml.data_cleaning.s10_export`.\n", card)
        meta = json.loads((self.data.dir / "export_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(list(meta), SINGLE_META_KEYS)

    def test_named_quality_dir_needs_a_merged_dataset(self):
        quality = write_json(Path(self._tmp.name) / "r/metrics.json", metrics(0, "ok")).parent
        code, _, err = run(self.data.dir, self.data.card, "--quality-dir", f"a={quality}")
        self.assertEqual(code, 2)
        self.assertIn("merged", err)

    def test_single_precondition_text_unchanged(self):
        errors = precondition_errors(False, MARKER, None)
        self.assertEqual(errors, [f"no {MARKER}: the dataset dir was not written by "
                                  "s08_materialize",
                                  "no leakage_report.json: run s08_materialize first"])


if __name__ == "__main__":
    unittest.main()
