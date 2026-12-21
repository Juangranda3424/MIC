"""Tests for the pipeline config: strict validation, path derivation, stage range, argv."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.run.pipeline import (
    NOT_BUILT,
    PACKAGE_DIR,
    PIPELINES_DIR,
    PROJECT_ROOT,
    STAGES,
    PipelineConfig,
    build_argv,
    command_line,
    derive_paths,
    load_pipeline,
    option_value,
    select_stages,
)
from ml.data_cleaning.common.profile import load_profile
from ml.data_cleaning.s00_split.adapters.json_config import load_config


def valid_dict(**changes) -> dict:
    """Return a minimal valid pipeline config with ``changes`` applied (``...`` deletes)."""
    data = {
        "name": "demo",
        "profile": "uclm",
        "raw_input": "/videos",
        "data_root": "/data",
        "labels_version": "v1",
        "dataset_name": "demo_v1",
        "card_config": "uclm",
    }
    for key, value in changes.items():
        if value is ...:
            data.pop(key, None)
        else:
            data[key] = value
    return data


class ConfigValidationTest(unittest.TestCase):
    def test_valid_config_resolves_paths(self):
        config = PipelineConfig.from_dict(valid_dict())
        self.assertEqual(config.name, "demo")
        self.assertEqual(config.raw_input, Path("/videos"))
        self.assertEqual(config.data_root, Path("/data"))
        self.assertEqual(config.card_config, PACKAGE_DIR / "s10_export/config/uclm_card.json")
        self.assertEqual(config.extra_args, {})

    def test_relative_paths_resolve_against_project_root(self):
        config = PipelineConfig.from_dict(valid_dict(raw_input="raw/videos", data_root=...))
        self.assertEqual(config.raw_input, PROJECT_ROOT / "raw/videos")
        self.assertEqual(config.data_root, PROJECT_ROOT / "ml/datasets")

    def test_unknown_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown key.*colour"):
            PipelineConfig.from_dict(valid_dict(colour="red"))

    def test_missing_raw_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "raw_input"):
            PipelineConfig.from_dict(valid_dict(raw_input=...))

    def test_placeholder_raw_input_is_rejected_with_edit_hint(self):
        with self.assertRaisesRegex(ValueError, "placeholder.*edit"):
            PipelineConfig.from_dict(valid_dict(raw_input="EDIT_ME/path/to/videos"))

    def test_shipped_own_recordings_pipeline_asks_to_edit_raw_input(self):
        with self.assertRaisesRegex(ValueError, r"placeholder.*own_recordings\.json"):
            load_pipeline("own_recordings")

    def test_invalid_names_and_types_are_rejected(self):
        bad = [valid_dict(labels_version="v 1"), valid_dict(dataset_name="../x"),
               valid_dict(name=""), valid_dict(profile=3), valid_dict(extra_args=["--x"]),
               valid_dict(extra_args={"s99_unknown": []}),
               valid_dict(extra_args={"s01_extract": "--limit 3"}),
               valid_dict(extra_args={"s01_extract": ["--limit", 3]}),
               valid_dict(card_config="no_such_card"), valid_dict(profile="no_such_profile")]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ValueError):
                PipelineConfig.from_dict(data)

    def test_onp_review_is_optional_and_resolved_like_data_root(self):
        self.assertIsNone(PipelineConfig.from_dict(valid_dict()).onp_review)
        config = PipelineConfig.from_dict(valid_dict(onp_review="ml/datasets/review/onp/v1"))
        self.assertEqual(config.onp_review, PROJECT_ROOT / "ml/datasets/review/onp/v1")
        config = PipelineConfig.from_dict(valid_dict(onp_review="/data/review/onp/v1"))
        self.assertEqual(config.onp_review, Path("/data/review/onp/v1"))

    def test_invalid_onp_review_type_is_rejected(self):
        for value in (3, "", "  ", ["/a"], None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "onp_review"):
                PipelineConfig.from_dict(valid_dict(onp_review=value))

    def test_shipped_pipelines_have_no_onp_review(self):
        for name in ("uclm", "mock_attack", "sohas"):
            with self.subTest(name=name):
                self.assertIsNone(load_pipeline(name).onp_review)
        self.assertIsNone(load_pipeline("own_recordings", raw_input="/videos").onp_review)

    def test_extra_args_are_kept_per_stage(self):
        config = PipelineConfig.from_dict(valid_dict(extra_args={"s01_extract": ["--limit", "3"]}))
        self.assertEqual(config.extra_args, {"s01_extract": ("--limit", "3")})

    def test_shipped_uclm_pipeline_loads_by_name(self):
        config = load_pipeline("uclm")
        self.assertEqual(config.name, "uclm")
        self.assertEqual(config.profile, "uclm")
        self.assertEqual(config.data_root, PROJECT_ROOT / "ml/datasets")
        self.assertEqual(config.source, PIPELINES_DIR / "uclm.json")
        self.assertEqual(config.raw_input,
                         PROJECT_ROOT / "ml/datasets/raw/Gun_Action_Recognition_Dataset")

    def test_load_pipeline_raw_input_override(self):
        self.assertEqual(load_pipeline("uclm", raw_input="/videos").raw_input, Path("/videos"))
        self.assertEqual(load_pipeline("own_recordings", raw_input="raw/own").raw_input,
                         PROJECT_ROOT / "raw/own")
        with self.assertRaisesRegex(ValueError, "placeholder"):
            load_pipeline("own_recordings")

    def test_load_by_path_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.json"
            path.write_text(json.dumps(valid_dict()), encoding="utf-8")
            self.assertEqual(load_pipeline(str(path)).name, "demo")
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not valid JSON"):
                load_pipeline(str(path))
        with self.assertRaisesRegex(ValueError, "unknown pipeline"):
            load_pipeline("no_such_pipeline")


class MockAttackPipelineTest(unittest.TestCase):
    def setUp(self):
        self.config = load_pipeline("mock_attack")
        self.paths = derive_paths(self.config.data_root, self.config.labels_version,
                                  self.config.dataset_name)

    def test_shipped_mock_attack_pipeline_has_its_own_data_root(self):
        config = self.config
        self.assertEqual(config.profile, "mock_attack")
        self.assertEqual(config.data_root, PROJECT_ROOT / "ml/datasets/mock_attack")
        self.assertEqual(config.dataset_name, "mock_attack_v1")
        self.assertEqual(config.card_config,
                         PACKAGE_DIR / "s10_export/config/mock_attack_card.json")
        self.assertNotEqual(config.data_root, load_pipeline("uclm").data_root)

    def test_argv_uses_mock_attack_configs_and_profile(self):
        def last(stage, option):
            return option_value(build_argv(stage, self.config, self.paths), option)
        self.assertEqual(last("s00_split", "--config"),
                         "ml/data_cleaning/s00_split/config/split_groups_mock_attack.json")
        self.assertEqual(
            last("s02_redundancy", "--config"),
            "ml/data_cleaning/s02_redundancy/config/redundancy_config_mock_attack.json")
        for stage in ("s00_register", "s01_extract", "s05_import_labels"):
            with self.subTest(stage=stage):
                self.assertEqual(last(stage, "--profile"), "mock_attack")
        for name in ("s00_split", "s02_redundancy"):
            self.assertTrue((PROJECT_ROOT / last(name, "--config")).is_file())

    def test_every_derived_path_is_under_the_mock_attack_root(self):
        root = PROJECT_ROOT / "ml/datasets/mock_attack"
        for stage in STAGES:
            for arg in build_argv(stage, self.config, self.paths):
                if arg.startswith(str(PROJECT_ROOT / "ml/datasets")):
                    with self.subTest(stage=stage, arg=arg):
                        self.assertTrue(Path(arg).is_relative_to(root))


class SohasPipelineTest(unittest.TestCase):
    """Sohas: train-only, isolated data_root, native ONP boxes preloaded (odd/tasks/sohas-dataset.md)."""

    def setUp(self):
        self.config = load_pipeline("sohas")
        self.paths = derive_paths(self.config.data_root, self.config.labels_version,
                                  self.config.dataset_name)

    def arg(self, stage, option):
        return option_value(build_argv(stage, self.config, self.paths), option)

    def test_shipped_sohas_pipeline_has_its_own_data_root(self):
        self.assertEqual(self.config.profile, "sohas")
        self.assertEqual(self.config.data_root, PROJECT_ROOT / "ml/datasets/sohas")
        self.assertEqual(self.config.dataset_name, "sohas_v1")
        self.assertEqual(self.config.card_config, PACKAGE_DIR / "s10_export/config/sohas_card.json")
        self.assertTrue(self.config.card_config.is_file())
        for other in ("uclm", "mock_attack"):
            self.assertNotEqual(self.config.data_root, load_pipeline(other).data_root)

    def test_split_config_sends_every_group_to_train_without_coverage(self):
        split = load_config(PROJECT_ROOT / self.arg("s00_split", "--config"))
        self.assertEqual(split.group_key, "location_id")
        self.assertFalse(split.require_category_coverage)
        self.assertEqual(set(split.split_of_group().values()), {"train"})
        self.assertIn("pistol", split.split_of_group())

    def test_quality_and_materialize_use_train_only_configs(self):
        gates = json.loads((PROJECT_ROOT / self.arg("s07_quality", "--config")).read_text())
        ids = [g["id"] for g in gates["gates"]]
        self.assertNotIn("no_empty_split", ids)
        self.assertNotIn("class_in_every_split", ids)
        self.assertIn("integrity", ids)
        materialize = json.loads(
            (PROJECT_ROOT / self.arg("s08_materialize", "--config")).read_text())
        self.assertIs(materialize["require_class_coverage"], False)

    def test_preannotate_reads_the_native_onp_boxes(self):
        self.assertEqual(self.arg("s05a_preannotate", "--profile"), "sohas")
        self.assertEqual(self.arg("s05a_preannotate", "--input"),
                         str(PROJECT_ROOT / "ml/datasets/sohas/raw/Images"))
        self.assertEqual(self.arg("s05a_preannotate", "--manifest"),
                         str(self.paths.manifest))

    def test_profile_maps_boxes_and_segments(self):
        profile = load_profile("sohas")
        self.assertEqual(profile.category_map, {"pistol": "arma_de_fuego", "knife": "cuchillo"})
        self.assertEqual(profile.onp_native_labels,
                         {"smartphone": "celular", "monedero": "billetera",
                          "tarjeta": "tarjeta", "billete": "billete"})
        regex = re.compile(profile.frames.file_regex)
        for stem, segment, frame in (("pistol_0001", "pistol", "0001"),
                                     ("KravMagaTraining0012", "KravMagaTraining", "0012"),
                                     ("pistola_z3v2_0007", "pistola_z3v2", "0007")):
            with self.subTest(stem=stem):
                match = regex.fullmatch(stem)
                self.assertEqual((match["segment"], match["frame"]), (segment, frame))


class OwnRecordingsPipelineTest(unittest.TestCase):
    def setUp(self):
        self.config = load_pipeline("own_recordings", raw_input="/videos/own")
        self.paths = derive_paths(self.config.data_root, self.config.labels_version,
                                  self.config.dataset_name)

    def split_config_arg(self):
        return option_value(build_argv("s00_split", self.config, self.paths), "--config")

    def test_shipped_own_recordings_pipeline_has_its_own_data_root(self):
        config = self.config
        self.assertEqual(config.profile, "own_recordings")
        self.assertEqual(config.data_root, PROJECT_ROOT / "ml/datasets/own_recordings")
        self.assertNotEqual(config.data_root, load_pipeline("uclm").data_root)
        self.assertNotEqual(config.data_root, load_pipeline("mock_attack").data_root)

    def test_argv_uses_the_own_recordings_split_config(self):
        self.assertEqual(self.split_config_arg(),
                         "ml/data_cleaning/s00_split/config/split_groups_own_recordings.json")

    def test_shipped_own_recordings_split_config_maps_the_phone_plan_locations(self):
        split = load_config(PROJECT_ROOT / self.split_config_arg())
        self.assertEqual(split.group_key, "location_id")
        self.assertEqual(split.split_of_group(),
                         {"P001": "train", "P002": "train", "P003": "val",
                          "P004": "test"})
        self.assertIsNone(split.frozen_test)


class PathsTest(unittest.TestCase):
    def test_paths_follow_the_stage_defaults_layout(self):
        paths = derive_paths(Path("/data"), "v2", "set_v2")
        self.assertEqual(paths.manifest, Path("/data/interim/manifest.csv"))
        self.assertEqual(paths.assignment, Path("/data/interim/split_assignment.csv"))
        self.assertEqual(paths.frames_dir, Path("/data/interim/frames"))
        self.assertEqual(paths.index, Path("/data/interim/frames_index.csv"))
        self.assertEqual(paths.redundancy, Path("/data/interim/redundancy_index.csv"))
        self.assertEqual(paths.event_windows, Path("/data/interim/event_windows.csv"))
        self.assertEqual(paths.labels_root, Path("/data/labels"))
        self.assertEqual(paths.labels_dir, Path("/data/labels/v2"))
        self.assertEqual(paths.reports_dir, Path("/data/reports/v2"))
        self.assertEqual(paths.processed, Path("/data/processed/set_v2"))
        self.assertEqual(paths.runs_dir, Path("/data/runs"))
        self.assertEqual(paths.preannotations_root, Path("/data/preannotations"))
        self.assertEqual(paths.proposals_dir, Path("/data/preannotations/v2"))
        self.assertEqual(paths.review_cvat_root, Path("/data/review/cvat"))
        self.assertEqual(paths.review_cvat_dir, Path("/data/review/cvat/v2"))
        self.assertEqual(paths.review_onp_dir, Path("/data/review/onp/v2"))


class StageRangeTest(unittest.TestCase):
    def test_default_is_every_built_stage_in_order(self):
        self.assertEqual(select_stages(), list(STAGES))
        self.assertEqual(STAGES[0], "s00_register")
        self.assertEqual(STAGES[-1], "s10_export")

    def test_onp_stages_run_after_redundancy_and_before_import_labels(self):
        self.assertEqual(STAGES, (
            "s00_register", "s00_split", "s01_extract", "s02_redundancy",
            "s05a_preannotate", "s05r_review", "s05_import_labels",
            "s07_quality", "s08_materialize", "s10_export"))

    def test_from_and_to_are_inclusive(self):
        self.assertEqual(select_stages("s02_redundancy", "s07_quality"),
                         ["s02_redundancy", "s05a_preannotate", "s05r_review",
                          "s05_import_labels", "s07_quality"])
        self.assertEqual(select_stages(start="s08_materialize"),
                         ["s08_materialize", "s10_export"])
        self.assertEqual(select_stages(end="s00_split"), ["s00_register", "s00_split"])

    def test_invalid_ranges_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown stage"):
            select_stages("s99_nope")
        with self.assertRaisesRegex(ValueError, "not built"):
            select_stages(end="s03_anonymize")
        with self.assertRaisesRegex(ValueError, "after"):
            select_stages("s07_quality", "s01_extract")

    def test_not_built_stages_have_reasons(self):
        names = [name for name, _ in NOT_BUILT]
        self.assertIn("s03_anonymize", names)
        self.assertIn("s09_augment", names)
        self.assertTrue(all(reason for _, reason in NOT_BUILT))
        self.assertFalse(set(names) & set(STAGES))


class ArgvTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = PipelineConfig.from_dict(valid_dict(data_root=str(self.root)))
        self.paths = derive_paths(self.root, "v1", "demo_v1")
        r = str(self.root)
        self.expected = {
            "s00_register": ["--input", "/videos", "--output", f"{r}/interim/manifest.csv",
                             "--profile", "uclm"],
            "s00_split": ["--manifest", f"{r}/interim/manifest.csv",
                          "--output", f"{r}/interim/split_assignment.csv"],
            "s01_extract": ["--input", "/videos", "--manifest", f"{r}/interim/manifest.csv",
                            "--assignment", f"{r}/interim/split_assignment.csv",
                            "--frames-dir", f"{r}/interim/frames",
                            "--index", f"{r}/interim/frames_index.csv",
                            "--profile", "uclm"],
            "s02_redundancy": ["--index", f"{r}/interim/frames_index.csv",
                               "--frames-dir", f"{r}/interim/frames",
                               "--output", f"{r}/interim/redundancy_index.csv"],
            "s05a_preannotate": ["--index", f"{r}/interim/frames_index.csv",
                                 "--frames-dir", f"{r}/interim/frames",
                                 "--output-dir", f"{r}/preannotations", "--version", "v1"],
            "s05r_review": ["export", "--proposals", f"{r}/preannotations/v1",
                            "--frames-dir", f"{r}/interim/frames",
                            "--output-dir", f"{r}/review/cvat", "--version", "v1"],
            "s05_import_labels": ["--input", "/videos", "--profile", "uclm",
                                  "--manifest", f"{r}/interim/manifest.csv",
                                  "--index", f"{r}/interim/frames_index.csv",
                                  "--output-dir", f"{r}/labels", "--version", "v1"],
            "s07_quality": ["--manifest", f"{r}/interim/manifest.csv",
                            "--assignment", f"{r}/interim/split_assignment.csv",
                            "--index", f"{r}/interim/frames_index.csv",
                            "--frames-dir", f"{r}/interim/frames",
                            "--labels-dir", f"{r}/labels/v1",
                            "--redundancy", f"{r}/interim/redundancy_index.csv",
                            "--output-dir", f"{r}/reports/v1"],
            "s08_materialize": ["--index", f"{r}/interim/frames_index.csv",
                                "--frames-dir", f"{r}/interim/frames",
                                "--labels-dir", f"{r}/labels/v1",
                                "--redundancy", f"{r}/interim/redundancy_index.csv",
                                "--manifest", f"{r}/interim/manifest.csv",
                                "--assignment", f"{r}/interim/split_assignment.csv",
                                "--output", f"{r}/processed/demo_v1"],
            "s10_export": ["--dataset", f"{r}/processed/demo_v1",
                           "--card-config", str(PACKAGE_DIR / "s10_export/config/uclm_card.json"),
                           "--quality-dir", f"{r}/reports/v1",
                           "--labels-dir", f"{r}/labels/v1",
                           "--manifest", f"{r}/interim/manifest.csv"],
        }

    def test_golden_argv_per_stage(self):
        self.assertEqual(set(self.expected), set(STAGES))
        for stage in STAGES:
            with self.subTest(stage=stage):
                self.assertEqual(build_argv(stage, self.config, self.paths), self.expected[stage])

    def test_overwrite_only_reaches_stages_that_support_it(self):
        supported = {"s01_extract", "s05a_preannotate", "s05r_review", "s05_import_labels",
                     "s08_materialize"}
        for stage in STAGES:
            argv = build_argv(stage, self.config, self.paths, overwrite=True)
            with self.subTest(stage=stage):
                self.assertEqual("--overwrite" in argv, stage in supported)

    def test_extra_args_are_appended_verbatim_after_overwrite(self):
        config = PipelineConfig.from_dict(valid_dict(
            data_root=str(self.root), extra_args={"s01_extract": ["--limit", "2"]}))
        argv = build_argv("s01_extract", config, self.paths, overwrite=True)
        self.assertEqual(argv[-3:], ["--overwrite", "--limit", "2"])

    def test_extract_receives_the_pipeline_profile(self):
        config = PipelineConfig.from_dict(valid_dict(data_root=str(self.root),
                                                     profile="mock_attack"))
        argv = build_argv("s01_extract", config, self.paths)
        self.assertEqual(argv[-2:], ["--profile", "mock_attack"])

    def test_event_windows_are_passed_only_when_the_file_exists(self):
        self.paths.event_windows.parent.mkdir(parents=True)
        self.paths.event_windows.write_text("video_id,start_s,end_s\n", encoding="utf-8")
        argv = build_argv("s02_redundancy", self.config, self.paths)
        self.assertEqual(argv[-2:], ["--event-windows", str(self.paths.event_windows)])

    def test_preannotate_reads_the_redundancy_index_only_when_it_exists(self):
        self.paths.redundancy.parent.mkdir(parents=True)
        self.paths.redundancy.write_text("frame_id,selected\n", encoding="utf-8")
        argv = build_argv("s05a_preannotate", self.config, self.paths, overwrite=True)
        self.assertEqual(argv, [
            "--index", str(self.paths.index), "--frames-dir", str(self.paths.frames_dir),
            "--redundancy", str(self.paths.redundancy),
            "--output-dir", str(self.root / "preannotations"), "--version", "v1",
            "--overwrite"])

    def test_review_export_is_the_export_subcommand_with_overwrite_last(self):
        argv = build_argv("s05r_review", self.config, self.paths, overwrite=True)
        self.assertEqual(argv[0], "export")
        self.assertEqual(argv[-1], "--overwrite")
        self.assertEqual(command_line("s05r_review", argv).split()[:4],
                         ["python", "-m", "ml.data_cleaning.s05r_review", "export"])

    def test_import_labels_gets_reviewed_onp_when_onp_review_is_set(self):
        config = PipelineConfig.from_dict(valid_dict(data_root=str(self.root),
                                                     onp_review="/rev/onp/v1"))
        argv = build_argv("s05_import_labels", config, self.paths, overwrite=True)
        self.assertEqual(argv, self.expected["s05_import_labels"]
                         + ["--reviewed-onp", "/rev/onp/v1", "--overwrite"])

    def test_onp_review_changes_no_other_stage_argv(self):
        config = PipelineConfig.from_dict(valid_dict(data_root=str(self.root),
                                                     onp_review="/rev/onp/v1"))
        for stage in STAGES:
            if stage != "s05_import_labels":
                with self.subTest(stage=stage):
                    self.assertEqual(build_argv(stage, config, self.paths), self.expected[stage])

    def test_command_line_is_a_python_m_call(self):
        line = command_line("s00_split", ["--manifest", "/a b/m.csv"])
        self.assertEqual(line, "python -m ml.data_cleaning.s00_split --manifest '/a b/m.csv'")


if __name__ == "__main__":
    unittest.main()


class NativeProposalsArgvTest(unittest.TestCase):
    """s05a preloads the native ONP boxes only for a profile with ``onp_native_labels``."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = derive_paths(self.root, "v1", "demo_v1")
        data = load_profile("mock_attack").to_dict()
        self.plain = self.root / "plain.json"
        self.plain.write_text(json.dumps(data))
        data["onp_native_labels"] = {"smartphone": "celular"}
        self.native = self.root / "native.json"
        self.native.write_text(json.dumps(data))

    def config(self, profile) -> PipelineConfig:
        return PipelineConfig.from_dict(valid_dict(data_root=str(self.root),
                                                   profile=str(profile)))

    def test_s05a_gets_the_profile_input_and_manifest(self):
        config = self.config(self.native)
        argv = build_argv("s05a_preannotate", config, self.paths, overwrite=True)
        self.assertEqual(argv, [
            "--index", str(self.paths.index), "--frames-dir", str(self.paths.frames_dir),
            "--output-dir", str(self.root / "preannotations"), "--version", "v1",
            "--profile", str(self.native), "--input", "/videos",
            "--manifest", str(self.paths.manifest), "--overwrite"])

    def test_extra_args_still_come_last(self):
        config = PipelineConfig.from_dict(valid_dict(
            data_root=str(self.root), profile=str(self.native),
            extra_args={"s05a_preannotate": ["--limit", "5"]}))
        argv = build_argv("s05a_preannotate", config, self.paths)
        self.assertEqual(argv[-8:], ["--profile", str(self.native), "--input", "/videos",
                                     "--manifest", str(self.paths.manifest), "--limit", "5"])

    def test_without_the_key_the_command_is_unchanged(self):
        for profile in (self.plain, "uclm", "mock_attack"):
            with self.subTest(profile=str(profile)):
                argv = build_argv("s05a_preannotate", self.config(profile), self.paths,
                                  overwrite=True)
                self.assertEqual(argv, [
                    "--index", str(self.paths.index), "--frames-dir",
                    str(self.paths.frames_dir), "--output-dir",
                    str(self.root / "preannotations"), "--version", "v1", "--overwrite"])

    def test_stages_that_do_not_read_the_profile_are_unchanged(self):
        for stage in STAGES:
            if stage in ("s00_register", "s01_extract", "s05_import_labels"):
                continue
            with self.subTest(stage=stage):
                argv = build_argv(stage, self.config(self.native), self.paths)
                self.assertEqual(
                    argv == build_argv(stage, self.config(self.plain), self.paths),
                    stage != "s05a_preannotate")
