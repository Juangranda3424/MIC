"""Register tests for image-sequence input (profile ``input_kind: frames``).

Each segment (images named ``<segment>_frame_<N>.jpg``) becomes one manifest
row; no ffprobe is involved.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ml.data_cleaning.common.profile import DatasetProfile
from ml.data_cleaning.s00_register.application.build_manifest import build_manifest
from ml.data_cleaning.s00_register.cli import main
from ml.data_cleaning.s00_register.domain.video_record import COLUMNS

FRAME_REGEX = r"^(?P<segment>.+)_frame_(?P<frame>\d+)$"
NAME_REGEX = r"^(?P<camera>Cam\d+)-(?P<location>L\d+)_(?P<subject>S\d+)$"


def frames_profile_dict(**changes) -> dict:
    """Return a valid frames profile dict (category from the top-level folder)."""
    data = {
        "name": "frames_demo",
        "source": "public",
        "video_extensions": [".mp4"],
        "video_id_rule": {"generic_file_stem": "video"},
        "name_regex": NAME_REGEX,
        "category_map": {"Handgun": "arma_de_fuego", "Empty": "sin_objeto"},
        "category_resolution": ["folder", "name_prefix"],
        "acceptance": {"min_width": 16, "min_height": 8, "min_fps": 1},
        "input_kind": "frames",
        "frames": {"file_regex": FRAME_REGEX, "image_extensions": [".jpg"], "fps": 2},
    }
    data.update(changes)
    return data


def frames_profile(**changes) -> DatasetProfile:
    return DatasetProfile.from_dict(frames_profile_dict(**changes))


def write_image(path: Path, value: int, width: int = 32, height: int = 24) -> Path:
    """Write a small RGB JPEG whose content depends on ``value``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = np.indices((height, width))
    gray = ((rows * 7 + cols * 3 + value * 37) % 256).astype(np.uint8)
    Image.fromarray(np.stack([gray] * 3, axis=-1)).save(path, quality=95)
    return path


def set_hash(paths: list[Path]) -> str:
    """Documented set hash: sha256 of the sorted per-image hex digests, one per line."""
    digests = sorted(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)
    return hashlib.sha256("".join(d + "\n" for d in digests).encode("ascii")).hexdigest()


def no_probe(path: Path, timeout: int = 30):
    raise AssertionError(f"ffprobe must not run for image input: {path}")


class _FramesCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.root = self.base / "in"
        self.root.mkdir()

    def build(self, profile: DatasetProfile | None = None, root: Path | None = None):
        profile = profile or frames_profile()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rows, stats = build_manifest(root or self.root, profile.source, profile.name_regex,
                                         probe=no_probe, profile=profile)
        self.stderr = stderr.getvalue()
        return rows, stats


class FramesRegisterTest(_FramesCase):
    def make_flat_segments(self, root: Path) -> dict[str, list[Path]]:
        """Segment A has frames 1, 2, 4 (gap at 3); segment B has frame 1; plus VOC xml."""
        made = {
            "Cam1-L1_S1": [write_image(root / f"Cam1-L1_S1_frame_{n}.jpg", n) for n in (1, 2, 4)],
            "Cam5-L2_S2": [write_image(root / "Cam5-L2_S2_frame_1.jpg", 50)],
        }
        for paths in made.values():
            for path in paths:
                path.with_suffix(".xml").write_text("<annotation/>")
        return made

    def test_one_row_per_segment_with_manifest_columns(self):
        made = self.make_flat_segments(self.root)
        rows, stats = self.build()
        self.assertEqual([r["video_id"] for r in rows], ["Cam1-L1_S1", "Cam5-L2_S2"])
        self.assertEqual(list(rows[0].keys()), COLUMNS)
        first = rows[0]
        self.assertEqual(first["rel_path"], ".")
        self.assertEqual((first["width"], first["height"]), (32, 24))
        self.assertEqual(first["fps"], 2.0)
        self.assertEqual(first["duration_s"], 1.5)  # 3 images / 2 fps
        self.assertEqual(first["codec"], "jpeg")
        self.assertEqual((first["camera_id"], first["location_id"], first["subject_id"]),
                         ("Cam1", "L1", "S1"))
        self.assertEqual(first["sha256"], set_hash(made["Cam1-L1_S1"]))
        self.assertEqual(rows[1]["duration_s"], 0.5)
        self.assertEqual(stats, {"probe_failures": 0, "unparsed": 0, "duplicates": 0})

    def test_flat_folder_without_category_is_excluded_unknown_category(self):
        self.make_flat_segments(self.root)
        rows, _ = self.build()
        self.assertEqual({(r["category"], r["status"], r["exclusion_reason"]) for r in rows},
                         {("", "excluded", "unknown_category")})
        self.assertEqual(rows[0]["source_category"], "Cam1-L1")  # name prefix kept for traceability

    def test_default_category_when_nothing_maps(self):
        self.make_flat_segments(self.root)
        rows, _ = self.build(frames_profile(default_category="arma_de_fuego"))
        self.assertEqual({(r["category"], r["status"], r["exclusion_reason"]) for r in rows},
                         {("arma_de_fuego", "pending_label", "")})
        self.assertEqual(rows[0]["source_category"], "Cam1-L1")  # raw value kept

    def test_folder_mapping_wins_over_default_category(self):
        write_image(self.root / "Empty" / "Cam1-L1_S1_frame_1.jpg", 1)
        write_image(self.root / "Cam2-L1_S1_frame_1.jpg", 2)
        rows, _ = self.build(frames_profile(default_category="arma_de_fuego"))
        by_id = {r["video_id"]: r for r in rows}
        self.assertEqual((by_id["Cam1-L1_S1"]["category"], by_id["Cam1-L1_S1"]["status"]),
                         ("sin_objeto", "accepted"))
        self.assertEqual(by_id["Cam2-L1_S1"]["category"], "arma_de_fuego")

    def test_folder_category_and_acceptance_rules_still_apply(self):
        write_image(self.root / "Empty" / "Cam1-L1_S1_frame_1.jpg", 1)
        write_image(self.root / "Handgun" / "Cam2-L1_S1_frame_1.jpg", 2)
        rows, _ = self.build()
        by_id = {r["video_id"]: r for r in rows}
        self.assertEqual(by_id["Cam1-L1_S1"]["rel_path"], "Empty")
        self.assertEqual((by_id["Cam1-L1_S1"]["category"], by_id["Cam1-L1_S1"]["status"]),
                         ("sin_objeto", "accepted"))
        # A labelled category without labels is pending, exactly as for videos.
        self.assertEqual((by_id["Cam2-L1_S1"]["category"], by_id["Cam2-L1_S1"]["status"]),
                         ("arma_de_fuego", "pending_label"))
        self.assertEqual(by_id["Cam2-L1_S1"]["has_label_json"], "false")
        low = frames_profile(acceptance={"min_width": 640, "min_height": 480, "min_fps": 1})
        self.assertEqual({r["exclusion_reason"] for r in self.build(low)[0]}, {"low_resolution"})
        slow = frames_profile(acceptance={"min_width": 16, "min_height": 8, "min_fps": 15})
        self.assertEqual({r["exclusion_reason"] for r in self.build(slow)[0]}, {"low_fps"})

    def test_segment_with_every_xml_is_labelled_with_voc_profile(self):
        made = self.make_flat_segments(self.root)
        made["Cam1-L1_S1"][1].with_suffix(".xml").unlink()  # frame 2 of segment A has no xml
        voc = {"format": "voc", "location": "beside_image"}
        rows, _ = self.build(frames_profile(default_category="arma_de_fuego", labels=voc))
        by_id = {r["video_id"]: r for r in rows}
        self.assertEqual((by_id["Cam5-L2_S2"]["has_label_json"], by_id["Cam5-L2_S2"]["status"]),
                         ("true", "accepted"))
        self.assertEqual((by_id["Cam1-L1_S1"]["has_label_json"], by_id["Cam1-L1_S1"]["status"]),
                         ("false", "pending_label"))

    def test_xml_ignored_without_labels_block(self):
        self.make_flat_segments(self.root)
        rows, _ = self.build(frames_profile(default_category="arma_de_fuego"))
        self.assertEqual({r["has_label_json"] for r in rows}, {"false"})

    def test_set_hash_is_deterministic_and_content_based(self):
        self.make_flat_segments(self.root)
        first, _ = self.build()
        self.assertEqual(first, self.build()[0])
        other = self.base / "other"
        other.mkdir()
        for n in (4, 2, 1):  # same content, created in another order
            write_image(other / f"Cam1-L1_S1_frame_{n}.jpg", n)
        self.assertEqual(self.build(root=other)[0][0]["sha256"], first[0]["sha256"])
        write_image(other / "Cam1-L1_S1_frame_2.jpg", 99)
        self.assertNotEqual(self.build(root=other)[0][0]["sha256"], first[0]["sha256"])

    def test_identical_segments_are_duplicates(self):
        for seg in ("Cam1-L1_S1", "Cam1-L1_S2"):
            write_image(self.root / f"{seg}_frame_1.jpg", 7)
        rows, stats = self.build()
        self.assertEqual([r["duplicate_of"] for r in rows], ["", "Cam1-L1_S1"])
        self.assertEqual(rows[1]["exclusion_reason"], "duplicate")
        self.assertEqual(stats["duplicates"], 1)

    def test_non_matching_images_are_warned_and_ignored(self):
        write_image(self.root / "Cam1-L1_S1_frame_1.jpg", 1)
        write_image(self.root / "stray.jpg", 2)
        write_image(self.root / "Cam1-L1_S1_frame_2.png", 3)  # extension not in the profile
        (self.root / "notes.txt").write_text("x")
        rows, _ = self.build()
        self.assertEqual([r["video_id"] for r in rows], ["Cam1-L1_S1"])
        self.assertEqual(rows[0]["duration_s"], 0.5)
        self.assertIn("WARNING: image name does not match frames.file_regex: stray.jpg", self.stderr)
        self.assertNotIn("notes.txt", self.stderr)

    def test_unreadable_image_counts_as_probe_failure(self):
        write_image(self.root / "Cam1-L1_S1_frame_1.jpg", 1)
        (self.root / "Cam1-L1_S1_frame_2.jpg").write_bytes(b"not an image")
        rows, stats = self.build()
        self.assertEqual(stats["probe_failures"], 1)
        self.assertEqual((rows[0]["width"], rows[0]["status"], rows[0]["exclusion_reason"]),
                         ("", "excluded", "unreadable"))

    def test_unparsed_segment_name_blank_metadata(self):
        write_image(self.root / "odd-name_frame_1.jpg", 1)
        rows, stats = self.build()
        self.assertEqual(stats["unparsed"], 1)
        self.assertEqual(rows[0]["camera_id"], "")


class FramesCliTest(_FramesCase):
    def test_cli_writes_manifest_without_ffprobe(self):
        write_image(self.root / "Empty" / "Cam1-L1_S1_frame_1.jpg", 1)
        profile_path = self.base / "frames_demo.json"
        profile_path.write_text(json.dumps(frames_profile_dict()), encoding="utf-8")
        output = self.base / "out" / "manifest.csv"
        before = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            code = main(["--input", str(self.root), "--output", str(output),
                         "--profile", str(profile_path)], probe=no_probe)
        self.assertEqual(code, 0)
        self.assertIn("profile: frames_demo", stdout.getvalue())
        self.assertIn("by status: {'accepted': 1}", stdout.getvalue())
        with output.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(list(rows[0].keys()), COLUMNS)
        self.assertEqual((rows[0]["video_id"], rows[0]["fps"], rows[0]["codec"]),
                         ("Cam1-L1_S1", "2.0", "jpeg"))
        self.assertEqual(sorted(p.relative_to(self.root) for p in self.root.rglob("*")), before)


class VideoInputUnchangedTest(_FramesCase):
    def test_video_profile_ignores_images_and_still_probes(self):
        from .helpers import fake_probe, make_video
        from ml.data_cleaning.common.profile import load_profile

        write_image(self.root / "Handgun" / "Cam1-L1_S1_frame_1.jpg", 1)
        make_video(self.root, "Handgun", "PAH1_C1_P1_V1_HB_1", b"a", "x")
        profile = load_profile("uclm")
        rows, stats = build_manifest(self.root, profile.source, profile.name_regex,
                                     probe=fake_probe, profile=profile)
        self.assertEqual([(r["video_id"], r["rel_path"], r["codec"]) for r in rows],
                         [("PAH1_C1_P1_V1_HB_1", "Handgun/PAH1_C1_P1_V1_HB_1/video.mp4", "h264")])
        self.assertEqual(stats["probe_failures"], 0)


if __name__ == "__main__":
    unittest.main()
