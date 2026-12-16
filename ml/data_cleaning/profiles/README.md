# Dataset profiles

A profile is a JSON file that holds everything dataset-specific, so the stage code stays the same for every dataset. A new dataset only needs a new profile when its layout fits the conventions below.

Use one with `--profile <name>` (a file in this folder, without `.json`) or `--profile path/to/profile.json`. The register stage defaults to `uclm`.

| Profile | Dataset |
|---|---|
| `uclm.json` | UCLM firearm-actions dataset: `<class folder>/<video_id>/video.mp4`, COCO `label.json` beside each labelled video (`image_id = source_frame + 1`). `Machine_Gun` and `Short_rifle` are excluded (`long_firearm`). |
| `own_recordings.json` | Team recordings named `<class>_C<cam>_P<location>_V<person>_T<take>.mp4`, e.g. `AF_C01_P003_V02_T004.mp4`. No labels yet. |
| `mock_attack.json` | US "Real-time gun detection in CCTV" Mock Attack subset (CC BY-NC 4.0; cite Salazar González et al., Neural Networks 2020, doi 10.1016/j.neunet.2020.09.013): flat folder of `<segment>_frame_<N>.jpg` at 2 fps with VOC xml beside each image (`input_kind: frames`). Box classes `Handgun` → `arma_de_fuego`, `Knife` → `cuchillo`; `Short_rifle` is excluded (`long_firearm`), so every frame with such a box is dropped; every segment gets `default_category` `arma_de_fuego` (an organizational tag). No location or person ids: `location_id` = camera view, `subject_id` = recording window (`FromHH-MM-SSToHH-MM-SS`). Labels: VOC xml beside each image (`voc`, `beside_image`); a segment is `accepted` only when every image has its xml. |
| `sohas.json` | Sohas weapon detection, University of Granada (OD-WeaponDetection `Sohas_weapon-Detection`, CC BY 4.0; cite Pérez-Hernández et al., Knowledge-Based Systems 2020, doi 10.1016/j.knosys.2020.105590): flat folder of close-up images with the VOC xml staged beside each image; a segment is the file-name prefix before the trailing number. `pistol` → `arma_de_fuego`, `knife` → `cuchillo`; `smartphone`, `monedero`, `tarjeta`, `billete` are `onp_native_labels` (preloaded ONP proposals). Train only (not CCTV). |

The model detects only handguns and knives: `arma_de_fuego` means handguns, and long firearm labels are listed in `excluded_labels`.

License and consent are not tracked per video nor in profiles: they are stated only in the final dataset document (dataset card).

## Fields

Validation is strict: unknown keys, missing required keys, wrong types and unsupported values stop the run (exit 2) with a message naming the field. `true`/`false` are never accepted as numbers.

| Field | Required | Meaning |
|---|---|---|
| `name` | yes | Profile name; by convention the file name without `.json`. |
| `description` | no | Free text. |
| `source` | yes | `"public"` or `"own"`; written to the manifest `source` column (`--source` overrides it). |
| `video_extensions` | yes | Non-empty list of lowercase extensions with the dot, e.g. `[".mp4", ".avi"]`. Matching ignores the file's case. |
| `video_id_rule.generic_file_stem` | yes | If a file's stem equals this value (case-insensitive), the video id is its parent folder name (`<id>/video.mp4`); otherwise the file stem. |
| `name_regex` | yes | Regex applied to the video id. Named groups `camera`, `location`, `subject` are required, `take` is optional; no other named groups. Fills `camera_id`, `location_id`, `subject_id`, `take_id` (`--name-regex` overrides it). |
| `category_map` | yes | Raw label or name code → unified category: `arma_de_fuego`, `cuchillo`, `objeto_no_peligroso` or `sin_objeto`. |
| `excluded_labels` | no | Default `{}`. Raw label (video folder / name code, or box class name) → exclusion reason, e.g. `{"Machine_Gun": "long_firearm"}`. A label is either in `category_map` or here, never both (validated, following `category_case_sensitive`). Excluded data is removed, never kept as background or negative: see "Excluded data" below. Omitted from the JSON form when empty. |
| `onp_native_labels` | no | Default `{}`. Raw box class of the dataset labels (VOC/COCO) → key of the closed non-dangerous object list (`common/onp_objects.py`), e.g. `{"smartphone": "celular", "billete": "billete"}`. These hand-labelled boxes are not imported by `s05_import_labels` as native boxes (counted as `skipped_onp_native`); `s05a_preannotate` reads them (with `--profile`, `--input`, `--manifest`) as proposals with `detector` `native` and confidence 1.0, so they appear drawn in the CVAT review and arrive only through the reviewed ONP labels. Object keys must exist in the catalog; a label cannot also be in `category_map` or `excluded_labels` (validated, following `category_case_sensitive`); needs a `labels` block. Omitted from the JSON form when empty. |
| `category_resolution` | yes | Ordered list, a subset of `"folder"` (top-level folder under the input root) and `"name_prefix"` (video id before the first `_`). The first candidate that maps wins. |
| `default_category` | no | Default `null`. A unified category given to every video for which no `category_resolution` step maps (e.g. a flat folder whose names carry no class); `source_category` still keeps the first non-blank raw candidate. With `null`, such videos stay blank (`unknown_category`). Omitted from the JSON form when `null`. |
| `category_case_sensitive` | no | Default `true`. With `false`, labels match ignoring case (keys that collide ignoring case must map to the same category). |
| `labels` | no | `null` (default) when the dataset has no labels. Video input: `{"format": "coco", "file_name": "label.json", "location": "beside_video", "frame_id_offset": 1, "coordinate_space": "declared_image_size"}` (one COCO file next to each video). Image-sequence input (`input_kind: frames`): `{"format": "voc", "location": "beside_image", "coordinate_space": "declared_image_size"}` (one `<image stem>.xml` next to each image; no `file_name`). `coco` goes only with `beside_video` and video input, `voc` only with `beside_image` and `frames` input. Sets `has_label_json` in the register (frames: `true` only when every image of the segment has its xml) and drives `s05_import_labels`. |
| `labels.frame_id_offset` | no | Default `0`. Non-negative integer: the label image id of a frame is `source_frame + frame_id_offset` (`source_frame` is 0-based). UCLM: `1`. Must be `0` with `beside_image` (the xml is found by segment and frame number `N`). |
| `labels.coordinate_space` | no | Default `"declared_image_size"`: box pixels refer to the width/height the label file declares for the image and are scaled to the extracted frame size. `"native"`: box pixels already are frame pixels (no scaling). UCLM: `declared_image_size` (verified: the declared size is the real video size, 640x480 for C1 and 1920x1080 for C2, and C2 boxes reach x+w 1918.5, y+h 1078.5). |
| `acceptance` | yes | `{"min_width": int, "min_height": int, "min_fps": number}`; videos below them are excluded (`low_resolution`, `low_fps`). |
| `input_kind` | no | Default `"video"`: the input is video files (ffprobe, ffmpeg). `"frames"`: the input is image sequences, one segment of images per "video" (no ffprobe, no ffmpeg); requires `frames`. `mock_attack` is the only shipped `frames` profile. |
| `frames` | with `frames` only | Only allowed (and required) when `input_kind` is `"frames"`: `{"file_regex": ..., "image_extensions": [...], "fps": number}`. With `"frames"`, `labels` is `null` or a `voc` / `beside_image` block, and `video_extensions` / `video_id_rule` are required but unused. |
| `frames.file_regex` | yes | Regex matched against the whole file stem. Named groups `segment` (the video id) and `frame` (digits: the frame number `N`, which becomes `source_frame`) are required; no other named groups. Example: `"^(?P<segment>.+)_frame_(?P<frame>\\d+)$"` for `Cam1-From09-23-00To10-03-25_Segment_0_x264_frame_12.jpg`. |
| `frames.image_extensions` | yes | Non-empty list of lowercase extensions with the dot, e.g. `[".jpg"]`. Matching ignores the file's case; other files (e.g. `.xml`) are ignored. |
| `frames.fps` | yes | Declared frame rate of the sequences, a number `> 0`. It is the manifest `fps` (checked against `acceptance.min_fps`), `duration_s = image count / fps` and `t_s = N / fps`. |

## Excluded data

`excluded_labels` is the only place where excluded labels are listed.

| Where the label shows | Stage | Effect |
|---|---|---|
| Video folder or name code (any `category_resolution` step; it beats a mapped label and `default_category`) | `s00_register` | The video is `excluded` with the reason as `exclusion_reason`, before any other acceptance rule, so it is never assigned to a split nor extracted. |
| The same, in a manifest `source_category` (a stale frames index) | `s05_import_labels` | Every frame of the video is `excluded`; its label file is not read. |
| A box class in the label file | `s05_import_labels` | The whole frame is `excluded`, whatever else it shows; no box is written for it. |

Later stages never use an `excluded` frame: `s06_onp_inventory` does not count it as reviewed, `s07_quality` only counts it, `s08_materialize` writes no image and no label file for it, and the dataset card states the counts. A label that appears in neither map stays an error, as before.

`s02_redundancy`, `s05a_preannotate`, `s05r_review` and `s06b_detector_recall` do not read the dataset labels, so they still process frames that `s05_import_labels` excludes later. A near-duplicate group whose representative is excluded loses its other (deselected) members too.

`s00_register` and `s05_import_labels` read the profile, so after changing `excluded_labels` run the pipeline again from `s00_register`. Datasets materialized or exported earlier are not rewritten: materialize and export them again (and merge them again).

## Add a dataset

1. Copy the closest profile to `profiles/<name>.json` and set `name` to `<name>`.
2. Adjust the extensions, the video id rule, the regex and the category map to the dataset.
3. Run the register stage on the raw videos with `--profile <name>` and check the summary (`unparsed names`, `by category`, `by exclusion_reason`).
4. Run the tests: `tests/common/test_profile.py` validates every shipped profile.

If the layout does not fit (labels in another format or folder, ids built differently), the stage code has to grow first; add the new option to `common/profile.py` with its validation and tests.
