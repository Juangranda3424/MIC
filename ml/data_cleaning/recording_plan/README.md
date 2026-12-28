# Own recordings plan

Recording plan for the team's own videos (profile `profiles/own_recordings.json`). It fills what the public datasets lack: knives (UCLM has none), people other than UCLM's `V1`, and the short non-dangerous objects (ONP, `common/onp_objects.py`) recorded with the same gesture as a weapon.

A detailed field guide in Spanish, with every take described step by step, is in [`docs/PROC/PROC-02-guia-grabacion.md`](../../../docs/PROC/PROC-02-guia-grabacion.md). `shot_list.csv` lists the 152 takes with the exact file names that `s00_register` expects. Print it or carry it on a phone and fill `recorded`, `object_used` and `notes` during the session.

## Resources

- 2 people, each recording their own part alone: `V01` with phone `C01`, `V02` with phone `C02`.
- 2 replica handguns and 2 knives, one of each per person: `V01` uses its own in train and `V02` its own in val and test, so the model is evaluated on a handgun and a knife it never saw. If `V02` cannot get a replica, its `AF` takes are skipped (the other take numbers stay; `s00_register` ignores takes not recorded) and the own val and test sets have no handguns.
- A bench, low wall or box at the middle mark of every location, to rest the weapon on in the pickup takes.
- 9 short ONP objects: celular, billetera, llaves, botella, control_remoto, linterna, tarjeta, secador, taladro. The long confusers of the list (paraguas, escoba, baston, tripode) are not recorded: the thesis scope is handguns and knives.
- 4 locations on the university campus, each recorded by one person, by day only:

| Location | Example | Person | Split |
|---|---|---|---|
| `P001` | Building entrance or corridor | `V01` | train |
| `P002` | Open square or courtyard | `V01` | train |
| `P003` | Campus green area or walkway | `V02` | val |
| `P004` | Parking lot | `V02` | test |

The split is by location, and here also by person: no person appears in two splits. Limitations to record: only two people, and person, phone and split are tied (`V01` = `C01` = train).

More people and clothes help more than more takes of the same person. The guide asks for two clothes changes per session (top layer, cap or backpack) and marks the repeated takes (the second knife round, and the second ONP round in train) as takes another person may do: a relative or friend with signed consent, with a new subject code (`V03`, `V04`, ...) in the file name and the same take number. Anyone may also cross the background without a weapon. A person who appears in `P001` or `P002` never appears in `P003` or `P004`, and the other way round, so no person is shared between train and evaluation. Never record a long weapon replica: long firearms are out of scope and excluded from the public datasets (profile `excluded_labels`), and no name code or label would exclude them from the own recordings.

## Camera

The model is deployed on fixed surveillance cameras, so the phone must look like one:

- 2.5-3 m high (a 2.6 m light stand with a phone clip, a balcony, a stair or a first-floor window; a common tripod reaches only about 1.6 m).
- Tilted 30-35 degrees down, never straight down nor horizontal.
- Fixed for the whole location: same position and framing in every take. Mark the spot with tape to repeat the framing if a take has to be redone.
- Landscape 16:9, main lens at 1x (no wide angle, no zoom), 1080p at 30 fps, H.264 ("most compatible"), no HDR, filters or beauty mode. Lock focus and exposure.
- At least 640x480 and 15 fps (profile acceptance).
- Daylight only: night scenes are out of the recording plan. Record it as a limitation.

## Block per location

| Class | Scenes | Takes `V01` | Takes `V02` |
|---|---|---|---|
| `AF` | handgun_draw, handgun_walk, handgun_aim | 6 (each scene with both hands) | 12 (each scene with both hands, twice, in another direction) |
| `AF` | handgun_pickup: the replica rests at the middle mark; the person walks in, picks it up and walks on | 1 | 1 |
| `CU` | knife_draw, knife_walk, knife_aim | 12 (each scene with both hands, twice, in another direction) | 12 (each scene with both hands, twice, in another direction) |
| `CU` | knife_pickup: the knife rests at the middle mark; the person walks in, picks it up and walks on | 1 | 2 (both hands) |
| `ONP` | short_confuser, same gesture as handgun_draw | 18 (two per object) | 9 (one per object) |
| `SO` | empty_hands: walk and "aim" with the empty hand | 1 | 1 |
| Total | | 39 | 37 |

`aim` points at a spot outside the frame: each person records alone, so there is no second person to threaten. The ONP takes use the same gesture as the weapon on purpose: the model must learn the object, not the movement. The pickup takes start with the weapon resting and nobody in the frame for 3 s, so they hold weapons that are visible but not held (about 20 s per take).

In every take the person walks from far (10-12 m) through medium (6-8 m) to near (3-4 m), so `distance` is `far_to_near`. The direction (front, side, back turning) rotates in `shot_list.csv`. Change clothes between locations and twice within each session (see the guide).

Totals: 2 x 39 + 2 x 37 = 152 takes (`AF` 40, `CU` 54, `ONP` 54, `SO` 4; train 78, val 37, test 37), about 39 min of video at about 15 s per take (20 s for the pickups). `V01` records 78 takes and `V02` 74. Few `SO` takes on purpose: the background share is already above the 0-10 % target.

### Why 152 takes

Frames are extracted at 2 fps and the object is visible for at least 5 s, so a take guarantees about 10 labelled instances.

The plan was changed from 112 takes after the first trainings (`main_1280`, three seeds, test of `merged_v1`): handgun AP50 0.495 ± 0.047, knife AP50 0.035 ± 0.011 and recall 0 for `objeto_no_peligroso`.

- Knives in train: the only surveillance-camera knives are 172 Mock Attack boxes; the other 2347 come from Sohas close-ups. `V01` now records every knife scene twice (24 takes, about 240 instances).
- Knives are the bottleneck in val and test: Mock Attack keeps 12 boxes (2 segments) in val and 24 (3 segments) in test after the long-firearm exclusion, UCLM has none and Sohas is train only. 12 own takes per split, plus 2 knife pickups, add about 140 instances each.
- Handguns: `V01` records 14 handgun takes in train, where they add the new locations. In val and test `V02` records every handgun scene twice with its own replica (12 takes plus a pickup, about 130 instances per split). The public data already gives 275 boxes in val and 571 in test (UCLM + Mock Attack, before redundancy), but only the own takes measure the deployment setting: a 1080p phone, new places, a new person and an unseen handgun.
- ONP: the inventory minimum per object is 30 instances in train and 10 in val and test (`s06_onp_inventory`). One take per object covers val and test only if the object is really visible for 5 s. Sohas does not cover any object for surveillance cameras: its boxes are about 19 times wider per side than the Mock Attack test boxes at imgsz 1280, and celular is 43 of the 54 test boxes the model missed. Every object now has 4 train takes (about 40 instances).
- Pickups: "held" was true for 94 % of the true and 97 % of the false detections, because almost every test weapon is held, so the pose rule could not be measured. Each location has a handgun and a knife pickup, and the `V02` locations a second knife pickup, so val and test hold visible weapons that are not held.

The 100-instance order of magnitude for weapons in val and test is a team criterion, not a published threshold. Takes of the same person and place are correlated: more takes do not replace more people or places.

## File names

`<class>_C<cam>_P<location>_V<person>_T<take>.mp4`, e.g. `AF_C01_P001_V01_T001.mp4`. The take number is never reused. Lighting goes to the `lighting` column of `shot_list.csv` (always `day` in this plan), not to the name.

## During the session

- Keep the object fully visible for at least 5 seconds, not a flash; a short partial occlusion (the body hiding it for a moment) is welcome.
- Fill `object_used` for every ONP take with the object key actually used (`common/onp_objects.py`, e.g. `celular`; normally the planned `object`), and leave it empty for `AF`, `CU` and `SO` takes: it is the cross-check for the CVAT review.
- If a take fails, record it again with the same name and note it; never reuse the number for another take.

## Safety and permissions

- Written permission from the university for the recordings.
- Tell campus security in advance that a replica handgun and a knife will be used, with date, time and places.
- Signed consent from both people.

## After recording

1. Copy the videos into one folder per class or keep the class prefix (the profile resolves the class from the name prefix, then the folder).
2. Register with the filled shot list: `python -m ml.data_cleaning.s00_register --profile own_recordings --input <videos> --output ml/datasets/own_recordings/interim/manifest.csv --take-objects ml/data_cleaning/recording_plan/shot_list.csv`. The manifest gains the column `onp_object` (the take's `object_used` on its video, blank for other classes). The stage exits 2 and writes nothing when an `object_used` is not a key of the list, a take is listed twice, a non-ONP take has an object or an ONP video's take has none. Takes not recorded are ignored.
3. The pipeline file already passes `s00_split/config/split_groups_own_recordings.json` to the split (`P001` and `P002` train, `P003` val, `P004` test). After the first run, freeze the test set with `python -m ml.data_cleaning.s00_split --manifest ml/datasets/own_recordings/interim/manifest.csv --config ml/data_cleaning/s00_split/config/split_groups_own_recordings.json --output ml/datasets/own_recordings/interim/split_assignment.csv --freeze` and commit the config (without `--manifest` and `--output` the stage reads and writes the UCLM files under `ml/datasets/interim`).
4. Then the ONP pre-annotation and CVAT review run like for every dataset (`run/` pauses for the review).
5. After the review, pass the manifest to the inventory: `python -m ml.data_cleaning.s06_onp_inventory --labels own=ml/datasets/own_recordings/labels/v1 --manifest own=ml/datasets/own_recordings/interim/manifest.csv ...`. Every ONP video with no reviewed instance of its declared object is listed in the summary and in `take_check.csv`: review it again in CVAT (missed object), correct `object_used` (wrong object) or finish its review (`reviewed_frames` 0).
