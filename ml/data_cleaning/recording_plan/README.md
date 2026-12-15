# Own recordings plan

Recording plan for the team's own videos (profile `profiles/own_recordings.json`). It fills what the public datasets lack: knives (UCLM has none), night scenes, people other than UCLM's `V1`, and the short non-dangerous objects (ONP, `common/onp_objects.py`) recorded with the same gesture as a weapon.

A detailed field guide in Spanish, with every take described step by step, is in `GUIA_DE_GRABACION.md`. `shot_list.csv` lists the 152 takes with the exact file names that `s00_register` expects. Print it or carry it on a phone and fill `recorded`, `object_used` and `notes` during the session.

## Resources

- 2 people, each recording their own part alone: `V01` with phone `C01`, `V02` with phone `C02`.
- 1 replica handgun and 1 knife, shared: while one person records the `AF` takes, the other records `CU`, `ONP` and `SO`, then the replica changes hands.
- 9 short ONP objects: celular, billetera, llaves, botella, control_remoto, linterna, tarjeta, secador, taladro. The long confusers of the list (paraguas, escoba, baston, tripode) are not recorded: the thesis scope is handguns and knives.
- 4 locations on the university campus, each recorded by one person, by day and by night:

| Location | Example | Person | Split |
|---|---|---|---|
| `P001` | Building entrance or corridor | `V01` | train |
| `P002` | Open square or courtyard | `V01` | train |
| `P003` | Campus green area or walkway | `V02` | val |
| `P004` | Parking lot | `V02` | test |

The split is by location, and here also by person: no person appears in two splits. Limitations to record: only two people, and person, phone and split are tied (`V01` = `C01` = train). `V01` records more takes (both hands for `AF` and `CU`) because the own knives go mostly to train. Never record a long weapon replica: long firearms are out of scope and excluded from the public datasets (profile `excluded_labels`), and no name code or label would exclude them from the own recordings.

## Camera

The model is deployed on fixed surveillance cameras, so the phone must look like one:

- 2.5-3 m high (a 2.6 m light stand with a phone clip, a balcony, a stair or a first-floor window; a common tripod reaches only about 1.6 m).
- Tilted 30-35 degrees down, never straight down nor horizontal.
- Fixed for the whole location: same position and framing in every take. Mark the spot with tape to repeat the framing at night.
- Landscape 16:9, main lens at 1x (no wide angle, no zoom), 1080p at 30 fps, H.264 ("most compatible"), no HDR, filters or beauty mode. Lock focus and exposure by day; leave exposure automatic at night.
- At least 640x480 and 15 fps (profile acceptance).
- At night use only the existing light (street lamps, building lights): no flash or flashlight aimed at the scene. Phones have no infrared night vision: record it as a limitation.

## Block per location and lighting

| Class | Scenes | Takes `V01` | Takes `V02` |
|---|---|---|---|
| `AF` | handgun_draw, handgun_walk, handgun_aim | 6 (each scene with both hands) | 3 |
| `CU` | knife_draw, knife_walk, knife_aim | 6 (each scene with both hands) | 3 |
| `ONP` | short_confuser, one take per object, same gesture as handgun_draw | 9 | 9 |
| `SO` | empty_hands: walk and "aim" with the empty hand | 1 | 1 |
| Total | | 22 | 16 |

`aim` points at a spot outside the frame: each person records alone, so there is no second person to threaten. The ONP takes use the same gesture as the weapon on purpose: the model must learn the object, not the movement.

In every take the person walks from far (10-12 m) through medium (6-8 m) to near (3-4 m), so `distance` is `far_to_near`. The direction (front, side, back turning) rotates in `shot_list.csv`. Change clothes between locations.

Totals: 2 locations x 2 lightings x 22 takes (`V01`) + 2 x 2 x 16 (`V02`) = 152 takes (`AF` 36, `CU` 36, `ONP` 72, `SO` 8; train 88, val 32, test 32), about 38 min of video at about 15 s per take. Few `SO` takes on purpose: the background share is already above the 0-10 % target.

## File names

`<class>_C<cam>_P<location>_V<person>_T<take>.mp4`, e.g. `AF_C01_P001_V01_T001.mp4`. The take number is never reused. Lighting goes to the `lighting` column of `shot_list.csv` (day or night), not to the name.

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
