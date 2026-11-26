# Own recordings plan

Recording plan for the team's own videos (profile `profiles/own_recordings.json`). It fills what the public datasets lack: knives (UCLM has none), more than one person (UCLM has only `V1`) and the 13 non-dangerous objects (ONP, `common/onp_objects.py`) recorded with the same gesture as a weapon.

`shot_list.csv` lists the 180 takes with the exact file names that `s00_register` expects. Print it or carry it on a phone and fill `recorded`, `object_used` and `notes` during the session.

## Resources

- 3 people: `V01`, `V02`, `V03`.
- 2 cameras recording every take at the same time: `C01` drone, `C02` phone on a tripod.
- 3 locations on the university campus, one per split (the split is by location, so a location never appears in two splits):

| Location | Example | Split |
|---|---|---|
| `P001` | Building entrance or corridor | train |
| `P002` | Open square or courtyard | val |
| `P003` | Parking lot | test |

A 4th location, if available, goes to train. All three people appear in every location: people cannot be separated by split with only three of them. Record it as a dataset limitation.

- Props: replica handguns and knives only (no long weapon replica), plus the 13 ONP objects.

## Cameras

The model is deployed on fixed surveillance cameras, so both cameras must look like one:

- Drone (`C01`): hovering, never moving during a take; 4-6 m high; tilted 30-45 degrees (never straight down); 8-15 m from the people.
- Phone (`C02`): on a tripod about 2.5 m high, fixed for the whole location.
- At least 640x480 and 15 fps (profile acceptance); 1080p at 30 fps recommended.

## Block per person and location (20 takes)

| # | Class | Scene | Action |
|---|---|---|---|
| 1 | `AF` | handgun_draw | Draw the replica from the waist, aim, put it away |
| 2 | `AF` | handgun_walk | Walk with the replica in the hand |
| 3 | `AF` | handgun_threat | Threaten a second person (empty hands) |
| 4 | `CU` | knife_draw | Take the knife out of the pocket and threaten |
| 5 | `CU` | knife_walk | Walk with the knife in the hand |
| 6 | `CU` | knife_threat | Threaten a second person (empty hands) |
| 7-15 | `ONP` | short_confuser | celular, billetera, llaves, botella, control_remoto, linterna, tarjeta, secador, taladro: same gesture as take 1 |
| 16-19 | `ONP` | long_confuser | paraguas, escoba, baston, tripode: carry on the shoulder, lower it, extend it as if aiming |
| 20 | `SO` | empty_hands | Walk and "aim" with the empty hand |

The ONP takes use the same gesture as the weapon on purpose: the model must learn the object, not the movement. The long confusers stay in the list as non-dangerous objects, although long firearms are out of scope and excluded from the public datasets (profile `excluded_labels`). Never record a long weapon replica: no name code or label would exclude it.

Rotation, already applied in `shot_list.csv`: distance (near, medium, far) and direction (front, side, back turning) shift by one position per person, so every object is recorded at three distances and from three directions. Hand: `V01` right, `V02` left, `V03` alternates.

Totals per camera: 20 takes x 3 people x 3 locations = 180 takes (`AF` 27, `CU` 27, `ONP` 117, `SO` 9), about 45 min of video at about 15 s per take. Few `SO` takes on purpose: the background share is already above the 0-10 % target.

## File names

`<class>_C<cam>_P<location>_V<person>_T<take>.mp4`, e.g. `AF_C01_P001_V01_T001.mp4`. The take number is shared by the two cameras of the same take and is never reused. Date, lighting and consent go to the manifest, not to the name.

## During the session

- One drone battery per location (about 20-25 min each): bring at least 3.
- Keep the object fully visible for several seconds, not a flash.
- Fill `object_used` for every ONP take with the object key actually used (`common/onp_objects.py`, e.g. `celular`; normally the planned `object`), and leave it empty for `AF`, `CU` and `SO` takes: it is the cross-check for the CVAT review.
- If a take fails, record it again with the same name and note it; never reuse the number for another take.

## Safety and permissions

- Written permission from the university for the drone flight and the recordings; follow the national drone regulation.
- Tell campus security in advance that replica weapons will be used, with date, time and places.
- Signed consent from every person who appears.

## After recording

1. Copy the videos into one folder per class or keep the class prefix (the profile resolves the class from the name prefix, then the folder).
2. Register with the filled shot list: `python -m ml.data_cleaning.s00_register --profile own_recordings --input <videos> --output ml/datasets/own_recordings/interim/manifest.csv --take-objects ml/data_cleaning/recording_plan/shot_list.csv`. The manifest gains the column `onp_object` (the take's `object_used` on both cameras' videos, blank for other classes). The stage exits 2 and writes nothing when an `object_used` is not a key of the list, a take is listed twice, a non-ONP take has an object or an ONP video's take has none. Takes not recorded are ignored.
3. The pipeline file already passes `s00_split/config/split_groups_own_recordings.json` to the split (`P001` train, `P002` val, `P003` test). After the first run, freeze the test set with `python -m ml.data_cleaning.s00_split --manifest ml/datasets/own_recordings/interim/manifest.csv --config ml/data_cleaning/s00_split/config/split_groups_own_recordings.json --output ml/datasets/own_recordings/interim/split_assignment.csv --freeze` and commit the config (without `--manifest` and `--output` the stage reads and writes the UCLM files under `ml/datasets/interim`).
4. Then the ONP pre-annotation and CVAT review run like for every dataset (`run/` pauses for the review).
5. After the review, pass the manifest to the inventory: `python -m ml.data_cleaning.s06_onp_inventory --labels own=ml/datasets/own_recordings/labels/v1 --manifest own=ml/datasets/own_recordings/interim/manifest.csv ...`. Every ONP video with no reviewed instance of its declared object is listed in the summary and in `take_check.csv`: review it again in CVAT (missed object), correct `object_used` (wrong object) or finish its review (`reviewed_frames` 0).
