# Datasets

`bvr_datasets/` is the code around the measured and labelled datasets. It builds on `bvr` and runs the same chain;
nothing in `bvr` imports it. Each dataset is a folder with a `README.md` that says what the data is, where it lives
under `$BVR_DATA_ROOT`, and the commands. Run every command from the repository root.

| folder | what it is | what the code does |
|---|---|---|
| `examples/` | the short annotated climbing clips, `examples/data/<clip>.mp4` with a manual contact annotation `<clip>.npz` | scores a run's contact labels against the annotations |
| `bedlam2/` | BEDLAM2 synthetic renders with exact SMPL-X ground truth | imports the scenes; labels masks, floor contacts and frozen-pose forces from the ground truth (PACT's BEDLAM2 labels) |
| `climbingvideos/` | the ClimbingVideos scene corpus PACT trains on | runs any steps of the chain over the corpus; fits `[contact_confidence]`; assigns the train and test split |
| `peter/` | the climbing force rigs, a force board under each limb's hold; `climb_wall_3` is PACT's ForceWall benchmark | the recipe of the static-camera rigs; reads measured contacts from the boards; scores estimated against measured; the three-camera ground truth of climb_wall_3 |
| `parkour/` | LAAS Parkour: floor plates and an instrumented bar | imports the clips and forces; scores pose (Procrustes MPJPE) and forces, through the force-rig recipe |
| `opencap/` | OpenCap LabValidation: two floor force plates, motion capture | imports and synchronises the trials; scores ground reaction forces against the plates, through the force-rig recipe |

## The original data

The importers read each dataset as its authors distribute it, placed under `$BVR_DATA_ROOT` as below, and write
their own copy beside it. Nothing of these datasets is in the repository.

| dataset | where to get it | where it goes |
|---|---|---|
| BEDLAM2 | [bedlam2.is.tuebingen.mpg.de](https://bedlam2.is.tuebingen.mpg.de/): sign in, accept the licence, then the download page | `BEDLAM2/` |
| LAAS Parkour | [github.com/zongmianli/Parkour-dataset](https://github.com/zongmianli/Parkour-dataset) and the frames archive its README links | `Parkour-dataset/` |
| OpenCap LabValidation | `LabValidation_withVideos.zip` from [simtk.org/projects/opencap](https://simtk.org/projects/opencap) | `LabValidation_withVideos/subject<N>/` |

### BEDLAM2

Its licence does not allow redistribution, so the labels PACT trains on are made here from your own download. The
importer reads three things in `BEDLAM2/`. The first is `b2_imagedata_download/`, the folder in which you unzip
`b2_imagedata_download.zip` and run its `b2_download.sh gt` (3.7 GB) and `b2_download.sh mp4` (159 GB), which write
`<job>_gt_centersubframe_exr_meta_csv.tar.gz` and `<job>_mp4.tar` there. The second is
`bedlam2_render_database-20250318/bedlam2.sqlite`, unzipped from `bedlam2_render_database-20250318.zip`. The third is
`b2_motions_npz_training/motions_npz_training/*.npz`: make the folder `b2_motions_npz_training/` and extract
`b2_motions_npz_training.tar` inside it. The importer reads the tars as they are; nothing else needs unpacking.

### LAAS Parkour

Clone the repository into `$BVR_DATA_ROOT`, then unzip `Parkour-dataset-frames.zip` (1.38 GB) in `$BVR_DATA_ROOT`: it
unpacks into `Parkour-dataset/frames/`. The importer re-encodes the clips from these PNG frames. The repository's
`lib/video_to_frames.sh` gives the same frame count from its mp4 files, but other pixels (the mp4 files are lossy and
the script deinterlaces): 1.6 grey levels apart on average on the first frames of `kv01_PKFC`.

### OpenCap LabValidation

Subject 6 did not share videos, so the full set is `import_opencap.py --subjects 2,3,4,5,7,8,9,10,11 --trials all`:
153 trials of camera `Cam1`, of which 8 are cut into parts, 161 clips in all. The shipped "synced" videos are not
synchronised with the markers and plates: in 87 of the 161 clips the measured offset exceeds half a frame, from -26
to +44 frames (0.73 s), and the walking trials hold the largest. The importer therefore resamples the plates and
markers at each clip's measured offset, which `bvr_datasets/opencap/sync_offsets.toml` holds for all 161 clips. Its
header says how the offsets were measured and for which release of the dataset. A clip missing from the table, such
as one of another camera, stops the import. `sync_opencap.py --joints` measures a clip's offset from a run of the
force-rig recipe on it (GPU) and writes the clip's `sync.json`, which takes precedence over the table, and
`import_opencap.py --resample-only` then resamples at that offset. `bvr_datasets/opencap/README.md` has the commands.

## Scoring contacts on the example clips

```bash
uv run python bvr_datasets/examples/score_frame_contacts.py --predictions <run root> --contacts 1
```

It folds `<clip>/human_optim/contacts_<n>.npz` onto the annotated joints (hand from the palm and finger frames, foot
from the toe and ball frames, ankle from the heel, knee from the knee) and prints precision, recall and F1 per joint
and pooled, in under a second for the 13 clips. This is the contact number of the acceptance checks.

## Comparing two runs

```bash
uv run python scripts/compare_runs.py <root a> <root b> [--clips a,b] [--annotations $BVR_DATA_ROOT/examples/data]
```

It reads `kinematic_1`, `contacts_1`, `kinematic_2`, `contacts_2` and `kindyn_1` of every clip present in both roots
and prints, per clip and pooled: body-joint distance in mm, root orientation, each side's root acceleration, label
agreement and F1 between the two, each side's F1 against the annotations, and for `kindyn_1` the force difference
in body weights, support, root residual and force confidence. It reads the files through `bvr.files.load_npz`, which
reads trees of every version (an old tree's `head` as `head_top`), and poses both sides with the pipeline's body
(`bvr.body`), so it compares runs of any two versions of the code; contact frames are matched by name. Support and
root residual are each side's own, over the frames where its inverse dynamics count by today's rule (stencil tracked,
person labelled): a person without contact labels has none. The 13 example clips take about 10 s on the CPU, most of
it loading torch and the body.

## The force rigs

The climbing rigs of `peter/`, Parkour and OpenCap share one recipe: a static camera, one person, a body whose
contact frames are on the hands and feet only. `scripts/pipeline.py` runs the model steps with
`bvr_datasets/peter/configs/peter.toml` (OpenCap: `bvr_datasets/opencap/configs/opencap.toml`), and
`python -m bvr_datasets.peter.chain` runs the human steps on that body. With `--measured` the chain reads the contact
labels from the force sensors instead and writes them to a second run root beside the first
(`bvr_datasets/peter/board_contacts.md`). These datasets keep one folder per clip, and a run names a clip by its
video, so a run reads a folder of links `<clip>.mp4`; each README has the one-line loop that makes it.

## The ground truth of climb_wall_3

Three calibrated cameras filmed climb_wall_3, so its trials have a body that does not depend on one camera's depth.
`python -m bvr_datasets.peter.gt.fit_multiview` runs the human steps on a trial with the same problem, terms and
solvers as the pipeline and these differences: the keypoints and the SAM 3D Body estimate of every camera stand where
one camera's stood, each camera weighing by how well its keypoints agree; the contact labels are the boards';
nothing of the body may be behind the wall's plane; and in `kindyn_1` each limb's summed force is pulled to what its
board measured. The climber's shape is frozen, one per climber: `python -m bvr_datasets.peter.gt.shape` fits it to
their measured height and mass and the three cameras. Climber `a`'s measurements are in the code. Climber `b`'s are
private and come from `bvr_datasets/peter/gt/climbers.local.toml`, a file git ignores. The weights are the delta
`bvr_datasets/peter/gt/gt.toml`.

The run reads prepared trees (`peter/climb_wall_3_gt/human/<trial>/`: the calibrated cameras, each camera's model
outputs, the wall's cloud and plane, gravity, the boards' forces) as its upstream and writes
`<run>/<trial>/human_optim/`; `bvr_datasets/peter/README.md` has the commands. PACT's ForceWall benchmark reads
`kindyn_1.npz` (`q`, `betas`, `valid_mask`) and `contacts_1.npz` (`limb_contact`) of these trials.

The wall and the trees come from the scene scripts of `bvr_datasets/peter/gt/`, which write under a root of their own
(`<root>/scene/<set>/`, `<root>/human/<trial>/`): a people-free frame per camera, the chessboard calibration of the
three cameras, VGGT on the three stills (through the `vggt` stage's `model`), and the wall's cloud as VGGT's depth
placed by the calibrated cameras, one scale per camera measured against them (`scene_calib.npz`). `prepare_human.py`
then writes a trial's tree from its videos, the calibration (with each camera's frame lag behind `cam_left`), that
cloud and its plane, gravity and the boards. The pipeline's model steps run on each camera of the trial, and
`prepare_human.py --cam3` completes the cameras for the fit: `cam_3`, bumped between recordings, gets its pose
re-solved from the climber's keypoints triangulated by the front pair, and each camera the spread of its keypoints,
which weighs it in the fit.

## Labelling for PACT

`bedlam2/label_bedlam2.py --step masks|contacts|forces|select` writes person masks, floor contacts and the forces of
the frozen ground-truth pose beside BEDLAM2's ground truth; `climbingvideos/corpus.py --steps <steps>` runs the chain
over the corpus scenes, either into a run root of its own (`--save-dir`, the corpus is then the upstream and stays
untouched) or into the corpus's feature tree. Both write the files PACT's loaders read, with the contact frame
`head_top`.

## Tests

```bash
uv run pytest bvr_datasets -q
```

41 tests on the CPU in about 16 s, with `BETTERHUMAN_MODELS_DIR` and the data root set. Four OpenCap plate tests read
raw trials of LabValidation and fail where the data root does not hold them, as a test of a body fails without the
body models: nothing skips.
