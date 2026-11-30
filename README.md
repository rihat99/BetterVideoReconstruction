# BetterVideoReconstruction

BetterVideoReconstruction (BVR) is a human motion reconstruction pipeline that turns one monocular video into, for
every person it tracks:

- an SMPL-X body trajectory in a metric world frame,
- on every frame, which of 35 named points of the body's skin touch the scene,
- the contact forces at those points and the joint torques that make the motion physically consistent.

Five models give the evidence: SAM 3 (person masks), VGGT-Omega (cameras and depth), Sapiens2 (2D keypoints),
SAM 3D Body (a body per person and frame) and GeoCalib (gravity). BVR converts the bodies to SMPL-X, fuses the depth
into a scene, sizes the world from the bodies, fits the motion to the images and the scene, reads the contacts, and
solves pose and forces together by inverse dynamics.

```text
video -> sam3 -> vggt -> sapiens -> sam3d -> smplx -> fuse -> scale -> gravity
      -> kinematics_1 -> contacts_1 -> kinematics_2 -> contacts_2 -> kindyn_1
```

## Where it fits

BVR is the reconstruction step behind [PACT](https://github.com/rihat99/PACT), a model that predicts contacts and
forces from video. [BetterParsing](https://github.com/rihat99/BetterParsing) finds and cuts the clips of
ClimbingVideos, BVR reconstructs them, and PACT trains on BVR's motion, contacts and forces. On the BEDLAM2
renders, BVR's dataset tools read the same labels off the ground truth.
[BetterContactAnnotator](https://github.com/rihat99/BetterContactAnnotator) labels contacts by hand, starting from
BVR's predictions. PACT predicts from BVR's person tracks and metric cameras, so your own video goes through BVR
first. BVR and PACT both run on [BetterRobot](https://github.com/rihat99/BetterRobot) and
[BetterHuman](https://github.com/rihat99/BetterHuman).

## Install

```bash
git clone --recurse-submodules https://github.com/rihat99/BetterVideoReconstruction.git
cd BetterVideoReconstruction
uv sync --managed-python
echo "$PWD/third_party/sam-3d-body" > "$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/sam-3d-body.pth"
```

The model steps need a CUDA GPU (the lock pins torch 2.13 with CUDA 12.9). Before the first run, point
`BETTERHUMAN_MODELS_DIR` at a folder that holds SMPL-X (`smplx/SMPLX_NEUTRAL.npz`) and the converted MHR body
(`MHR/converted/mhr_lod1.npz`), and request access to the three gated models on Hugging Face (SAM 3, VGGT-Omega,
SAM 3D Body). [`INSTALL.md`](INSTALL.md) has each step. The models under `third_party/` keep their authors' licences.

## Run a video

No sample video ships with the repository. For a video of your own, all 13 steps are:

```bash
uv run python scripts/pipeline.py --source <video.mp4> --save-dir <runs> \
    --steps sam3,vggt,sapiens,sam3d,smplx,fuse,scale,gravity,kinematics_1,contacts_1,kinematics_2,contacts_2,kindyn_1
```

The results go to `<runs>/<video stem>/`, and a folder as `--source` makes every video in it a clip. Without
`--steps` the run stops at `kinematics_1`, and PACT's prediction needs only the steps up to `scale`. All 13 steps on a
104-frame clip took 6.5 minutes on one NVIDIA RTX PRO 6000 Blackwell that another user shared. VGGT runs one forward
over the whole clip, so its memory grows by about 0.076 GB a frame (42 GB at 500 frames), and a clip longer than
`[vggt].max_frames` (500) stops at that step.

Every setting is a key of `configs/bvr.toml` ([`docs/config.md`](docs/config.md)). A stopped run resumes with
`--skip-existing`, and [`docs/pipeline.md`](docs/pipeline.md) explains the steps and the other options.

## What a run writes

Each clip's tree holds one folder per model and the fitted results in `human_optim/`. Arrays put people first and
frames second, `(P, N, ...)`. Lengths are in metres and forces in newtons.

| file | what it holds |
|---|---|
| `sam3/bboxes.npz`, `sam3/<id>/frame_*.png` | each person's box and mask on every frame |
| `geometry/transform.npz` | a metric camera per frame |
| `geocalib/gravity.npz` | the direction of gravity and the floor plane |
| `human_optim/kinematic_2.npz` | the SMPL-X bodies, `q (P, N, 211)` in the world |
| `human_optim/contacts_2.npz` | the contacts of the 35 points, `frame_contact (P, N, 35)`, with their confidence |
| `human_optim/kindyn_1.npz` | the bodies with their forces `frame_forces (P, N, 35, 3)`, joint torques and mass |

[`docs/pipeline.md`](docs/pipeline.md) lists the whole tree, and the docstring of the stage module that writes a file
lists every array in it.

## View

```bash
uv run python scripts/view_3d.py --source <video.mp4> --save-dir <runs>
```

This serves the clip at `http://localhost:8082`: the scene, the camera, the bodies, their contacts and forces, with
the video in step. `--record <file.mp4>` writes a video instead ([`docs/viewer.md`](docs/viewer.md)).

## Datasets

`bvr_datasets/` runs the same chain on measured and labelled data. It makes PACT's training labels on ClimbingVideos
and BEDLAM2. It imports LAAS Parkour and OpenCap LabValidation from their downloads and scores BVR's forces against
their force sensors. For ForceWall, a climbing wall with a force board under each hold, it builds a three-camera
ground truth. [`docs/datasets.md`](docs/datasets.md) says where each dataset comes from and how to run its tools.

## Documentation

- [`INSTALL.md`](INSTALL.md): environment, submodules, body models, model downloads.
- [`docs/pipeline.md`](docs/pipeline.md): the steps, the output tree, and how a run resumes.
- [`docs/frame_rate.md`](docs/frame_rate.md): the one frame-rate rule of every time derivative.
- [`docs/fusion.md`](docs/fusion.md) and [`docs/scale.md`](docs/scale.md): the point clouds and the metric scale.
- [`docs/fitting.md`](docs/fitting.md): the kinematic fits, their phases and every term.
- [`docs/contacts.md`](docs/contacts.md): how contact labels are read and how far to trust them.
- [`docs/forces.md`](docs/forces.md): pose and forces solved together, and `force_confidence`.
- [`docs/config.md`](docs/config.md): the config file, deltas, and which step reads which table.
- [`docs/viewer.md`](docs/viewer.md) and [`docs/datasets.md`](docs/datasets.md).
