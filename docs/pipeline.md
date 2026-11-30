# The pipeline

A run takes videos and writes one tree per clip, `<save-dir>/<stem>/`. It is a chain of 13 steps that meet only
through the files of that tree. The table `bvr.run.STEPS` is the one place that says, for each step, its module, the
config tables it reads, and the files it reads and writes.

## The steps

| step | module (`bvr/stages/`) | what it does | writes |
|---|---|---|---|
| `sam3` | `track_sam3` | finds the people on frame 0 from a text prompt (or a prompts file of boxes, masks or points) and tracks their masks | `sam3/` |
| `vggt` | `estimate_camera_vggt` | one forward of VGGT-Omega over the clip: a camera and a depth map per frame, right up to one unknown scale | `vggt/` |
| `sapiens` | `estimate_sapiens` | Sapiens2 keypoints in every person's box | `sapiens/pose.npz` |
| `sam3d` | `estimate_body_sam3d` | SAM 3D Body: an MHR body per person and frame, with VGGT's intrinsics | `sam3d/params.npz` |
| `smplx` | `convert_mhr_to_smplx` | fits SMPL-X to each MHR body, frame by frame | `sam3d/smplx_params.npz` |
| `fuse` | `fuse_geometry` | the depth maps as one static scene cloud and per-frame human points, still up to scale | `geometry/fused/` |
| `scale` | `estimate_scale` | reads the metric scale off the bodies, seats the bodies on their depth, writes the metric world | `geometry/*.npz` |
| `gravity` | `estimate_gravity` | the direction of gravity, from GeoCalib or the floor under the filming camera | `geocalib/gravity.npz` |
| `kinematics_1` | `refine_kinematics` | fits every body trajectory to the keypoints, the depth points and the scene | `human_optim/kinematic_1.npz` |
| `contacts_1` | `estimate_contacts` | which contact frames touch the scene, and how far to trust each label | `human_optim/contacts_1.npz` |
| `kinematics_2` | `refine_kinematics` | pulls each labelled contact onto the wall the camera sees there | `human_optim/kinematic_2.npz` |
| `contacts_2` | `estimate_contacts` | the contact readout again, on the seated bodies | `human_optim/contacts_2.npz` |
| `kindyn_1` | `solve_dynamics` | pose and contact forces solved together by inverse dynamics | `human_optim/kindyn_1.npz` |

The default chain, `[run].steps`, ends at `kinematics_1`; `--steps` runs any of the 13 in this order. The steps
`sam3`, `vggt`, `sapiens`, `sam3d` and `gravity` each import their own third-party model, and only they do; code
that needs VGGT on images other than a clip's frames calls `estimate_camera_vggt.model`. `fuse` and `scale` are in
[`fusion.md`](fusion.md) and [`scale.md`](scale.md), the two kinematic steps in [`fitting.md`](fitting.md), the
contact steps in [`contacts.md`](contacts.md), `kindyn_1` in [`forces.md`](forces.md). The output tree below lists
the files; the docstring of each stage module lists every array it writes.

Every step is multi-person: from `sapiens` on, arrays are `(P, N, ...)` with `object_ids (P,)`, the SAM 3 objects,
and `valid_mask (P, N)`. The body is BetterHuman's neutral SMPL-X with 10 shape coefficients
and 35 contact frames (`bvr.body`): named points of the skin whose z axis is the outward normal there. A person
without a tracked frame or without keypoints is written to the body files as they came, not fitted.

## The output tree

Frame `k` of every file is the `k`-th decoded frame of the video. People are stacked first, frames second,
`(P, N, ...)`, with `object_ids (P,)` and `valid_mask (P, N)` (the frames a person is tracked on). Lengths are in
metres, forces in newtons, rotations as quaternions `[qx, qy, qz, qw]`. Every npz names its `format` and
`format_version` (`bvr.files.FORMATS`), and the docstring of the stage module that writes it lists every array.

```text
<save-dir>/<clip>/
  sam3/bboxes.npz           bboxes_per_obj (P, N, 4) in pixels, object_ids, labels, the video size
  sam3/<id>/frame_*.png     each person's mask per frame; mask_overlay.mp4 beside them
  vggt/camera.npz           a camera per frame: extrinsics, intrinsics, up to scale
  vggt/depth/frame_*.npz    depth and its confidence per frame
  sapiens/pose.npz          keypoints (P, N, 308, 2) in pixels (Goliath-308), keypoint_scores; overlay/pose.mp4
  sam3d/params.npz          the MHR body per person and frame: mhr_model_params (204), shape_params (45), pred_cam_t
  sam3d/overlay.mp4         the fitted bodies over the video
  sam3d/smplx_params.npz    SMPL-X fitted to each MHR body: betas (10), poses, transl in the camera frame, fit_error
  geometry/fused/           the point clouds up to scale (transform.npz, scene.npz, human.npz)
  geometry/transform.npz    metric cameras: extrinsics (T, 4, 4) camera from world, intrinsics_px_orig, fps
  geometry/scene.npz        the static scene: points (M, 3), colors, confidence, normals
  geometry/human.npz        each person's depth points per frame: points, frame_id, obj_id
  geometry/scale.npz        the metric factor, its per-frame readings, smear_median
  geometry/prefit.npz       the bodies the scale step seated on their depth (SMPL-X, camera frame)
  geocalib/gravity.npz      gravity_world (3,), source (geocalib, ground or fallback_down), the floor plane
  human_optim/kinematic_1.npz   body file: q (P, N, 211) in the world, the classic SMPL-X fields, drift_pre
  human_optim/contacts_1.npz    frame_contact (P, N, 35), each witness's labels, label confidence, quality_flag
  human_optim/kinematic_2.npz   body file: the bodies seated on the contacts of contacts_1
  human_optim/contacts_2.npz    as contacts_1, read on kinematic_2
  human_optim/kindyn_1.npz      body file with frame_forces (P, N, 35, 3), joint_torques, base_wrench,
                                total_mass, gravity_world, force_confidence (P, N)
  manifests/<step>.json     written last: status, config, code, environment, inputs and outputs with checksums
  logs/<step>.log           the step's debug log
<save-dir>/_trash/          what a rerun replaced, per clip and step; nothing is deleted
<save-dir>/_runs/           the uncommitted diff of the code that ran, once per code state
```

A body file holds `q (P, N, 211)`: per person and frame the root pose `[tx, ty, tz, qx, qy, qz, qw]` in the world
and 51 joint quaternions, which BetterHuman poses; beside it the same bodies as the classic SMPL-X fields (`betas`,
`global_orient`, `body_pose`, `left_hand_pose`, `right_hand_pose`, `transl`), `joint_names`, `parents` and
`contact_frame_names`. `bvr.files.load_npz` also reads trees written before the files carried a `format`, which call
the contact frame `head_top` by the name `head`.

## How a run works

- One process per step over all its clips (`bvr.run.chain`), so a model or the body loads once per step and its
  memory is gone before the next. The process applies `[run]`: device, torch and OpenCV thread caps, the seed, and
  with `[run].deterministic = true` deterministic torch algorithms (bit-identical reruns, 15 to 20 % slower).
- A step writes its files whole or not at all: an npz goes to a temporary name and is renamed, a folder is written as
  `<name>.staging` and renamed (`bvr.files`).
- The manifest `<clip>/manifests/<step>.json` is written last. It records the status (`complete` or `failed`, with
  the error), the config tables the step read, the commit and a checksum of any uncommitted diff, the environment
  (python, torch, CUDA, the lock, the commits of BetterRobot, BetterHuman and the submodules), the device, the seed,
  every input and output with a checksum, the seconds and the peak GPU memory. The step's debug log is
  `<clip>/logs/<step>.log`.
- A clip that fails is data: its manifest says `failed`, the other clips go on, the later steps skip it, and the
  exit code is 1. After each step the chain counts a clip done only if its manifest vouches for this run, as
  `--skip-existing` checks below: a stage process that dies before writing one (at its model load, or killed) leaves
  an older run's manifest behind, and the clip counts as failed.
- A rerun first moves what it replaces (the step's outputs and manifest) to `<save-dir>/_trash/<clip>/<step>_<time>/`.
  Nothing is deleted; empty that folder yourself.

## Resume, upstream, shards

- `--skip-existing` skips a step for a clip while its manifest says `complete` and the config tables it read, the
  code (commit and uncommitted diff), the commits of BetterRobot and BetterHuman, the checksum of `uv.lock` and the
  checksums of its inputs are unchanged; the log says which of them changed otherwise. So a new commit, here or of a
  library, reruns every step. A tree written before the rebuild has no manifests: its
  files are valid inputs, never completed steps.
- `--upstream <root>` makes a step read an input it does not find in `<save-dir>/<clip>/` from `<upstream>/<clip>/`
  (`bvr.paths.Clip.find`); outputs always go to `--save-dir`, and the manifest records where each input came from.
  This is how a second run of some steps sits beside the first without copying it:

  ```bash
  uv run python scripts/pipeline.py --source <videos> --save-dir <new root> --upstream <old root> \
      --steps kinematics_1,contacts_1,kinematics_2,contacts_2,kindyn_1 --config <delta.toml>
  ```

- `--shard i/n` takes every n-th clip from the i-th, so n runs on n GPUs fill one root.
- `--dry-run` logs the command of each step and runs nothing.
- A step alone is `python -m bvr.stages.<module> --source <videos> --save-dir <root>` with the same `--config`,
  `--upstream` and `--skip-existing`, `--clips a,b` for some clips, and `--step` for the two modules that serve two
  steps (`refine_kinematics`, `estimate_contacts`).

## What a step costs

Measured on one clip of 104 frames and one person, the 13 steps from the video, on a GPU another user shared: wall
time inside each step without the model load (from the manifests), and torch's peak allocation.

| step | s | GPU | step | s | GPU |
|---|---|---|---|---|---|
| `sam3` | 9.8 | 8.5 GB | `gravity` | 5.1 | |
| `vggt` | 10.6 | 12.2 GB | `kinematics_1` | 20.1 | 1.0 GB |
| `sapiens` | 49.9 | 10.3 GB | `contacts_1` | 3.2 | |
| `sam3d` | 94.5 | 3.5 GB | `kinematics_2` | 13.2 | |
| `smplx` | 10.6 | | `contacts_2` | 3.6 | |
| `fuse` | 2.8 | | `kindyn_1` | 8.0 | |
| `scale` | 8.9 | | whole job | 387 | |

VGGT's memory grows with the frame count: it runs one forward over the clip (the authors' code, unchanged), and
`[vggt].mode = "balanced"` keeps about 1024 tokens a frame at any aspect ratio. Torch's peak allocation is 4.3 GB plus
0.076 GB per frame:

| frames | 104 | 250 | 471 | 500 | 750 | 1000 |
|---|---|---|---|---|---|---|
| peak allocation | 12.2 GB | 22.9 GB | 39.3 GB | 42.2 GB | 61.1 GB | 80.1 GB |
| forward | 5 s | 20 s | 62 s | 72 s | 163 s | 280 s |

A 96 GB card holds about 1150 frames, a 48 GB card about 560. `nvidia-smi` shows more while the card has room (62 GB
at 471 frames): blocks the allocator keeps cached and gives back under pressure.
