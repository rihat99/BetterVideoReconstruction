"""Write our solved foot forces in the OpenCap dataset's own OpenSim ``.mot`` layout.

The dataset states a plate measurement as a triple: a force F, a centre of pressure p
on the floor, and a free moment T about it. Our solve states a set of point forces f_i
at the contact frames r_i of a foot. The two are the same wrench written two ways,
and this script is the conversion, so our estimate can be read by anything that reads
the dataset (OpenSim's `ExternalLoads`, the paper's own scripts) and plotted against
it column for column.

The math. Our side gives the wrench directly: F = Σ f_i and M_O = Σ r_i × f_i about
the ground origin. `bvr_datasets.opencap.plates` inverts that to the triple. Its
module docstring carries the derivation, sign by sign, and the tests round-trip the
dataset's own force files through it.

Frames: our forces live in our world (VGGT's first camera), and the file wants the
OpenSim ground frame. So every point and vector is taken back through the importer's
calibration before the triple is formed: f' = Rᵀ f, r' = Rᵀ (r − t) with R, t the
`R_cam_from_mocap` of `meta.json`. Contact-frame positions r_i are the true ones,
re-posed from the saved q and betas (`frame_positions`), not the parent joint.

y0 is the floor plane the dataset itself reports (the median `ground_force_py` over
the clip's loaded samples, ≈0.006 m). Each row is written one of three ways, and the
distinction matters because our solve is not a plate and can produce a force a plate
never could:

* ‖F‖ < LOADED_N: nothing is being carried. The whole row is zeroed, which is how the
  dataset writes an unloaded plate.
* F_y > LOADED_N: the ordinary case, the inversion above.
* ‖F‖ ≥ LOADED_N but F_y ≤ LOADED_N: a real force with no vertical component to
  divide by, so the line of action never meets the floor and the COP does not exist.
  The force is kept (deleting hundreds of solved newtons would make the file disagree
  with the comparison), and the point is put at the force-weighted mean of that
  foot's own loaded contact frames, projected onto the floor plane. T_y is then the
  vertical moment left over about that point. The horizontal moment residual is
  dropped, because a plate triple has nowhere to put it, so such a row preserves the
  force and the vertical moment but not the full wrench. These rows are counted in
  `cop_undefined_rows` and printed.

Only the feet are exported: the layout has no column for a hand, and these trials
have no hand contact.

Which contact frames belong to a foot is read off their parent joint rather than
their name, exactly as the comparison's `limb_members` does. So the two cannot
disagree, and a body carrying non-limb frames (`sacrum`, `chest`, `head`) does not
trip a name rule that was written for the hands-and-feet rigs.

Output: `<run>/<clip>/human_optim/estimated_forces.mot` (19 columns at 60 Hz, the
dataset's header style) and `estimated_forces.npz` beside it, for every clip of the
run root that has a `kindyn_1.npz`.

Usage:

    uv run python bvr_datasets/opencap/export_opencap_mot.py --save-dir <run>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


from bvr import body, files, paths
from bvr.terms import objective
from bvr_datasets._rigs import LIMBS, human, limb_members
from bvr_datasets.opencap.plates import LOADED_N, cop_free_torque, vertical_free_torque
from bvr_datasets.opencap.sensor_forces import PROCESSED, world_from_mocap

# The 19 columns, in the dataset's order. R is the right foot, L the left.
COLUMNS = ["time"] + [
    f"{side}_ground_{field}"
    for side in ("R", "L")
    for field in [f"force_v{a}" for a in "xyz"]
    + [f"force_p{a}" for a in "xyz"]
    + [f"torque_{a}" for a in "xyz"]
]

# The .mot side prefix -> the limb name the force files use.
SIDES = {"R": "right_foot", "L": "left_foot"}


def plate_triple(
    force: np.ndarray, moment: np.ndarray, fallback: np.ndarray, y0: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert our foot wrench into the dataset's plate triple.

    See the module docstring for the three cases a row can fall in.

    Args:
        force: (N, 3) foot force in the OpenSim ground frame, newtons.
        moment: (N, 3) its moment about the ground origin, N·m.
        fallback: (N, 3) a point on the floor to use where no COP exists: the
            force-weighted mean of that foot's loaded contact frames
            (`foot_wrenches`).
        y0: The floor plane, metres.

    Returns:
        force: (N, 3) force, zero on unloaded rows.
        cop: (N, 3) centre of pressure.
        free_torque: (N, 3) free moment, vertical only.
        undefined: How many rows took the fallback point.
    """
    cop, torque, defined = cop_free_torque(force, moment, y0)
    carrying = np.linalg.norm(force, axis=-1) >= LOADED_N
    undefined = carrying & ~defined

    # A carried force with no vertical load: the caller's point and the vertical
    # moment about it.
    if undefined.any():
        cop[undefined] = fallback[undefined]
        torque[undefined] = vertical_free_torque(
            fallback[undefined], force[undefined], moment[undefined]
        )

    gate = (defined | undefined)[:, None]
    return force * gate, cop * gate, torque * gate, int(undefined.sum())


@torch.no_grad()
def frame_positions(kindyn: dict) -> np.ndarray:
    """Re-pose the first person's saved q at the run's contact frames.

    Args:
        kindyn: The arrays of the run's kindyn_1.npz.

    Returns:
        (N, F, 3) contact-frame world positions, float64.

    Raises:
        SystemExit: The body's contact frames differ from the run's.
    """
    names = [str(x) for x in kindyn["contact_frame_names"]]
    rig = human("cpu", names)
    if list(rig.contact_frames.names) != names:
        raise SystemExit("the body's contact frames do not match the run's")

    state = objective.posed(
        body.bake(rig, torch.as_tensor(kindyn["betas"][:1])),
        torch.as_tensor(kindyn["q"][:1]),
    )
    return body.contact_frames(state)[0, ..., :3].numpy().astype(np.float64)


def floor_y(clip: Path) -> float:
    """Read the dataset's own floor plane for a clip.

    The plane is the median COP height of both feet over the loaded samples, and 0
    when no sample is loaded.

    Args:
        clip: The processed clip folder, which holds forces.npz.
    """
    gt = np.load(clip / "forces.npz", allow_pickle=True)
    cop = np.asarray(gt["cop"], np.float64)[:, 2:]  # the two feet
    loaded = np.asarray(gt["force"], np.float64)[:, 2:, 1] > LOADED_N
    height = cop[..., 1][loaded & np.isfinite(cop[..., 1])]
    return float(np.median(height)) if height.size else 0.0


def foot_wrenches(
    kindyn: dict, rotation: np.ndarray, translation: np.ndarray, y0: float
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Sum each foot's point forces into a wrench in mocap coordinates.

    The fallback point is where that foot is pressing: the ‖f‖-weighted mean of its
    contact frames, flattened onto the floor plane. It is only used on the rare row
    whose COP does not exist (see `plate_triple`), never where the inversion applies.

    Args:
        kindyn: The arrays of the run's kindyn_1.npz.
        rotation: (3, 3) our world from the mocap frame.
        translation: (3,) our world from the mocap frame.
        y0: The floor plane, metres.

    Returns:
        By .mot side prefix: the (N, 3) force, the (N, 3) moment about the ground
        origin and the (N, 3) fallback point.

    Raises:
        SystemExit: The run has no contact frame on a foot.
    """
    members = limb_members([str(x) for x in kindyn["joint_names"]])  # LIMBS order
    parents = [int(p) for p in kindyn["contact_frame_parents"]]
    points = frame_positions(kindyn)  # (N, F, 3) our world
    forces = np.asarray(kindyn["frame_forces"][0], np.float64)  # (N, F, 3) our world
    points_mocap = (points - translation) @ rotation  # Rᵀ (r − t)
    forces_mocap = forces @ rotation  # Rᵀ f

    out = {}
    for side, limb in SIDES.items():
        joints = set(members[LIMBS.index(limb)])
        cols = [c for c, parent in enumerate(parents) if parent in joints]
        if not cols:
            raise SystemExit(f"the run has no contact frame on the {limb}")

        # The fallback point, the frames weighted by their force, on the floor.
        weight = np.linalg.norm(forces_mocap[:, cols], axis=-1)[..., None]  # (N, C, 1)
        centre = (points_mocap[:, cols] * weight).sum(1) / np.maximum(
            weight.sum(1), 1e-9
        )
        centre[:, 1] = y0

        out[side] = (
            forces_mocap[:, cols].sum(1),
            np.cross(points_mocap[:, cols], forces_mocap[:, cols]).sum(1),
            centre,
        )
    return out


def write_mot(path: Path, table: np.ndarray) -> None:
    """Write a table as a .mot in the dataset's header and column style.

    Args:
        path: The .mot to write.
        table: (N, 19) rows of time and the columns of `COLUMNS`.
    """
    header = [
        f"name {path.stem}",
        f"datacolumns {table.shape[1]}",
        f"datarows {table.shape[0]}",
        f"range {table[0, 0]:.6f} {table[-1, 0]:.6f}",
        "endheader ",
    ]

    rows = ["\t".join(f"{v:20.8f}" for v in row) + "\t" for row in table]
    lines = header + ["\t".join(COLUMNS) + "\t"] + rows
    path.write_text("\n".join(lines) + "\n")


def export(clip: Path, run_dir: Path) -> int:
    """Convert one clip's solved forces into the dataset's force-file form.

    The forces are read from `run_dir/kindyn_1.npz`, and the .mot and npz are written
    beside it.

    Args:
        clip: The processed clip folder.
        run_dir: The clip's human_optim folder in the run.

    Returns:
        The number of rows written.
    """
    kindyn = files.load_npz(run_dir / "kindyn_1.npz", "bvr-kindyn")
    rotation, translation = world_from_mocap(clip)
    y0 = floor_y(clip)
    wrenches = foot_wrenches(kindyn, rotation, translation, y0)
    fps = float(np.asarray(kindyn["fps"], np.float32))
    n_frames = len(next(iter(wrenches.values()))[0])

    # Time, then each side's force, COP and free torque, three columns each.
    columns, saved, undefined = [np.arange(n_frames) / fps], {}, {}
    for side in SIDES:
        force, moment, fallback = wrenches[side]
        *triple, undefined[SIDES[side]] = plate_triple(force, moment, fallback, y0)
        saved[SIDES[side]] = triple
        columns += [component for block in triple for component in block.T]
    table = np.stack(columns, 1)

    write_mot(run_dir / "estimated_forces.mot", table)

    np.savez(
        run_dir / "estimated_forces.npz",
        columns=np.array(COLUMNS),
        table=table.astype(np.float32),
        limbs=np.array(list(saved)),
        force=np.stack([saved[k][0] for k in saved], 1).astype(np.float32),
        cop=np.stack([saved[k][1] for k in saved], 1).astype(np.float32),
        free_torque=np.stack([saved[k][2] for k in saved], 1).astype(np.float32),
        cop_undefined_rows=np.array([undefined[k] for k in saved], np.int32),
        floor_y_m=np.float32(y0),
        fps=np.float32(fps),
        frame=np.str_("opensim_ground_y_up"),
        R_world_from_mocap=rotation.astype(np.float32),
        t_world_from_mocap=translation.astype(np.float32),
    )

    peak = {side: float(np.abs(w[0][:, 1]).max()) for side, w in wrenches.items()}
    print(
        f"{clip.name}: wrote estimated_forces.mot  ({n_frames} rows, "
        f"floor y {y0 * 1000:.1f} mm, "
        f"peak Fy R {peak['R']:.0f} N  L {peak['L']:.0f} N, COP undefined on "
        f"{undefined['right_foot']} R / {undefined['left_foot']} L rows)"
    )
    return n_frames


def main(argv: list[str] | None = None) -> int:
    """Export every processed clip that has a kindyn_1.npz in the run root.

    Args:
        argv: The command-line arguments, `sys.argv[1:]` when None.

    Returns:
        The exit code, 0.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--source", type=Path, default=PROCESSED, help="the processed clip root"
    )
    ap.add_argument("--save-dir", type=Path, required=True, help="the run root")
    args = ap.parse_args(argv)

    written = 0
    for clip in sorted(
        p
        for p in args.source.iterdir()
        if (p / "forces.npz").exists() and (p / "meta.json").exists()
    ):
        run_dir = (args.save_dir / clip.name / paths.KINDYN_1).parent
        if not (run_dir / "kindyn_1.npz").exists():
            print(f"{clip.name}: no kindyn_1.npz, skipped")
            continue

        export(clip, run_dir)
        written += 1

    print(f"\n[export_opencap_mot] {written} clip(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
