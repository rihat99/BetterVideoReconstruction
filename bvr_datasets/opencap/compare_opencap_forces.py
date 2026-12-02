"""Our solved foot forces against the OpenCap LabValidation force plates.

Two plates under a laboratory floor, filtered and already assigned per foot, and a
calibration chain that reaches our world without a single fitted parameter
(`bvr_datasets/opencap/sensor_forces.py`). Nothing in the reconstruction ever sees a
plate, so every number below is an out-of-sample measurement of the force solve.

Per clip and pooled over all of them, both feet, over the frames the plates saw and
the reconstruction called valid:

* |F| MAE: mean absolute error of the force size, newtons, and the same for each
  component of the OpenSim ground frame (`Fx`, `Fy(up)`, `Fz`). The components say
  whether an error is a size error or a direction error, and `Fy(up)` is the vertical
  comparison: the component the plates measure best and the one that carries body
  weight.
* Fy mass-sc: the same vertical MAE after multiplying our forces by
  mass_gt / mass_ours. A sensitivity check on the body mass, not a correction: it
  says how much of the vertical error a perfectly-massed body would still have. It is
  not a rerun of the dynamics with corrected inertias, and on some clips it makes
  things worse.
* corr: correlation of the force size over time. Timing and shape, immune to a
  constant scale error.
* angle: mean angle between the two vectors on the frames where both read above
  `CONTACT_N`. Meaningful here, unlike Parkour, because the plates are in our frame.
* total err: the two feet summed as vectors, mean ‖Σours − Σplates‖, the number a
  whole-body force estimate lives on.
* share err: the load split between the two feet in percentage points, over the
  frames where the plate total clears `CONTACT_N`. Below that there is no measured
  split to compare against: normalising a zero total turns any estimate into a flat
  50 pp.
* phantom: mean of our vertical foot force over the frames where that foot's plate
  was watching and read under `plates.LOADED_N`. Support we invented: a swing foot
  the contact labels kept in contact. It never enters share err, so it gets its own
  column.
* hand |F| / hand max: mean and max size of our two hand forces. The ground truth is
  exactly zero in all four trial types, so this is pure phantom support too, and it
  moves the horizontal components of everything else.
* cop gap: distance from the plate's own centre of pressure, carried into our world,
  to our foot joint on the loaded frames. It prices the translation of the
  calibration, which no force metric and no gravity check can see (a wrong t rotates
  nothing and shifts everything). 10-30 cm is the honest foot-joint-to-COP offset plus
  reconstruction error, a metre is a broken transform.
* lin resid: the linear part of the root wrench our solve could not explain, in body
  weights. ang resid is its angular part in N·m. The two are separate because a solve
  can balance every force and still leave a moment.
* mass: our `total_mass` (baked off the SMPL-X body, never measured) over the
  subject's true `mass_kg`.
* onset Δ: how many frames after the plates our own total vertical force first
  crosses 50 N, counted from the first frame the plates were watching. This is the
  sync evidence: it is a single sharp, unambiguous event, and it only exists on the
  drop jumps, where the box phase leaves the plates unloaded until the landing. Blank
  where the clip is already loaded at its first captured frame, that is where there
  is no onset to find.
* lag: the whole-clip shift maximising the correlation of the total vertical force. A
  solver-timing diagnostic, not a sync check: it is dominated by the shape of the
  force over the whole trial, and on a periodic trial (squats, sit-to-stand) many
  shifts correlate nearly as well. n/r means the optimum sat on the ±`MAX_LAG` scan
  boundary, that is the scan resolved nothing. Use onset Δ for synchronisation.

Limb-frames the plates did not see (a drop jump's box phase, a foot standing off the
plates) are NaN in `sensor_forces.npz`. Those, and frames the reconstruction marked
invalid, drop out of every number rather than scoring as zero.

Two pooled rows, because they answer different questions: POOLED pools frames, so the
long trials dominate, and MEAN OF CLIPS weights every clip equally.

Writes `<run>/_compare/<clip>.png` (ours vs plates per foot: size and the three
components over time) and `<run>/_compare/summary.md`, for the clips of the run root
that have `human_optim/sensor_forces.npz` and `human_optim/kindyn_1.npz`.

Usage:

    uv run python bvr_datasets/opencap/compare_opencap_forces.py --save-dir <run>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

from bvr import files, paths
from bvr.terms.dynamics import GRAVITY
from bvr_datasets._rigs import LIMBS, SENSOR_FORCES, limb_members
from bvr_datasets.opencap.plates import LOADED_N

# A foot above this (N) is loaded: the threshold the peter and Parkour comparisons use.
CONTACT_N = 50.0

# Video frames the sync scan searches either way (±10 at 60 Hz is ±0.17 s).
MAX_LAG = 10

# The two feet and the two hands, as columns of the LIMBS-ordered arrays.
FEET = [LIMBS.index("left_foot"), LIMBS.index("right_foot")]
HANDS = [LIMBS.index("left_hand"), LIMBS.index("right_hand")]

# Our total vertical force must clear this (N) for the onset check to call it a
# landing.
ONSET_N = 50.0

# Okabe-Ito blue and vermillion, a colour-blind-safe pair for the two series.
COLOURS = {"ours": "#0072B2", "plates": "#D55E00"}


def limb_forces(
    kindyn: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold the first person's solved forces onto limbs, split the residual.

    The per-limb force is the solve's `contact_forces_world` folded onto each limb's
    joints, exactly as `compare_gt_contact` does it. The root residual is split: only
    `base_wrench[:3]` is a force, and a solve can balance every force and still leave
    an unexplained moment, which `base_wrench[3:]` carries.

    Args:
        kindyn: The arrays of the run's kindyn_1.npz.

    Returns:
        force: (N, 4, 3) force per limb, in LIMBS order.
        linear: (N,) linear root residual, in body weights.
        angular: (N,) angular root residual, in N·m.
    """
    members = limb_members([str(x) for x in kindyn["joint_names"]])
    forces = np.asarray(kindyn["contact_forces_world"][0], float)
    wrench = np.asarray(kindyn["base_wrench"][0], float)
    body_weight = float(np.asarray(kindyn["total_mass"], float)[0]) * GRAVITY

    return (
        np.stack([forces[:, m].sum(1) for m in members], 1),
        np.linalg.norm(wrench[:, :3], axis=-1) / body_weight,
        np.linalg.norm(wrench[:, 3:], axis=-1),
    )


def clip_series(clip: Path) -> dict[str, np.ndarray]:
    """Read one clip's plate and solved forces in the OpenSim ground frame.

    Both sides are carried back to the mocap frame (Rᵀ) rather than compared in our
    world, for two reasons. The components are then physically named (y is up, so the
    vertical comparison is simply the y column), and they are the same axes in every
    clip, so the pooled row is not an average over a dozen different camera frames.
    Every other metric here is rotation-invariant and reads the same either way.

    A frame is scored only where the plate saw the limb and the reconstruction called
    the frame valid. Everything else is NaN, which every reduction below skips.

    Args:
        clip: The clip's tree in the run root.

    Returns:
        The series `metrics` reads: the feet's (N, 2, 3) `plates`, `ours` and
        `ours_mass_scaled`, (N, 2, 3) `hands`, (N,) `linear` and `angular`
        residuals, (N, 2, 3) `cop` and `foot_joint` in our world, (N, 2)
        `captured`, and the clip's fps, masses and gravity check.
    """
    sensor = np.load(clip / SENSOR_FORCES, allow_pickle=True)
    kindyn = files.load_npz(clip / paths.KINDYN_1, "bvr-kindyn")
    plates_all = np.asarray(sensor["reaction_world"], float)  # (N, 4, 3) our world
    ours_all, linear, angular = limb_forces(kindyn)

    if len(ours_all) != len(plates_all):
        print(
            f"  {clip.name}: the plates cover {len(plates_all)} frames and the body "
            f"{len(ours_all)} — comparing the first "
            f"{min(len(plates_all), len(ours_all))}"
        )

    n = min(len(plates_all), len(ours_all))
    valid = np.asarray(kindyn["valid_mask"][0], bool)[:n]
    rotation = np.asarray(sensor["R_world_from_mocap"], float)
    joint_names = [str(x) for x in kindyn["joint_names"]]
    feet_joints = [joint_names.index(LIMBS[limb]) for limb in FEET]

    # Score only frames the plate saw and the reconstruction called valid.
    plates = np.where(valid[:, None, None], plates_all[:n, FEET], np.nan)
    seen = np.isfinite(plates)
    ours = np.where(seen, ours_all[:n, FEET], np.nan)
    mass_ours = float(np.asarray(kindyn["total_mass"], float)[0])
    mass_gt = float(np.asarray(sensor["mass_kg"], float))

    return {
        "plates": plates @ rotation,
        "ours": ours @ rotation,
        "ours_mass_scaled": ours @ rotation * (mass_gt / max(mass_ours, 1e-6)),
        # Hands are a measured zero in every one of these trials, so our hand force is
        # phantom support by construction: no plate column is needed to score it.
        "hands": np.where(valid[:, None, None], ours_all[:n, HANDS], np.nan) @ rotation,
        "linear": np.where(valid & seen.all(-1).any(-1), linear[:n], np.nan),
        "angular": np.where(valid & seen.all(-1).any(-1), angular[:n], np.nan),
        "cop": np.asarray(sensor["cop_world"], float)[:n, FEET],
        "foot_joint": np.asarray(kindyn["joints_world"][0], float)[:n, feet_joints],
        "captured": np.asarray(sensor["captured"], bool)[:n, FEET] & valid[:, None],
        "fps": float(np.asarray(sensor["video_fps"], float)),
        "mass_ours": mass_ours,
        "mass_gt": mass_gt,
        "gravity_check_deg": float(np.asarray(sensor["gravity_check_deg"], float)),
        "gravity_source": str(sensor["gravity_source"])
        if "gravity_source" in sensor
        else "?",
    }


def best_lag(ours: np.ndarray, plates: np.ndarray) -> tuple[float, float]:
    """Find the lag that best correlates our vertical force with the plates'.

    The lag maximises corr(ours[t + lag], plates[t]) within ±MAX_LAG. A positive lag
    means the plates see an event at frame t that our forces only show at t + lag. An
    optimum sitting on the scan boundary is not an optimum (the scan ran out of room)
    and comes back as NaN, which the table prints as n/r.

    Args:
        ours: (N,) our total vertical force.
        plates: (N,) the plates' total vertical force.

    Returns:
        The lag in frames and its correlation, both NaN when unresolved.
    """
    scores = {}

    for lag in range(-MAX_LAG, MAX_LAG + 1):
        if abs(lag) >= len(ours):  # no overlap left to correlate
            continue
        left = ours[max(lag, 0) : len(ours) + min(lag, 0)]
        right = plates[max(-lag, 0) : len(plates) - max(lag, 0)]
        pair = np.isfinite(left) & np.isfinite(right)
        if pair.sum() > 2 and left[pair].std() > 0 and right[pair].std() > 0:
            scores[lag] = float(np.corrcoef(left[pair], right[pair])[0, 1])

    if not scores:
        return np.nan, np.nan
    lag = max(scores, key=scores.__getitem__)
    return (np.nan, np.nan) if abs(lag) == MAX_LAG else (float(lag), scores[lag])


def onset_delay(series: dict[str, np.ndarray]) -> float:
    """Count frames from the plates' first loaded frame to ours (sync check).

    Both onsets are searched from the first frame the plates were watching, so a drop
    jump's unmeasured box phase does not count as "unloaded". NaN where the clip is
    already loaded there: without an unloaded run first, there is no onset to time.

    Args:
        series: The series of `clip_series`.
    """
    watching = series["captured"].all(1)
    if not watching.any():
        return np.nan

    start = int(np.argmax(watching))
    plate_up = np.nan_to_num(series["plates"][..., 1]).sum(1) > ONSET_N
    ours_up = np.nan_to_num(series["ours"][..., 1]).sum(1) > ONSET_N
    if plate_up[start] or not plate_up[start:].any() or not ours_up[start:].any():
        return np.nan
    return float(np.argmax(ours_up[start:]) - np.argmax(plate_up[start:]))


def metrics(series: dict[str, np.ndarray]) -> dict[str, float]:
    """Compute every scalar of the table for one clip, or one pooled stack.

    Args:
        series: The series of `clip_series`, or several stacked along time.

    Returns:
        The table's columns by name.
    """
    plates, ours, hands = series["plates"], series["ours"], series["hands"]
    measured, solved = np.linalg.norm(plates, axis=-1), np.linalg.norm(ours, axis=-1)
    both = (measured > CONTACT_N) & (solved > CONTACT_N)  # NaN compares False
    cos = (plates * ours).sum(-1)[both] / (measured[both] * solved[both])
    pair = np.isfinite(measured) & np.isfinite(solved)
    full = np.isfinite(measured).all(1)  # both feet measured

    # A share is only defined where there is a measured total to share out. Below that,
    # normalising zero would score any estimate at a flat 50 pp.
    split = full & (np.linalg.norm(np.nan_to_num(plates).sum(1), axis=-1) > CONTACT_N)
    share = lambda f: f / np.maximum(f.sum(1, keepdims=True), 1e-6)  # noqa: E731

    # Support we invented: our vertical force on a foot the plates were watching and
    # found unloaded. Scored on the plate's own vertical reading, not on |F|.
    quiet = series["captured"] & (np.nan_to_num(plates[..., 1]) < LOADED_N)
    hand_size = np.linalg.norm(hands, axis=-1)
    lag, lag_corr = best_lag(
        np.nan_to_num(ours[..., 1], nan=np.nan).sum(1), plates[..., 1].sum(1)
    )

    return {
        "frames": float(np.isfinite(measured).any(1).sum()),
        "|F| MAE [N]": float(np.nanmean(np.abs(solved - measured))),
        "Fx MAE [N]": float(np.nanmean(np.abs(ours[..., 0] - plates[..., 0]))),
        "Fy(up) MAE [N]": float(np.nanmean(np.abs(ours[..., 1] - plates[..., 1]))),
        "Fz MAE [N]": float(np.nanmean(np.abs(ours[..., 2] - plates[..., 2]))),
        "Fy mass-sc [N]": float(
            np.nanmean(np.abs(series["ours_mass_scaled"][..., 1] - plates[..., 1]))
        ),
        "corr |F|": (
            float(np.corrcoef(solved[pair], measured[pair])[0, 1])
            if pair.sum() > 2
            else np.nan
        ),
        "angle [deg]": (
            float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())
            if cos.size
            else np.nan
        ),
        "total err [N]": float(
            np.nanmean(np.linalg.norm(ours[full].sum(1) - plates[full].sum(1), axis=-1))
        ),
        "share err [pp]": (
            float(
                100 * np.nanmean(np.abs(share(solved[split]) - share(measured[split])))
            )
            if split.any()
            else np.nan
        ),
        "phantom [N]": float(np.nanmean(ours[..., 1][quiet]))
        if quiet.any()
        else np.nan,
        "hand |F| [N]": float(np.nanmean(hand_size)),
        "hand max [N]": float(np.nanmax(hand_size))
        if np.isfinite(hand_size).any()
        else np.nan,
        "cop gap [m]": float(
            np.nanmedian(
                np.where(
                    measured > CONTACT_N,
                    np.linalg.norm(series["cop"] - series["foot_joint"], axis=-1),
                    np.nan,
                )
            )
        ),
        "lin resid [BW]": float(np.nanmedian(series["linear"])),
        "ang resid [N·m]": float(np.nanmedian(series["angular"])),
        "mass ours/gt": series["mass_ours"] / max(series["mass_gt"], 1e-6),
        "onset Δ [fr]": onset_delay(series),
        "lag [fr]": lag,
        "lag corr": lag_corr,
    }


# Metrics that mean something for one foot. The rest describe the pair or the body.
FOOT_KEYS = [
    "frames",
    "|F| MAE [N]",
    "Fx MAE [N]",
    "Fy(up) MAE [N]",
    "Fz MAE [N]",
    "corr |F|",
    "angle [deg]",
    "phantom [N]",
    "cop gap [m]",
]

# Quantities that are per-clip by nature and cannot be formed by concatenating clips:
# a mass ratio is per subject, and a lag or an onset needs one unbroken time axis.
PER_CLIP_ONLY = ["mass ours/gt", "onset Δ [fr]", "lag [fr]", "lag corr"]


def per_foot(series: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Compute the single-foot metrics of `FOOT_KEYS` on each foot alone.

    Args:
        series: The series of `clip_series`.

    Returns:
        The metrics by foot name.
    """
    columns = ("plates", "ours", "ours_mass_scaled", "cop", "foot_joint", "captured")
    return {
        LIMBS[limb]: {
            k: v
            for k, v in metrics(
                {**series, **{c: series[c][:, i : i + 1] for c in columns}}
            ).items()
            if k in FOOT_KEYS
        }
        for i, limb in enumerate(FEET)
    }


def plot(clip: str, series: dict[str, np.ndarray], path: Path) -> None:
    """Plot ours against the plates, per foot, over time.

    The panels are the force size and the three ground components.

    Args:
        clip: The clip name, for the title.
        series: The series of `clip_series`.
        path: The PNG to write.
    """
    plates, ours = series["plates"], series["ours"]
    time = np.arange(len(plates)) / series["fps"]
    panels = [
        ("|F|", np.linalg.norm(plates, axis=-1), np.linalg.norm(ours, axis=-1)),
        *(
            (f"F{a}", plates[..., k], ours[..., k])
            for k, a in enumerate(("x", "y (up)", "z"))
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(15.0, 5.4), sharex=True)
    for row, limb in enumerate(FEET):
        for col, (label, measured, solved) in enumerate(panels):
            axis = axes[row, col]
            axis.axhline(0.0, color="0.85", lw=0.8)
            # The plates run thick underneath, so a perfect match still shows both
            # series.
            axis.plot(
                time, measured[:, row], color=COLOURS["plates"], lw=2.6, label="plates"
            )
            axis.plot(time, solved[:, row], color=COLOURS["ours"], lw=1.3, label="ours")
            axis.grid(True, color="0.92", lw=0.6)
            axis.set_axisbelow(True)

            if row == 0:
                axis.set_title(f"{label} [N]", fontsize=10)
            if row == 1:
                axis.set_xlabel("time [s]", fontsize=9)
            if col == 0:
                axis.set_ylabel(LIMBS[limb].replace("_", " "), fontsize=10)

    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(
        f"{clip} — solved foot forces vs the plates (OpenSim ground frame)", fontsize=11
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def cell(key: str, value: float) -> str:
    """Format one table cell.

    An unresolved lag reads n/r, and a quantity with no value reads —.

    Args:
        key: The column name.
        value: The cell's value.
    """
    if key == "lag [fr]" and not np.isfinite(value):
        return "n/r"
    if not np.isfinite(value):
        return "—"

    if key == "frames":
        return f"{value:.0f}"
    return f"{value:+.0f}" if key in ("lag [fr]", "onset Δ [fr]") else f"{value:.3f}"


def table(rows: dict[str, dict[str, float]]) -> list[str]:
    """Render rows of metrics as a Markdown table, one column per metric.

    Args:
        rows: The metrics, by row name.

    Returns:
        The table's lines.
    """
    keys = list(next(iter(rows.values())))
    out = [
        "| clip | " + " | ".join(k.replace("|", "\\|") for k in keys) + " |",
        "|" + "---|" * (len(keys) + 1),
    ]

    for name, values in rows.items():
        out.append(f"| {name} | " + " | ".join(cell(k, values[k]) for k in keys) + " |")
    return out


def main(argv: list[str] | None = None) -> int:
    """Compare every clip of the run root that has both files, write a summary.

    Args:
        argv: The command-line arguments, `sys.argv[1:]` when None.

    Returns:
        The exit code: 1 when no clip has both files, else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save-dir", type=Path, required=True, help="the run root")
    args = ap.parse_args(argv)

    clips = [
        c
        for c in sorted(args.save_dir.iterdir())
        if c.is_dir()
        and not c.name.startswith("_")
        and (c / SENSOR_FORCES).exists()
        and (c / paths.KINDYN_1).exists()
    ]
    if not clips:
        print(
            f"[compare_opencap] no clip under {args.save_dir} has both "
            f"{SENSOR_FORCES} and {paths.KINDYN_1}"
        )
        return 1

    compare_dir = args.save_dir / "_compare"
    compare_dir.mkdir(parents=True, exist_ok=True)

    # One row per clip, with its plot and its per-foot metrics printed.
    rows, pooled = {}, []
    for clip in clips:
        series = clip_series(clip)
        pooled.append(series)
        rows[clip.name] = metrics(series)
        plot(clip.name, series, compare_dir / f"{clip.name}.png")

        print(
            f"\n{clip.name}  ({len(series['plates'])} frames, "
            f"mass {series['mass_ours']:.1f} kg ours "
            f"vs {series['mass_gt']:.1f} kg dataset, "
            f"gravity check {series['gravity_check_deg']:.1f} deg vs "
            f"{series['gravity_source']}, "
            f"{int((~series['captured']).sum())} unseen foot-frames)"
        )
        for name, values in {"both feet": rows[clip.name], **per_foot(series)}.items():
            print(f"  {name:12s}" + "".join(f" {k}={v:.3f}" for k, v in values.items()))

    # The two pooled rows: frames of every clip stacked, and the mean of the clips.
    stacked = {
        key: np.concatenate([s[key] for s in pooled])
        for key in (
            "plates",
            "ours",
            "ours_mass_scaled",
            "hands",
            "linear",
            "angular",
            "cop",
            "foot_joint",
            "captured",
        )
    }
    rows["POOLED"] = metrics({**stacked, "mass_ours": 1.0, "mass_gt": 1.0})

    # See the constant: these are not formable by pooling.
    for key in PER_CLIP_ONLY:
        rows["POOLED"][key] = np.nan
    rows["MEAN OF CLIPS"] = {
        k: float(np.nanmean([rows[c.name][k] for c in clips]))
        if np.isfinite([rows[c.name][k] for c in clips]).any()
        else np.nan
        for k in rows["POOLED"]
    }

    for name in ("POOLED", "MEAN OF CLIPS"):
        print(f"\n{name}" + "".join(f" {k}={v:.3f}" for k, v in rows[name].items()))

    lines = [
        "# OpenCap LabValidation — solved foot forces vs the plates "
        f"({len(clips)} clips, run `{args.save_dir}`)",
        "",
        *table(rows),
        "",
        f"Both feet pooled, vectors in the OpenSim ground frame (y up), "
        f"over the frames "
        f"the plates saw and the reconstruction called valid. Angle over frames where "
        f"both read above {CONTACT_N:.0f} N; `share err` over frames where the plate "
        f"total does. `phantom` is our own vertical force on a foot the plates were "
        f"watching and found unloaded, and `hand |F|`/`hand max` are our hand forces, "
        f"whose ground truth is zero in all four trials — "
        f"both are support we invented. "
        f"`cop gap` is the plate COP to our foot joint, which prices the calibration's "
        f"translation (nothing else here can see it). `Fy mass-sc` is the vertical MAE "
        f"after scaling our forces by `mass_gt / mass_ours` — "
        f"a sensitivity check on the "
        f"body mass, not a rerun of the dynamics. **`onset Δ` is the synchronisation "
        f"evidence** — frames between the plates' first loaded frame and ours, counted "
        f"from the first frame the plates were watching, "
        f"and blank where the clip starts "
        f"already loaded. `lag` is a whole-clip solver-timing diagnostic, NOT a sync "
        f"check: `n/r` means its optimum sat on the ±{MAX_LAG} scan boundary "
        f"and resolved "
        f"nothing. POOLED pools frames, so the long trials dominate; MEAN OF CLIPS "
        f"weights every clip equally.",
        "",
    ]
    (compare_dir / "summary.md").write_text("\n".join(lines))
    print(f"\n[compare_opencap] -> {compare_dir}/summary.md  and {len(clips)} PNG(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
