"""What measured contacts buy: the board-labelled chain against the estimated one.

Two runs of a rig run the same steps with the same weights and differ in one thing —
where the contact labels came from. The ``--estimated`` run estimated them from the video;
the ``--measured`` run read them off the force boards (``bvr_datasets/peter/chain.py --measured``,
``bvr_datasets/peter/board_contacts.md``). Every clip's boards are also the force ground truth, and
neither run is supervised on them, so the comparison is honest for both.

Two tables, pooled over every clip of both runs and its four limbs:

* **contacts** — how well the estimated labels agree with the boards (the error the
  second table prices), per limb and pooled.
* **forces** — each run's solved limb force against the measured one: mean absolute
  error of the size in newtons (and its root-mean-square, which charges a few large
  misses more than many small ones), the angle between the vectors where both read above
  50 N, the correlation of the sizes over time, the load-share error in percentage
  points (where "the total is right but the limbs are wrong" shows), the hands-to-feet
  split against the boards' own, the root residual the solve could not explain, and the
  per-frame force step (jitter), with the boards' own step for scale.

The force table is printed three times: over every clip, then over the clips whose
reconstruction put the loaded limbs on the wall and over those where it did not
(``frame_rescued``, see ``bvr_datasets/peter/board_contacts.md``). Measured contacts can only help a
body that is in roughly the right place, and pooling the two hides that.

Each run's jitter is measured over the frames *it* labelled in contact — how shaky its
own forces are — not over a shared mask, so read it as a per-run property rather than a
head-to-head difference.

Two things a rig can fail to give, both handled by skipping rather than guessing. A limb
the rig did not measure at all (a Parkour foot landing off the plates) is written NaN by
the importer and drops out of every number here — it is not a released limb. And on a rig
whose vectors live in its own world (Parkour's MoCap yaw is not ours), only SIZES compare,
so the angle column is blank; ``sensor_forces.npz`` says which case it is
(``world_aligned``).

Usage::

    uv run python bvr_datasets/peter/compare_gt_contact.py --estimated <run> --measured <run 2>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bvr import files, paths
from bvr.terms.dynamics import GRAVITY
from bvr_datasets._rigs import LIMBS, SENSOR_FORCES, limb_members, limb_of_frame

#: A board above this is loaded — the same rule the climb_wall_2 comparison uses.
CONTACT_N = 50.0

#: The two runs, in table order, by the option that names their root.
RUNS = {
    "Estimated contacts (video)": "estimated",
    "Measured contacts (boards)": "measured",
}


def limb_forces(kindyn_path: Path, num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """``(force (N, 4, 3), root_residual_bw (N,))`` for one clip's solved forces."""
    kindyn = files.load_npz(kindyn_path, "bvr-kindyn")
    members = limb_members([str(x) for x in kindyn["joint_names"]])
    forces = np.asarray(kindyn["contact_forces_world"][0], float)[:num_frames]
    body_weight = float(np.asarray(kindyn["total_mass"], float)[0]) * GRAVITY
    residual = (
        np.linalg.norm(
            np.asarray(kindyn["base_wrench"][0], float)[:num_frames, :3], axis=-1
        )
        / body_weight
    )
    return np.stack([forces[:, m].sum(1) for m in members], 1), residual


def limb_labels(contacts_path: Path, num_frames: int) -> np.ndarray:
    """``(N, 4)`` bool — did this run's labels claim each limb was in contact."""
    contacts = files.load_npz(contacts_path, "bvr-contacts")
    names = [str(x) for x in contacts["contact_frame_names"]]
    frame_contact = np.asarray(contacts["frame_contact"][0], bool)[:num_frames]
    return np.stack(
        [
            frame_contact[
                :, [c for c, n in enumerate(names) if limb_of_frame(n) == limb]
            ].any(1)
            for limb in LIMBS
        ],
        1,
    )


def rescued_share(clip: Path) -> float:
    """Fraction of this clip's measured contact labels that landed off the wall.

    The boards cannot be wrong about a loaded limb, so a ``rescued`` label means the
    *reconstruction* put that limb nowhere near the reconstructed wall — the body is in
    the wrong place, and a true contact label is then being pinned onto a bad pose.
    """
    contacts = files.load_npz(clip / paths.CONTACTS_1, "bvr-contacts")
    labelled = np.asarray(contacts["frame_contact"][0], bool)
    return float(np.asarray(contacts["frame_rescued"][0], bool).sum()) / max(
        labelled.sum(), 1
    )


def finished_clips(roots: dict[str, Path]) -> list[str]:
    """Every clip that BOTH runs finished."""
    return [
        clip.name
        for clip in sorted(roots["estimated"].iterdir())
        if all((root / clip.name / paths.KINDYN_1).exists() for root in roots.values())
    ]


def gather(roots: dict[str, Path], clips: list[str]) -> dict[str, np.ndarray]:
    """Stack the given clips of both runs into pooled per-frame arrays."""
    columns: dict[str, list[np.ndarray]] = {
        key: []
        for key in (
            "boards",
            "board_on",
            "measured",
            "estimated_on",
            *(f"{run}_force" for run in RUNS.values()),
            *(f"{run}_residual" for run in RUNS.values()),
            "clip",
        )
    }
    aligned = True
    for index, clip in enumerate(clips):
        estimated = roots["estimated"] / clip
        sensor = np.load(estimated / SENSOR_FORCES)
        boards = np.asarray(sensor["reaction_world"], float)
        aligned &= bool(sensor["world_aligned"]) if "world_aligned" in sensor else True
        n = min(len(boards), len(np.load(estimated / paths.KINDYN_1)["base_wrench"][0]))
        columns["boards"].append(boards[:n])
        columns["board_on"].append(np.linalg.norm(boards[:n], axis=-1) > CONTACT_N)
        columns["measured"].append(np.isfinite(boards[:n]).all(-1))
        columns["estimated_on"].append(limb_labels(estimated / paths.CONTACTS_2, n))
        columns["clip"].append(np.full(n, index))
        for run, root in roots.items():
            force, residual = limb_forces(root / clip / paths.KINDYN_1, n)
            columns[f"{run}_force"].append(force)
            columns[f"{run}_residual"].append(residual)
    data = {key: np.concatenate(parts) for key, parts in columns.items()}
    # A frame-to-frame step of the pooled arrays counts only between two frames of one clip.
    data["same_clip"] = data["clip"][1:] == data["clip"][:-1]
    data["world_aligned"] = np.bool_(aligned)
    return data


def hands_over_feet(size: np.ndarray, full: np.ndarray) -> float:
    """Hand load divided by foot load, over the frames where all four limbs were measured."""
    hands, feet = size[full][:, :2].sum(), size[full][:, 2:].sum()
    return float(hands / max(feet, 1e-6))


def force_metrics(
    boards: np.ndarray,
    ours: np.ndarray,
    residual: np.ndarray,
    contact: np.ndarray,
    same_clip: np.ndarray,
    world_aligned: bool = True,
) -> dict[str, float]:
    """One run's solved limb forces against the measured ones.

    ``same_clip (N - 1,)`` says which pooled frame and the next belong to one clip: only their step is jitter.
    A limb-frame the rig did not measure is NaN in ``boards``; blanking our own vector
    there makes every number below skip it instead of scoring against nothing.
    """
    ours = np.where(np.isfinite(boards), ours, np.nan)
    measured, solved = np.linalg.norm(boards, axis=-1), np.linalg.norm(ours, axis=-1)
    full = np.isfinite(measured).all(1)  # frames with all four limbs measured
    both = (measured > CONTACT_N) & (
        solved > CONTACT_N
    )  # NaN compares False, so it drops out
    cos = (boards * ours).sum(-1)[both] / (measured[both] * solved[both])
    share = lambda m: m / np.maximum(m.sum(1, keepdims=True), 1e-6)  # noqa: E731
    step = np.linalg.norm(np.diff(ours, axis=0), axis=-1)[
        contact[1:] & contact[:-1] & same_clip[:, None]
    ]
    pair = np.isfinite(solved) & np.isfinite(measured)
    return {
        "limb MAE [N]": np.nanmean(np.abs(solved - measured)),
        "limb RMSE [N]": np.sqrt(np.nanmean((solved - measured) ** 2)),
        "total MAE [N]": np.nanmean(
            np.abs(
                np.linalg.norm(ours.sum(1), axis=-1)
                - np.linalg.norm(boards.sum(1), axis=-1)
            )
        ),
        "corr": np.corrcoef(solved[pair], measured[pair])[0, 1],
        "angle [deg]": (
            np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()
            if world_aligned
            else np.nan
        ),
        "share err [pp]": 100 * np.nanmean(np.abs(share(solved) - share(measured))),
        "hands/feet": hands_over_feet(solved, full),
        "root resid [BW]": np.median(residual),
        "|df| [N]": np.nanmean(step),
    }


def force_table(title: str, data: dict[str, np.ndarray]) -> None:
    """Print both runs' solved limb forces against the boards, for one set of clips."""
    truth, claimed = data["board_on"], data["estimated_on"]
    aligned = bool(data["world_aligned"])
    rows = {
        name: force_metrics(
            data["boards"],
            data[f"{run}_force"],
            data[f"{run}_residual"],
            claimed if run == "estimated" else truth,
            data["same_clip"],
            aligned,
        )
        for name, run in RUNS.items()
    }
    keys = list(next(iter(rows.values())))
    cell = lambda v: f"{'—':>16s}" if np.isnan(v) else f"{v:16.3f}"  # noqa: E731
    print(f"\n  Solved limb forces vs the boards — {title}")
    print(f"  {'':28s}" + "".join(f"{k:>16s}" for k in keys))
    for name, metrics in rows.items():
        print(f"  {name:28s}" + "".join(cell(metrics[k]) for k in keys))
    measured = np.linalg.norm(data["boards"], axis=-1)
    step = np.linalg.norm(np.diff(data["boards"], axis=0), axis=-1)[
        truth[1:] & truth[:-1] & data["same_clip"][:, None]
    ]
    print(
        f"  {'boards themselves':28s}"
        + " " * 80
        + f"{hands_over_feet(measured, np.isfinite(measured).all(1)):16.3f}"
        + f"{'':16s}{np.nanmean(step):16.3f}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--estimated",
        type=Path,
        required=True,
        help="run root of the estimated contacts, with each clip's sensor_forces.npz",
    )
    ap.add_argument(
        "--measured", type=Path, required=True, help="run root of the measured contacts"
    )
    ap.add_argument(
        "--clean",
        type=float,
        default=0.05,
        help="rescued share below which a clip counts as reconstructed on the wall",
    )
    ap.add_argument(
        "--broken",
        type=float,
        default=0.50,
        help="rescued share above which a clip counts as reconstructed off the wall",
    )
    args = ap.parse_args(argv)
    roots = {"estimated": args.estimated, "measured": args.measured}
    clips = finished_clips(roots)
    print(f"[compare] {len(clips)} clip(s) of {args.estimated} and {args.measured}")
    data = gather(roots, clips)
    truth, claimed, measured = data["board_on"], data["estimated_on"], data["measured"]
    if not measured.all():
        print(
            f"[compare] {int((~measured).sum())}/{measured.size} limb-frames were never "
            "measured by the rig; they are left out of every number below"
        )

    print("\n  Estimated labels vs the boards")
    print(
        f"  {'limb':12s} {'board f':>8s} {'ours f':>8s} {'prec':>6s} {'rec':>6s} {'F1':>6s}"
    )
    for i, limb in enumerate([*LIMBS, "pooled"]):
        keep = measured[:, i] if limb != "pooled" else measured.ravel()
        t = (truth[:, i] if limb != "pooled" else truth.ravel())[keep]
        c = (claimed[:, i] if limb != "pooled" else claimed.ravel())[keep]
        tp = float((t & c).sum())
        precision, recall = tp / max(c.sum(), 1), tp / max(t.sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        print(
            f"  {limb:12s} {int(t.sum()):8d} {int(c.sum()):8d} {precision:6.3f} {recall:6.3f} {f1:6.3f}"
        )

    force_table("all clips", data)
    # Measured contacts can only help a body that is in roughly the right place. Split on
    # exactly that, so a win on the good clips is not averaged away by the bad ones.
    for label, keep in (
        (
            f"reconstruction ON the wall (rescued < {100 * args.clean:.0f}%)",
            lambda f: f < args.clean,
        ),
        (
            f"reconstruction OFF the wall (rescued > {100 * args.broken:.0f}%)",
            lambda f: f > args.broken,
        ),
    ):
        subset = [clip for clip in clips if keep(rescued_share(args.measured / clip))]
        if subset:
            force_table(f"{label} — {len(subset)} clips", gather(roots, subset))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
