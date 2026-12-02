"""Compare two BVR run roots clip by clip and pooled: pose, root, contacts, forces, confidence.

    uv run python scripts/compare_runs.py <root_a> <root_b> [--clips a,b]
        [--dir-a human_optim] [--dir-b human_optim]
        [--annotations <dir of <clip>.npz>] [--json out.json]

It reads these files of each clip on both sides, by default of every clip present in
both roots:

    <root>/<clip>/<dir>/{kinematic_1,contacts_1,kinematic_2,contacts_2,kindyn_1}.npz

It reads them through `bvr.files.load_npz`, which reads trees of any version, so it
compares a run of today's code with a run of any earlier code. Joint positions come
from posing each side with the pipeline's body (`bvr.body`), checked against
`kindyn_1.npz`'s `joints_world`. People are matched by `object_ids`, contact frames by
name, and frames over `valid_mask` on both sides.

Per body file: body-joint (22) position error in mm, all 52 joints, pelvis mm, root
orientation degrees, and each side's mean root acceleration (m/s^2, over neighbouring
frames at every frame rate: a smoothness check).

Per contact labelling (`frame_contact` of contacts_1, contacts_2, kindyn_1): cell
agreement, F1 between the two label sets, and each side's F1 against the manual
annotations where they exist. `bvr_datasets/examples/score_frame_contacts.py` scores
them: hands, feet/ankles, knees, pooled TP/FP/FN.

kindyn_1 forces in body weights, each side divided by its own
`total_mass * dynamics.GRAVITY`: per-frame force vector error on entries loaded on
either side, total support |sum f| per frame, root residual |base_wrench[:3]|, and
force confidence. Support and residual are each side's own, over the frames where its
inverse dynamics count by today's rule (`bvr.terms.dynamics.counted_rows` of its
`valid_mask` and labels). A person without contact labels has none. Pooled rows
concatenate every clip's entries.
"""  # noqa: E501, W505

from __future__ import annotations

import argparse
import json
from pathlib import Path

import better_human as bh
import numpy as np
import torch
from better_robot.lie import so3

from bvr import body, files, paths
from bvr.terms import dynamics, motion
from bvr_datasets.examples import score_frame_contacts

# The files compared, with their format.
FORMATS = {
    "kinematic_1": "bvr-kinematics",
    "contacts_1": "bvr-contacts",
    "kinematic_2": "bvr-kinematics",
    "contacts_2": "bvr-contacts",
    "kindyn_1": "bvr-kindyn",
}
BODY_FILES = ("kinematic_1", "kinematic_2", "kindyn_1")
LABEL_FILES = ("contacts_1", "contacts_2", "kindyn_1")


def _stats(x: np.ndarray) -> dict:
    """Summarise an array's finite values: count, mean, median, p95, max."""
    x = np.asarray(x, np.float64).ravel()
    x = x[np.isfinite(x)]

    if not x.size:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
    }


def _f1(tp: int, fp: int, fn: int) -> float | None:
    """Return the F1 score of counts, or None when all three are zero."""
    return None if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def _people(a: dict, b: dict) -> tuple[list[int], list[int]]:
    """Return each file's indices of the people both hold, by object id."""
    ids_a, ids_b = [int(o) for o in a["object_ids"]], [int(o) for o in b["object_ids"]]
    common = [o for o in ids_a if o in ids_b]
    return [ids_a.index(o) for o in common], [ids_b.index(o) for o in common]


def _root_acc(joints: np.ndarray, valid: np.ndarray, fps: float) -> np.ndarray:
    """Return the pelvis's |second difference| in m/s^2 over valid triples.

    A triple counts when all three of its frames are valid. `joints` is (P, N, 52, 3)
    and `valid` (P, N).
    """
    pelvis = joints[:, :, 0]
    acc = (
        np.linalg.norm(pelvis[:, 2:] - 2 * pelvis[:, 1:-1] + pelvis[:, :-2], axis=-1)
        * fps
        * fps
    )
    ok = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
    return acc[ok]


def _joints(human: bh.HumanModel, d: dict, people: list[int]) -> np.ndarray:
    """Return the world joints of some people of a body file.

    The result is (P', N, 52, 3) float64.
    """
    with torch.no_grad():
        state = body.bake(human, torch.as_tensor(d["betas"][people])).forward(
            torch.as_tensor(d["q"][people])
        )
    return state.joint_translations.double().numpy()


def compare_body(a: dict, b: dict, human: bh.HumanModel) -> tuple[dict, dict]:
    """Compare the poses of one body file.

    Args:
        a: The file of side A, as loaded.
        b: The file of side B, as loaded.
        human: The pipeline's body model.

    Returns:
        The record of the comparison, and the raw arrays for pooling. The record holds
        only an "error" and the arrays are empty when the frame counts or the joint
        names differ.
    """
    ia, ib = _people(a, b)
    if a["q"].shape[1] != b["q"].shape[1]:
        return {"error": f"frame count {a['q'].shape[1]} vs {b['q'].shape[1]}"}, {}

    names_a, names_b = (
        [str(n) for n in a["joint_names"]],
        [str(n) for n in b["joint_names"]],
    )
    if names_a != names_b:
        return {"error": "joint names differ"}, {}

    # (P', N) frames valid on both sides.
    valid = a["valid_mask"][ia].astype(bool) & b["valid_mask"][ib].astype(bool)
    ja, jb = _joints(human, a, ia), _joints(human, b, ib)
    err = np.linalg.norm(ja - jb, axis=-1)[valid] * 1e3  # (M, 52) mm

    # Root orientation error: the angle of the relative rotation, in degrees.
    qa, qb = (
        torch.as_tensor(d["q"][people][..., 3:7], dtype=torch.float64)
        for d, people in ((a, ia), (b, ib))
    )
    root = torch.rad2deg(
        so3.log(so3.compose(so3.inverse(qa), qb)).norm(dim=-1)
    ).numpy()[valid]

    raw = {
        "body_mm": err[:, :22],
        "all_mm": err,
        "pelvis_mm": err[:, 0],
        "root_deg": root,
        "acc_a": _root_acc(ja, valid, float(a["fps"])),
        "acc_b": _root_acc(jb, valid, float(b["fps"])),
    }

    record = {
        "people": len(ia),
        "frames": int(valid.sum()),
        "fps_a": float(a["fps"]),
        "fps_b": float(b["fps"]),
        **{k: _stats(v) for k, v in raw.items()},
    }

    # The FK check: our joints against the file's own.
    if "joints_world" in a:
        check = (
            np.linalg.norm(ja - a["joints_world"][ia].astype(np.float64), axis=-1)[
                valid
            ]
            * 1e3
        )
        record["fk_check_a_mm"] = _stats(check)
    return record, raw


def compare_labels(a: dict, b: dict, annotation: dict | None) -> tuple[dict, dict]:
    """Compare the contact labels of one file.

    Args:
        a: The file of side A, as loaded.
        b: The file of side B, as loaded.
        annotation: The clip's manual annotations, or None where there are none.

    Returns:
        The record of the comparison, and the raw counts and arrays for pooling. The
        record holds only an "error" and the raw dict is empty when the frame counts
        differ.
    """
    ia, ib = _people(a, b)
    if a["frame_contact"].shape[1] != b["frame_contact"].shape[1]:
        return {"error": "frame count differs"}, {}

    # The contact frames both files hold, by name, over the frames valid on both sides.
    names_a, names_b = (
        [str(name) for name in d["contact_frame_names"]] for d in (a, b)
    )
    common = [n for n in names_a if n in names_b]
    ca, cb = [names_a.index(n) for n in common], [names_b.index(n) for n in common]
    valid = a["valid_mask"][ia].astype(bool) & b["valid_mask"][ib].astype(bool)
    la = a["frame_contact"][ia][:, :, ca].astype(bool)[valid]  # (M, F)
    lb = b["frame_contact"][ib][:, :, cb].astype(bool)[valid]

    tp, fp, fn = int((la & lb).sum()), int((la & ~lb).sum()), int((~la & lb).sum())
    raw = {"cells": la.size, "same": int((la == lb).sum()), "ab": (tp, fp, fn)}
    record = {
        "frames": int(valid.sum()),
        "agree": float((la == lb).mean()) if la.size else None,
        "f1_ab": _f1(tp, fp, fn),
        "positives_a": int(la.sum()),
        "positives_b": int(lb.sum()),
        "frames_only_in_a": [n for n in names_a if n not in names_b],
        "frames_only_in_b": [n for n in names_b if n not in names_a],
    }

    if "frame_label_confidence" in a and "frame_label_confidence" in b:
        conf = np.abs(
            a["frame_label_confidence"][ia][:, :, ca]
            - b["frame_label_confidence"][ib][:, :, cb]
        )[valid]
        raw["conf_diff"] = conf
        record["label_confidence_diff"] = _stats(conf)

    if annotation is not None:
        for side, d in (("a", a), ("b", b)):
            counts = score_frame_contacts.score_prediction(d, annotation)["pooled"]
            raw[f"ann_{side}"] = counts
            record[f"f1_ann_{side}"] = _f1(counts["tp"], counts["fp"], counts["fn"])
    return record, raw


def _counted(d: dict) -> np.ndarray:
    """Return where the inverse dynamics of a kindyn_1 file count, (P, T) bool.

    It applies kindyn_1's own rule.
    """
    return dynamics.counted_rows(
        motion.Time(float(d["fps"])),
        torch.as_tensor(d["valid_mask"].astype(bool)),
        torch.as_tensor(d["frame_contact"].astype(bool)),
    ).numpy()


def compare_forces(a: dict, b: dict) -> tuple[dict, dict]:
    """Compare the contact forces of one kindyn_1 file, in body weights.

    Args:
        a: The file of side A, as loaded.
        b: The file of side B, as loaded.

    Returns:
        The record of the comparison, and the raw arrays for pooling.
    """
    ia, ib = _people(a, b)
    names_a, names_b = (
        [str(name) for name in d["contact_frame_names"]] for d in (a, b)
    )
    common = [n for n in names_a if n in names_b]
    ca, cb = [names_a.index(n) for n in common], [names_b.index(n) for n in common]
    valid = a["valid_mask"][ia].astype(bool) & b["valid_mask"][ib].astype(bool)
    counted_a, counted_b = _counted(a)[ia][valid], _counted(b)[ib][valid]  # (M,)

    # Each side in its own body weights.
    weight_a = a["total_mass"][ia].astype(np.float64) * dynamics.GRAVITY
    bw_a = weight_a[:, None, None, None]
    weight_b = b["total_mass"][ib].astype(np.float64) * dynamics.GRAVITY
    bw_b = weight_b[:, None, None, None]
    fa = (a["frame_forces"][ia][:, :, ca] / bw_a)[valid]  # (M, F, 3) in BW
    fb = (b["frame_forces"][ib][:, :, cb] / bw_b)[valid]

    # The entries loaded on either side, each side's support and its root residual.
    loaded = (np.linalg.norm(fa, axis=-1) > 1e-6) | (np.linalg.norm(fb, axis=-1) > 1e-6)
    support_a, support_b = (
        np.linalg.norm(fa.sum(1), axis=-1),
        np.linalg.norm(fb.sum(1), axis=-1),
    )
    resid_a = (
        np.linalg.norm(a["base_wrench"][ia][..., :3], axis=-1) / bw_a[..., 0, 0]
    )[valid]
    resid_b = (
        np.linalg.norm(b["base_wrench"][ib][..., :3], axis=-1) / bw_b[..., 0, 0]
    )[valid]

    raw = {
        "force_err_bw": np.linalg.norm(fa - fb, axis=-1)[loaded],
        "support_diff_bw": np.abs(support_a - support_b),
        "support_a": support_a[counted_a],
        "support_b": support_b[counted_b],
        "residual_a": resid_a[counted_a],
        "residual_b": resid_b[counted_b],
        "fconf_diff": np.abs(a["force_confidence"][ia] - b["force_confidence"][ib])[
            valid
        ],
        "fconf_clip_a": a["force_confidence_clip"][ia],
        "fconf_clip_b": b["force_confidence_clip"][ib],
    }

    record = {
        "mass_a_kg": [float(m) for m in a["total_mass"][ia]],
        "mass_b_kg": [float(m) for m in b["total_mass"][ib]],
        **{
            k: _stats(v)
            for k, v in raw.items()
            if k not in ("fconf_clip_a", "fconf_clip_b")
        },
        "fconf_clip_a": [float(c) for c in raw["fconf_clip_a"]],
        "fconf_clip_b": [float(c) for c in raw["fconf_clip_b"]],
    }
    return record, raw


def _pool_stats(raws: list[dict], key: str) -> dict:
    """Summarise one key's arrays, concatenated over the clips."""
    parts = [r[key] for r in raws if key in r]
    return (
        _stats(np.concatenate([np.ravel(p) for p in parts]))
        if parts
        else _stats(np.zeros(0))
    )


def _pool_counts(raws: list[dict], key: str) -> dict | None:
    """Sum one key's TP, FP, FN and TN over the clips, with their F1."""
    parts = [r[key] for r in raws if key in r]
    if not parts:
        return None
    total = {k: sum(p[k] for p in parts) for k in ("tp", "fp", "fn", "tn")}
    return {**total, "f1": _f1(total["tp"], total["fp"], total["fn"])}


def _fmt(value, spec: str = ".2f") -> str:
    """Format a number, or "-" for None."""
    return "-" if value is None else format(value, spec)


def main() -> None:
    """Compare two roots and print the table; --json writes the report too."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root_a", type=Path)
    parser.add_argument("root_b", type=Path)
    parser.add_argument(
        "--clips",
        default=None,
        help="comma-separated; default: every clip in both roots",
    )
    parser.add_argument("--dir-a", default="human_optim")
    parser.add_argument("--dir-b", default="human_optim")
    parser.add_argument(
        "--annotations", type=Path, help="default: <data root>/examples/data"
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if args.clips:
        clips = args.clips.split(",")
    else:
        clips = sorted(
            p.name
            for p in args.root_a.iterdir()
            if (p / args.dir_a).is_dir()
            and (args.root_b / p.name / args.dir_b).is_dir()
        )

    human = body.load("cpu")
    report: dict = {
        "root_a": str(args.root_a),
        "root_b": str(args.root_b),
        "dir_a": args.dir_a,
        "dir_b": args.dir_b,
        "clips": {},
        "pooled": {},
    }
    raws: dict[str, list[dict]] = {}
    annotations = args.annotations or paths.data_root() / "examples" / "data"

    # Per clip: each file present on both sides is compared, a missing one is named.
    for clip in clips:
        ann_path = annotations / f"{clip}.npz"
        annotation = dict(np.load(ann_path)) if ann_path.exists() else None
        loaded = {
            name: [
                files.load_npz(path, format) if path.exists() else None
                for path in (
                    args.root_a / clip / args.dir_a / f"{name}.npz",
                    args.root_b / clip / args.dir_b / f"{name}.npz",
                )
            ]
            for name, format in FORMATS.items()
        }

        out: dict = {}
        for name, (a, b) in loaded.items():
            if a is None or b is None:
                out[name] = {
                    "missing": [s for s, d in (("a", a), ("b", b)) if d is None]
                }
                continue

            out[name] = {}
            if name in BODY_FILES:
                out[name]["pose"], raw = compare_body(a, b, human)
                raws.setdefault(f"{name}.pose", []).append(raw)
            if name in LABEL_FILES:
                out[name]["labels"], raw = compare_labels(a, b, annotation)
                raws.setdefault(f"{name}.labels", []).append(raw)
            if name == "kindyn_1":
                out[name]["forces"], raw = compare_forces(a, b)
                raws.setdefault("kindyn_1.forces", []).append(raw)
        report["clips"][clip] = out

    # Pooled over the clips; a comparison that ended in an error has no raw values.
    for key, items in raws.items():
        items = [r for r in items if r]

        if key.endswith(".pose"):
            report["pooled"][key] = {
                k: _pool_stats(items, k)
                for k in (
                    "body_mm",
                    "all_mm",
                    "pelvis_mm",
                    "root_deg",
                    "acc_a",
                    "acc_b",
                )
            }
        elif key.endswith(".labels"):
            cells, same = sum(r["cells"] for r in items), sum(r["same"] for r in items)
            tp, fp, fn = (sum(r["ab"][i] for r in items) for i in range(3))
            report["pooled"][key] = {
                "agree": same / cells if cells else None,
                "f1_ab": _f1(tp, fp, fn),
                "ann_a": _pool_counts(items, "ann_a"),
                "ann_b": _pool_counts(items, "ann_b"),
                "label_confidence_diff": _pool_stats(items, "conf_diff"),
            }
        else:
            report["pooled"][key] = {
                k: _pool_stats(items, k)
                for k in (
                    "force_err_bw",
                    "support_diff_bw",
                    "support_a",
                    "support_b",
                    "residual_a",
                    "residual_b",
                    "fconf_diff",
                    "fconf_clip_a",
                    "fconf_clip_b",
                )
            }

    print(
        f"A = {args.root_a}/<clip>/{args.dir_a}   B = {args.root_b}/<clip>/{args.dir_b}"
    )
    print(
        f"{'clip':20s} {'file':12s} pose: body mm mean/p95/max | pelvis mm | "
        "root deg | acc A/B m/s2 ;"
        " labels: agree F1ab F1ann A/B ; forces: err %BW med/p95 | "
        "support A/B BW | conf A/B"
    )

    # One table row per clip and file, then the pooled rows.
    for clip, out in [*report["clips"].items(), ("POOLED", None)]:
        for name in (
            "kinematic_1",
            "contacts_1",
            "kinematic_2",
            "contacts_2",
            "kindyn_1",
        ):
            rec = (
                out[name]
                if out
                else {
                    "pose": report["pooled"].get(f"{name}.pose"),
                    "labels": report["pooled"].get(f"{name}.labels"),
                    "forces": report["pooled"].get(f"{name}.forces"),
                }
            )
            if "missing" in rec:
                print(f"{clip:20s} {name:12s} missing on {rec['missing']}")
                continue

            parts = []
            pose = rec.get("pose")
            if pose and "error" not in pose:
                parts.append(
                    f"body {_fmt(pose['body_mm']['mean'])}/"
                    f"{_fmt(pose['body_mm']['p95'], '.1f')}/"
                    f"{_fmt(pose['body_mm']['max'], '.0f')} | "
                    f"pelvis {_fmt(pose['pelvis_mm']['mean'])} | "
                    f"root {_fmt(pose['root_deg']['mean'], '.3f')} | "
                    f"acc {_fmt(pose['acc_a']['mean'], '.2f')}/"
                    f"{_fmt(pose['acc_b']['mean'], '.2f')}"
                )
            elif pose:
                parts.append(f"pose ERROR {pose['error']}")

            labels = rec.get("labels")
            if labels and "error" not in labels:
                if out:
                    ann = (
                        f"{_fmt(labels.get('f1_ann_a'), '.3f')}/"
                        f"{_fmt(labels.get('f1_ann_b'), '.3f')}"
                    )
                else:
                    ann = (
                        f"{_fmt((labels['ann_a'] or {}).get('f1'), '.3f')}/"
                        f"{_fmt((labels['ann_b'] or {}).get('f1'), '.3f')}"
                    )
                parts.append(
                    f"agree {_fmt(labels['agree'], '.4f')} "
                    f"F1ab {_fmt(labels['f1_ab'], '.3f')} F1ann {ann}"
                )
            elif labels:
                parts.append(f"labels ERROR {labels['error']}")

            forces = rec.get("forces")
            if forces:
                error = (
                    forces["force_err_bw"]
                    if forces["force_err_bw"]["n"]
                    else {"median": None, "p95": None}
                )
                percent = [
                    None if value is None else 100 * value
                    for value in (error["median"], error["p95"])
                ]
                trust = [
                    forces[side]["mean"] if out is None else np.mean(forces[side])
                    for side in ("fconf_clip_a", "fconf_clip_b")
                ]
                parts.append(
                    f"err {_fmt(percent[0], '.2f')}/{_fmt(percent[1], '.1f')} %BW | "
                    f"support {_fmt(forces['support_a']['mean'], '.3f')}/"
                    f"{_fmt(forces['support_b']['mean'], '.3f')} | "
                    f"conf {_fmt(trust[0], '.3f')}/{_fmt(trust[1], '.3f')}"
                )
            print(f"{clip:20s} {name:12s} " + " ; ".join(parts))

    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=1))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
