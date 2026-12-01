#!/usr/bin/env python3
"""Score all trajectories of a run against a TUM ground truth and write results.txt.

    python scripts/eval_pose.py --output outputs/room0 --gt data/Replica/room0/traj_tum.txt --plots

For every traj_*.txt in the run folder: translation and rotation error (RMSE over all associated poses, nothing removed)
after SE3 and after Sim3 alignment. Sim3 is the main number, because monocular SLAM has no metric scale. Translation is in
the unit of the ground truth. Frames are associated by timestamp (--max_diff).
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

TRAJS = ("kf_frontend", "kf_tracker", "full_tracker", "kf", "full")


def score(est_path, gt_path, max_diff=0.01):
    """{alignment: result} of one trajectory; arrays for the plots are under keys starting with '_'."""
    from evo.core import metrics, sync
    from evo.tools import file_interface
    gt, est = sync.associate_trajectories(file_interface.read_tum_trajectory_file(str(gt_path)),
                                          file_interface.read_tum_trajectory_file(str(est_path)), max_diff=max_diff)
    out = {}
    for mode in ("se3", "sim3"):
        e = copy.deepcopy(est)
        _, _, scale = e.align(gt, correct_scale=mode == "sim3")
        t = metrics.APE(metrics.PoseRelation.translation_part)
        t.process_data((gt, e))
        r = metrics.APE(metrics.PoseRelation.rotation_angle_deg)
        r.process_data((gt, e))
        out[mode] = {"poses": int(e.num_poses), "trans_rmse": float(t.get_statistic(metrics.StatisticsType.rmse)),
                     "rot_rmse_deg": float(r.get_statistic(metrics.StatisticsType.rmse)), "scale": float(scale),
                     "_gt": gt.positions_xyz, "_est": e.positions_xyz, "_trans": t.error, "_rot": r.error,
                     "_stamps": gt.timestamps}
    return out


def plot(res, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gt, est = res["_gt"], res["_est"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, a, b in ((axes[0, 0], 0, 1), (axes[0, 1], 0, 2)):
        ax.plot(gt[:, a], gt[:, b], "b-", label="ground truth", linewidth=2)
        ax.plot(est[:, a], est[:, b], "r--", label="SLAM", linewidth=2)
        ax.set(xlabel="xyz"[a], ylabel="xyz"[b], aspect="equal", title=f"{'XYZ'[a]}{'XYZ'[b]}")
        ax.legend()
    for ax, err, name in ((axes[1, 0], res["_trans"], "translation error (ground-truth unit)"),
                          (axes[1, 1], res["_rot"], "rotation error (deg)")):
        ax.plot(res["_stamps"], err, "g-", linewidth=1)
        rmse = np.sqrt(np.mean(np.square(err)))
        ax.axhline(rmse, color="r", linestyle="--", label=f"RMSE {rmse:.4f}")
        ax.set(xlabel="timestamp", ylabel=name)
        ax.legend()
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(output, gt=None, plots=False, max_diff=0.01):
    """Write results.txt, with ground truth also pose_eval/summary.json and, if asked for, the plots."""
    output = Path(output)
    lines = []
    for name, label in (("final_result.json", "all"), ("final_result_kf.json", "kf")):
        path = output / "psnr" / "after_opt" / name
        if path.is_file():
            m = json.loads(path.read_text())
            lines.append(f"render {label:4} psnr {m['mean_psnr']:.3f}  ssim {m['mean_ssim']:.3f}  lpips {m['mean_lpips']:.3f}"
                         + (f"  depth l1 {m['mean_l1']:.4f}" if m.get("mean_l1") else ""))
    if gt:
        (output / "pose_eval").mkdir(exist_ok=True)
        summary = {}
        lines += ["", f"{'trajectory':13} {'align':5} {'poses':>6} {'trans rmse':>11} {'rot rmse deg':>13} {'scale':>9}"]
        for name in TRAJS:
            path = output / f"traj_{name}.txt"
            if not path.is_file():
                continue
            try:
                res = score(path, gt, max_diff)
            except Exception as e:     # one bad file must not cost the other results
                lines.append(f"{name:13} not scored: {e} (do the timestamps of the ground truth match those of the file?)")
                continue
            summary[name] = {m: {k: v for k, v in r.items() if k[0] != "_"} for m, r in res.items()}
            for mode, r in res.items():
                lines.append(f"{name:13} {mode:5} {r['poses']:6d} {r['trans_rmse']:11.5f} {r['rot_rmse_deg']:13.4f} {r['scale']:9.5f}")
                if plots:
                    plot(r, f"{name}, {mode.upper()} alignment", output / "pose_eval" / f"{name}_{mode}.png")
        (output / "pose_eval" / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True, help="run folder")
    ap.add_argument("--gt", default=None, help="ground truth in TUM format; without it only the rendering metrics are collected")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--max_diff", type=float, default=0.01, help="largest timestamp difference of associated poses")
    args = ap.parse_args()
    evaluate(args.output, args.gt, args.plots, args.max_diff)
