#!/usr/bin/env python3
"""Train the 3DGS map again from a SLAM run recorded with output.record_3dgs, without tracking.

    python scripts/gs_replay.py --run outputs/room0 --output outputs/room0_sh3 --set view_dependent_color.enabled=true

The recorded packets go through GSBackEnd.process_track_data in order, then finalize() and eval_rendering(): the same code and
order as in a SLAM run. Mapping options can be changed with --set. Tracking options have no effect here, the poses and depths
are the recorded ones. With the seed ($SEED) of the recording, the Python, NumPy and PyTorch CPU random state is restored before each packet.
Replays are still not bit-identical, because the rasteriser's backward pass adds up in an order that is not fixed.

Keyframe poses come from the refinement. The full trajectory is the SLAM run's, moved with its keyframes: the change of each
keyframe is interpolated over the frames in between.
"""
import argparse
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "hislam2"))

import lietorch  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
import torch  # noqa: E402

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from gs_backend import GSBackEnd  # noqa: E402
from gs_record import GSRecording, set_random_state  # noqa: E402
from util.config import apply_overrides, print_options, write_run_settings  # noqa: E402


def seed_everything():
    seed = int(os.environ.get("SEED", "0"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    o3d.utility.random.seed(seed)
    return seed


def follow_keyframes(traj_cw, kf_index, old_cw, new_cw):
    """Full trajectory moved with its keyframes. traj_cw: every frame in order, kf_index: positions of the keyframes in it,
    old_cw and new_cw: keyframe poses in the SLAM run and now. All world to camera."""
    delta = (new_cw * old_cw.inv()).log()
    kf = np.asarray(kf_index)
    t = np.arange(traj_cw.shape[0])
    hi = np.clip(np.searchsorted(kf, t), 1, len(kf) - 1)
    lo = hi - 1
    a = torch.tensor(np.clip((t - kf[lo]) / (kf[hi] - kf[lo]), 0.0, 1.0), dtype=delta.dtype)[:, None]
    return lietorch.SE3.exp((1.0 - a) * delta[lo] + a * delta[hi]) * traj_cw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="SLAM run folder with gs_record/")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--gt", default=None, help="optional ground-truth trajectory in TUM format")
    ap.add_argument("--set", nargs="+", action="extend", default=[], metavar="OPTION=VALUE")
    args = ap.parse_args()
    if args.output.resolve() == args.run.resolve():
        ap.error("--output must not be the recorded run")

    rec = GSRecording(args.run / "gs_record")
    config, changes = apply_overrides(rec.meta["config"], args.set)
    args.output.mkdir(parents=True, exist_ok=True)
    args.run, args.output = str(args.run), str(args.output)
    write_run_settings(args, config, changes)
    print_options(config, changes)

    seed = seed_everything()
    same_seed = seed == rec.meta["seed"]
    gs = GSBackEnd(config, args.output, False)
    for i in range(rec.n_packets):
        packet, state = rec.packet(i)
        if same_seed:
            set_random_state(state)
        gs.process_track_data(packet)
    print(f"[replay] {rec.n_packets} packets, {gs.gaussians.get_xyz.shape[0]} Gaussians, {len(gs.viewpoints)} keyframes", flush=True)

    if same_seed:
        set_random_state(rec.finish["random_state"])
    updated = gs.finalize()

    old = torch.as_tensor(rec.finish["kf_poses"], dtype=torch.float)
    new = old.clone()
    slots = {t: i for i, t in enumerate(rec.finish["kf_frames"])}
    for row in updated:
        new[slots[int(row[0])]] = torch.as_tensor(row[1:], dtype=torch.float)
    full = np.loadtxt(f"{args.run}/traj_full.txt")
    traj = follow_keyframes(lietorch.SE3(torch.tensor(full[:, 1:], dtype=torch.float)).inv(), rec.finish["kf_frames"],
                            lietorch.SE3(old), lietorch.SE3(new))
    gs.eval_rendering(rec.eval_images(), None, traj.matrix().data.cuda(), torch.tensor(rec.finish["kf_frames"]))

    stamps = np.loadtxt(f"{args.run}/traj_kf.txt")[:, :1]
    np.savetxt(f"{args.output}/traj_kf.txt", np.concatenate([stamps, lietorch.SE3(new).inv().data.numpy()], axis=1))
    np.savetxt(f"{args.output}/traj_full.txt", np.concatenate([full[:, :1], traj.inv().data.numpy()], axis=1))
    np.save(f"{args.output}/intrinsics.npy", np.load(f"{args.run}/intrinsics.npy"))

    sys.path.append(str(REPO / "scripts"))
    from eval_pose import evaluate
    evaluate(args.output, args.gt, plots=config["Options"]["output"]["pose_plots"])


if __name__ == "__main__":
    main()
