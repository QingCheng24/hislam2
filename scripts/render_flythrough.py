#!/usr/bin/env python3
"""Smooth fly-through video of a finished run: its final map (3dgs_final.ply) rendered along its trajectory (traj_full.txt),
smoothed and interpolated to a fixed frame rate, as H.264 mp4.

    python scripts/render_flythrough.py --run outputs/room0
    python scripts/render_flythrough.py --run outputs/room0 --hz 30 --speed 0.5 --smooth 3 --res_scale 1

Before the video, --check frames are rendered at the unsmoothed poses and compared with the run's own renders, so a wrong
camera stops the script. Needs the packages imageio-ffmpeg and plyfile.
"""
import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from plyfile import PlyData
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, RotationSpline

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "hislam2"))

from gaussian.renderer import render  # noqa: E402
from gaussian.scene.gaussian_model import GaussianModel  # noqa: E402
from gaussian.utils.camera_utils import Camera  # noqa: E402
from gaussian.utils.graphics_utils import getProjectionMatrix2  # noqa: E402

def load_gaussians(ply_path, sh_degree):
    v = PlyData.read(str(ply_path)).elements[0]
    names = [p.name for p in v.properties]
    col = lambda pat: sorted((n for n in names if re.fullmatch(pat, n)), key=lambda n: int(n.split("_")[-1]))
    arr = lambda ns: np.stack([np.asarray(v[n], dtype=np.float32) for n in ns], axis=1)
    n = len(v["x"])
    g = GaussianModel(sh_degree=sh_degree)
    cuda = lambda a: torch.tensor(a, dtype=torch.float32, device="cuda")
    g._xyz = cuda(arr(["x", "y", "z"]))
    # save_ply writes features as (N, 3, K) flattened (transpose(1, 2)); back to (N, K, 3)
    g._features_dc = cuda(arr(col(r"f_dc_\d+")).reshape(n, 3, 1).transpose(0, 2, 1).copy())
    rest = col(r"f_rest_\d+")
    g._features_rest = (cuda(arr(rest).reshape(n, 3, len(rest) // 3).transpose(0, 2, 1).copy()) if rest
                        else torch.empty((n, 0, 3), device="cuda"))
    g._opacity = cuda(arr(["opacity"]))
    g._scaling = cuda(arr(col(r"scale_\d+")))
    g._rotation = cuda(arr(col(r"rot_\d+")))
    g.active_sh_degree = sh_degree
    return g


def load_traj(path):
    t = np.loadtxt(path)
    ids = t[:, 0]
    assert np.all(np.diff(ids) > 0), f"{path}: frame ids not increasing"
    return ids, t[:, 1:4], t[:, 4:8]   # ids, camera centres (c2w t), c2w quaternions xyzw


def smooth_poses(pos, quat, sigma):
    q = quat.copy()
    for i in range(1, len(q)):          # one hemisphere, so that averaging neighbours is meaningful
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    if sigma > 0:
        pos = gaussian_filter1d(pos, sigma, axis=0, mode="nearest")
        q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    return pos, q / np.linalg.norm(q, axis=1, keepdims=True)


def w2c_gs(pos, quat):
    """camera to world -> world to camera"""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat).as_matrix()
    T[:3, 3] = pos
    return np.linalg.inv(T)


class Renderer:
    def __init__(self, gaussians, K, W, H, scale):
        fx, fy, cx, cy = (float(k) * scale for k in K)
        self.W, self.H = int(round(W * scale)), int(round(H * scale))
        self.K = [fx, fy, cx, cy, self.W, self.H]
        self.P = getProjectionMatrix2(znear=0.01, zfar=100.0, fx=fx, fy=fy, cx=cx, cy=cy, W=self.W, H=self.H).transpose(0, 1).cuda()
        self.g = gaussians
        self.bg = torch.zeros(3, dtype=torch.float32, device="cuda")

    @torch.no_grad()
    def __call__(self, w2c):
        pose = torch.tensor(w2c, dtype=torch.float32, device="cuda")
        cam = Camera.init_from_tracking(None, None, None, pose, 0, self.P, self.K)
        img = torch.clamp(render(cam, self.g, self.bg)["render"], 0.0, 1.0)
        return (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)   # H x W x 3, RGB


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default <run>/flythrough.mp4")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time")
    ap.add_argument("--hz", type=float, default=30.0, help="frame rate of the sequence, one pose per frame")
    ap.add_argument("--smooth", type=float, default=2.0, help="Gaussian sigma in frames, 0 = off")
    ap.add_argument("--res_scale", type=float, default=2.0, help="render size x this (map trained at the run's size)")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--min_psnr", type=float, default=30.0, help="lowest PSNR of the checked frames, below it the script stops")
    ap.add_argument("--check", type=int, default=8, help="frames compared with renders/image_after_opt before the video")
    args = ap.parse_args()
    run = args.run.resolve()
    out = (args.out or run / "flythrough.mp4").resolve()

    settings = yaml.safe_load(open(run / "run_settings.yaml"))
    view_color = settings["config"]["Options"]["view_dependent_color"]
    sh_degree = view_color["sh_degree"] if view_color["enabled"] else 0
    K = np.load(run / "intrinsics.npy")
    ref_dir = run / "renders" / "image_after_opt"
    ref_files = sorted(ref_dir.glob("*.jpg"))
    H, W = cv2.imread(str(ref_files[0])).shape[:2]

    g = load_gaussians(run / "3dgs_final.ply", sh_degree)
    ids, pos, quat = load_traj(run / "traj_full.txt")
    print(f"{g.get_xyz.shape[0]} Gaussians, SH degree {sh_degree}; {len(ids)} poses, frames {int(ids[0])} ... {int(ids[-1])}; "
          f"K {K.round(2).tolist()} at {W} x {H}", flush=True)

    # check: unsmoothed poses at the run's size against the run's own renders (file name = row index of traj_full.txt)
    ren1 = Renderer(g, K, W, H, 1.0)
    picks = ref_files[:: max(1, len(ref_files) // args.check)][: args.check]
    vals = []
    for f in picks:
        i = int(f.stem)
        mine = ren1(w2c_gs(pos[i], quat[i])).astype(np.float64)
        ref = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB).astype(np.float64)
        mse = np.mean((mine - ref) ** 2)
        vals.append(10 * math.log10(255.0 ** 2 / max(mse, 1e-10)))
    print(f"check against {ref_dir.name}: PSNR {', '.join(f'{v:.1f}' for v in vals)} dB "
          f"(frames {', '.join(f.stem for f in picks)})", flush=True)
    if min(vals) < args.min_psnr:
        sys.exit("ABORT: renders differ from the run's own renders, the camera setup does not match")

    # smoothed, interpolated path; time in trigger periods
    pos_s, quat_s = smooth_poses(pos, quat, args.smooth)
    t = np.arange(len(ids), dtype=float)     # file names need not be frame numbers
    pos_spline = CubicSpline(t, pos_s, axis=0)
    rot_spline = RotationSpline(t, Rotation.from_quat(quat_s))
    step = args.speed * args.hz / args.fps
    t_out = np.arange(0.0, t[-1] + 1e-9, step)

    ren = Renderer(g, K, W, H, args.res_scale)
    ow, oh = ren.W - ren.W % 2, ren.H - ren.H % 2   # yuv420p needs even sizes
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{ow}x{oh}", "-r", f"{args.fps}", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    quats = rot_spline(t_out).as_quat()
    positions = pos_spline(t_out)
    for k in range(len(t_out)):
        frame = ren(w2c_gs(positions[k], quats[k]))[:oh, :ow]
        ff.stdin.write(np.ascontiguousarray(frame).tobytes())
        if k % 200 == 0:
            print(f"  frame {k + 1} / {len(t_out)}", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"{out}: {len(t_out)} frames, {ow} x {oh}, {args.fps:g} fps, {len(t_out) / args.fps:.1f} s "
          f"(speed {args.speed:g}, smooth sigma {args.smooth:g} frames)", flush=True)


if __name__ == "__main__":
    main()
