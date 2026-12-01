"""Debug logs, off by default (options debug.*). They only read state, so a run with them on gives the same result. Files go to
<output>/debug, see docs/options.md."""
import os

import numpy as np
import torch
from lietorch import SE3

from util.utils import Log

EDGE_HEADER = ("call,t0,t1,inactive,age,i,j,frame_i,frame_j,weight_mean,resid_before,resid_after,large_resid_share,"
               "resid_after_median,outside_share\n")
BA_HEADER = "call,t0,t1,edges,iterations,motion_only,inputs_finite,max_pose_change,moved\n"
GBA_HEADER = "steps,i,j,frame_i,frame_j,weight_mean,confident_share,resid_median,inside_share\n"


class DebugLog:
    def __init__(self, config, output):
        self.opt = config["Options"]["debug"]
        self.dir = f"{output}/debug"
        if any(self.opt[k] for k in ("ba_log", "edge_log", "global_ba_log")):
            os.makedirs(self.dir, exist_ok=True)
        self.calls = {}

    def _write(self, name, header, rows):
        path = f"{self.dir}/{name}"
        first = name not in self.calls
        self.calls[name] = self.calls.get(name, 0) + 1
        with open(path, "w" if first else "a") as f:
            if first:
                f.write(header)
            for row in rows:
                f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")

    def ba_before(self, video, target, weight, eta, t1):
        finite = all(bool(torch.isfinite(x).all()) for x in (target, weight, eta, video.disps[:t1]))
        return video.poses[:t1].clone(), finite

    def ba_after(self, video, state, t0, t1, edges, itrs, motion_only):
        poses, finite = state
        dp = (video.poses[:t1] - poses)[t0:]
        change = float(dp[:, :3].norm(dim=1).max()) if dp.shape[0] else 0.0
        self._write("ba.csv", BA_HEADER, [(self.calls.get("ba.csv", 0), int(t0), int(t1), edges, itrs, int(motion_only), int(finite),
                                         change, int(bool((dp != 0).any())))])

    @torch.no_grad()
    def edges(self, graph, ii, jj, target, weight, coords_before, t0, n_inactive):
        """One row per edge of a frontend BA, residuals in 1/8-resolution px. The first n_inactive edges are stored ones."""
        v = graph.video
        coords, _ = v.reproject(ii, jj)
        w = weight[0].mean(dim=-1)
        before = torch.nan_to_num((target - coords_before)[0].norm(dim=-1), nan=1e6, posinf=1e6)
        after = torch.nan_to_num((target - coords)[0].norm(dim=-1), nan=1e6, posinf=1e6)
        x, y = coords[0, ..., 0], coords[0, ..., 1]
        outside = (x < 0) | (x > graph.wd - 1) | (y < 0) | (y > graph.ht - 1) | ~torch.isfinite(x) | ~torch.isfinite(y)
        den = w.sum(dim=(1, 2)).clamp(min=1e-9)
        stat = [c.float().tolist() for c in (
            w.mean(dim=(1, 2)), (w * before).sum(dim=(1, 2)) / den, (w * after).sum(dim=(1, 2)) / den,
            (w * (after > self.opt["large_residual_px"])).sum(dim=(1, 2)) / den,
            after.flatten(1).median(dim=1).values, outside.float().mean(dim=(1, 2)))]
        a, b, tst, age = ii.tolist(), jj.tolist(), v.tstamp.long().tolist(), graph.age.tolist()
        call = self.calls.get("edges.csv", 0)
        self._write("edges.csv", EDGE_HEADER, [
            (call, int(t0), v.counter.value, int(k < n_inactive), -1 if k < n_inactive else age[k - n_inactive],
             a[k], b[k], tst[a[k]], tst[b[k]], *[s[k] for s in stat]) for k in range(len(a))])

    @torch.no_grad()
    def global_ba(self, graph, steps):
        """Every edge of a global BA call with its final weight and residual, and the keyframe poses after the call."""
        v = graph.video
        t = v.counter.value
        coords, _ = v.reproject(graph.ii, graph.jj)
        ht, wd = coords.shape[2:4]
        r = (graph.target[0] - coords[0]).norm(dim=-1).flatten(1)
        w = graph.weight[0].mean(dim=-1).flatten(1)
        inside = (coords[0, ..., 0] >= 0) & (coords[0, ..., 0] <= wd - 1) & (coords[0, ..., 1] >= 0) & (coords[0, ..., 1] <= ht - 1)
        ts = v.tstamp[:t].long()
        cols = [x.tolist() for x in (graph.ii, graph.jj, ts[graph.ii], ts[graph.jj], w.mean(1),
                                     (w > self.opt["confident_weight"]).float().mean(1), r.median(1).values,
                                     inside.flatten(1).float().mean(1))]
        self._write("global_ba_edges.csv", GBA_HEADER, [(steps, *row) for row in zip(*cols)])
        np.save(f"{self.dir}/global_ba_poses_{steps}.npy", v.poses[:t].cpu().numpy())


def centres(video, t):
    return SE3(video.poses[:t].clone()).inv().data[:, :3].double().cpu().numpy()


def print_gba_scale(centres0, video, t, step, damping):
    """Sim3 scale of the keyframe camera centres now against centres0."""
    x = centres0 - centres0.mean(0)
    c = centres(video, t)
    y = c - c.mean(0)
    U, D, Vt = np.linalg.svd(y.T @ x / len(x))
    s = (D[0] + D[1] + np.sign(np.linalg.det(U) * np.linalg.det(Vt)) * D[2]) / (x ** 2).sum(1).mean()
    print(f"[gba] step {step}: scale change since the start {100 * np.log(s):+.3f} %, median depth damping {float(damping.median()):.3e}", flush=True)


def _edge_stats(r, w, confident):
    if r.numel() == 0:
        return "none"
    return (f"{r.shape[0]} edges, flow update median {r.median().item():.2f} p90 {torch.quantile(r.flatten()[::max(1, r.numel() // 1000000)], 0.9).item():.2f} px, "
            f"weight mean {w.mean().item():.3f}, confident pixels {(w > confident).float().mean().item():.2f}")


def pgba_edges(graph, delta, opt):
    """First network step of a loop closure: long-range (loop) edges against the others."""
    r = delta.float().norm(dim=-1).flatten(2)[0]
    w = graph.weight.float().mean(dim=-1).flatten(2)[0]
    loop = (graph.ii - graph.jj).abs() > opt["loop_min_gap"]
    Log(f"log: loop edges: {_edge_stats(r[loop], w[loop], opt['confident_weight'])}; other edges: "
        f"{_edge_stats(r[~loop], w[~loop], opt['confident_weight'])}; inactive edges {graph.ii_inac.shape[0]}", tag="PGBA")


def pgba_constraints(pgobuf):
    n = pgobuf.rel_N.value
    info = 1.0 / pgobuf.rel_covs[:n]
    fin = info[torch.isfinite(info)]
    Log(f"log: {n} relative-pose constraints, information median {fin.median().item() if fin.numel() else float('nan'):.3g} "
        f"max {fin.max().item() if fin.numel() else float('nan'):.3g}, not finite {info.numel() - fin.numel()}", tag="PGBA")


def pgba_step(video, it, dx, dz, t0):
    if dx.numel():
        tst = video.tstamp.long().tolist()
        top = lambda v: [(tst[t0 + int(k)], round(float(v[k]), 4)) for k in torch.argsort(v, descending=True)[:3]]
        Log(f"log: step {it}: largest (frame, step) translation {top(dx[:, :3].norm(dim=1))}, rotation {top(dx[:, 3:6].norm(dim=1))}, "
            f"log scale {top(dx[:, 6].abs())}, depth step median {dz.abs().median().item():.3g} max {dz.abs().max().item():.3g}", tag="PGBA")
