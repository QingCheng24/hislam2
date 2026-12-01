"""Option output.record_3dgs: everything SLAM hands to the 3DGS mapper, in order, under <output>/gs_record, so that scripts/gs_replay.py can train the
same map without tracking. It only reads, so the run is the same with it on.

    meta.pt              config and seed
    packet_00000.pt ...  one per Hi2.call_gs: the packet, and the random state just before process_track_data
    blobs/<hash>.npy     the per-keyframe tensors, stored once per content: images repeat in every window, depth changes only under BA
    finish.pt            random state before the refinement, evaluation frames, full trajectory, keyframe poses after refinement
"""

import copy
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch

KF_FIELDS = ("images", "normals", "depths")


def random_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def set_random_state(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


class GSRecorder:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "blobs").mkdir(parents=True, exist_ok=True)
        # an older recording in the same folder would be mixed into this one
        for old in [self.root / "finish.pt", *self.root.glob("packet_*.pt")]:
            old.unlink(missing_ok=True)
        self.blobs = set()
        self.n_packets = 0
        self.refine_state = None

    def _blob(self, tensor):
        a = tensor.detach().cpu().numpy()
        name = hashlib.blake2b(a.tobytes() + repr((a.shape, a.dtype.str)).encode(), digest_size=16).hexdigest()
        if name not in self.blobs:
            np.save(self.root / "blobs" / f"{name}.npy", a)
            self.blobs.add(name)
        return name

    def meta(self, config):
        torch.save(dict(config=copy.deepcopy(config), seed=int(os.environ.get("SEED", "0"))), self.root / "meta.pt")

    def packet(self, data):
        out = dict(data)
        for key in KF_FIELDS:
            out[key] = [self._blob(t) for t in data[key]]
        if data["pose_updates"] is not None:
            out["pose_updates"] = data["pose_updates"].data              # lietorch SE3, see GSRecording.packet
        out["random_state"] = random_state()
        torch.save(out, self.root / f"packet_{self.n_packets:05d}.pt")
        self.n_packets += 1

    def refinement(self):
        self.refine_state = random_state()

    def finish(self, images, traj, kf_frames, kf_poses, updated_poses):
        torch.save(dict(n_packets=self.n_packets, random_state=self.refine_state, eval_images={k: self._blob(v) for k, v in images.items()},
                        traj=traj.detach().cpu(), kf_frames=kf_frames, kf_poses=kf_poses, updated_poses=updated_poses),
                   self.root / "finish.pt")


class GSRecording:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = torch.load(self.root / "meta.pt")
        self.finish = torch.load(self.root / "finish.pt")
        self.n_packets = self.finish["n_packets"]

    def _blob(self, name):
        return torch.from_numpy(np.load(self.root / "blobs" / f"{name}.npy"))

    def eval_images(self):
        return {k: self._blob(v) for k, v in self.finish["eval_images"].items()}

    def packet(self, i):
        """The packet of Hi2.call_gs, and its random state."""
        from lietorch import SE3
        out = torch.load(self.root / f"packet_{i:05d}.pt")
        state = out.pop("random_state")
        for key in KF_FIELDS:
            out[key] = torch.stack([self._blob(name) for name in out[key]])
        if out["pose_updates"] is not None:
            out["pose_updates"] = SE3(out["pose_updates"])
        return out, state
