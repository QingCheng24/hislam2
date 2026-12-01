"""Option output.export_depths: keyframe depth maps as 16-bit PNG (depth = value / 6553.5, as renders/depth_after_opt)."""
import os

import cv2
import numpy as np


def export_depths(path, frames, depths):
    os.makedirs(path, exist_ok=True)
    for frame, depth in zip(frames, depths):
        d = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        cv2.imwrite(f"{path}/{int(frame):06d}.png", np.clip(d * 6553.5, 0, 65535).astype(np.uint16))
