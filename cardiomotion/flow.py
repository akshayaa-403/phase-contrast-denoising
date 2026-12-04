"""Dense optical flow: how far every pixel moved between a reference frame and other frames.

Two interchangeable estimators with the same call signature, ``flow(ref, frames) -> (B, H, W, 2)``:

* :class:`FarnebackFlow` - classical polynomial-expansion flow (OpenCV). The primary method.
* :class:`RaftFlow` - RAFT-small, a learned estimator with torchvision's pretrained weights.
  Needs the optional ``raft`` extra (torch + torchvision).
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import ANALYSIS


class FarnebackFlow:
    """Classical dense optical flow (OpenCV). flow(ref, frames) -> (B, H, W, 2) pixel displacements."""

    name = "farneback"

    def __init__(self, p: dict):
        self.p = p

    def __call__(self, ref: np.ndarray, frames: np.ndarray) -> np.ndarray:
        r = (ref * 255).astype(np.uint8)
        out = []
        for f in frames:
            out.append(
                cv2.calcOpticalFlowFarneback(
                    r,
                    (f * 255).astype(np.uint8),
                    None,
                    self.p["pyr_scale"],
                    self.p["levels"],
                    self.p["winsize"],
                    self.p["iterations"],
                    self.p["poly_n"],
                    self.p["poly_sigma"],
                    0,
                )
            )
        return np.stack(out)


class RaftFlow:
    """Learned optical flow: RAFT-small with torchvision's pretrained weights (no training needed)."""

    name = "raft"

    def __init__(self, device: str | None = None, updates: int = 12, batch: int = 8):
        import torch
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        self.torch = torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).to(device).eval()
        self.device, self.updates, self.batch = device, updates, batch

    def _prep(self, x, ph, pw):
        import torch.nn.functional as F

        t = self.torch.from_numpy(np.ascontiguousarray(x)).float()[:, None].repeat(1, 3, 1, 1) * 2 - 1
        return F.pad(t, (0, pw, 0, ph), mode="replicate")

    def __call__(self, ref: np.ndarray, frames: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            H, W = ref.shape
            ph, pw = (-H) % 8, (-W) % 8
            r = self._prep(ref[None], ph, pw).to(self.device)
            out = []
            for i in range(0, len(frames), self.batch):
                b = self._prep(frames[i : i + self.batch], ph, pw).to(self.device)
                fl = self.model(r.expand(len(b), -1, -1, -1), b, num_flow_updates=self.updates)[-1]
                out.append(fl[:, :, :H, :W].permute(0, 2, 3, 1).cpu().numpy())
            return np.concatenate(out)


def make_flow(method: str, cfg: dict = ANALYSIS):
    """``"farneback"`` or ``"raft"`` -> a flow estimator configured with the frozen settings."""
    if method == "farneback":
        return FarnebackFlow(cfg["farneback"])
    if method == "raft":
        return RaftFlow(updates=cfg["raft_updates"])
    raise ValueError(method)
