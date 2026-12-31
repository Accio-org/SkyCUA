"""Normalized continuous coordinates and sparse joint spatial supervision."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

TARGET_MODES = ("soft_joint", "hard", "point_smooth")


def encode_point(x: float, y: float, grid_hw: tuple[int, int]) -> tuple[int, int]:
    r, c = grid_hw
    if min(r, c) <= 0 or not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError(f"Invalid normalized point or grid: {(x, y)}, {grid_hw}")
    col, dx = divmod(min(8*c-1, math.floor(8*c*x)), 8)
    row, dy = divmod(min(8*r-1, math.floor(8*r*y)), 8)
    return row*c + col, dy*8 + dx


def decode_point(j: int, u: int, grid_hw: tuple[int, int]) -> tuple[float, float]:
    r, c = grid_hw
    if min(r, c) <= 0 or not (0 <= j < r*c and 0 <= u < 64):
        raise ValueError("Invalid patch, offset or grid")
    return (j % c + (u % 8 + 0.5)/8)/c, (j // c + (u // 8 + 0.5)/8)/r


def decode_tensor(j: Tensor, u: Tensor, grid_hw: tuple[int, int]) -> Tensor:
    r, c = grid_hw
    return torch.stack(((j % c + (u % 8 + 0.5)/8)/c, (j // c + (u // 8 + 0.5)/8)/r), -1)


@dataclass(frozen=True)
class SpatialTarget:
    patch_indices: Tensor   # [S], center first
    t: Tensor               # [S] positive patch marginal
    v: Tensor               # [S,64] conditional offset probabilities
    center_patch: int
    center_offset: int
    discarded_mass: float
    underflow: bool

    def to(self, device: str | torch.device) -> SpatialTarget:
        return SpatialTarget(self.patch_indices.to(device), self.t.to(device), self.v.to(device),
                             self.center_patch, self.center_offset, self.discarded_mass, self.underflow)


def _axis(center: float, side: int, limits: tuple[float, float] | None) -> dict[int, np.ndarray]:
    """Integrate within intersecting 4-pixel subcells, grouping by 32-pixel patch."""
    mean = center * side
    lo, hi = (0., float(side)) if limits is None else (limits[0]*side, limits[1]*side)
    sigma = 3. if limits is None else min(16., max(2., (hi-lo)/6))
    lo, hi = max(lo, mean-3*sigma), min(hi, mean+3*sigma)
    scale = sigma * math.sqrt(2)
    result: dict[int, np.ndarray] = {}
    for i in range(math.floor(lo/4), math.ceil(hi/4)):
        left, right = max(lo, 4*i), min(hi, 4*i+4)
        mass = (math.erf((right-mean)/scale) - math.erf((left-mean)/scale))/2
        if mass > 0:
            if i//8 not in result:
                result[i//8] = np.zeros(8, dtype=np.float64)
            result[i//8][i % 8] = mass
    return result


def validate_label(point: Sequence[float] | None, bbox: Sequence[float] | None) -> tuple[float, float]:
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"Invalid normalized xyxy box {bbox}")
        if point is None:
            point = ((x1+x2)/2, (y1+y2)/2)
        if not (x1 <= point[0] <= x2 and y1 <= point[1] <= y2):
            raise ValueError("Contradictory point and box")
    if point is None or len(point) != 2 or not all(0 <= x <= 1 for x in point):
        raise ValueError("Missing or invalid point")
    return point[0], point[1]


def build_spatial_target(
    grid_hw: tuple[int, int], point: Sequence[float] | None = None,
    bbox: Sequence[float] | None = None, target_mode: str = "soft_joint",
) -> SpatialTarget:
    if target_mode not in TARGET_MODES:
        raise ValueError(target_mode)
    x, y = validate_label(point, bbox)
    j, u = encode_point(x, y, grid_hw)
    rows, cols = grid_hw
    weights: dict[int, np.ndarray] = {}
    if target_mode != "hard":
        box = bbox if target_mode == "soft_joint" else None
        xs = _axis(x, 32*cols, None if box is None else (box[0], box[2]))
        ys = _axis(y, 32*rows, None if box is None else (box[1], box[3]))
        for iy, vy in ys.items():
            for ix, vx in xs.items():
                weights[iy*cols+ix] = np.outer(vy, vx).reshape(64)
    total = sum(float(w.sum()) for w in weights.values())
    if total > 0:
        for w in weights.values():
            w *= 0.75 / total
    weights.setdefault(j, np.zeros(64))[u] += 0.25 if total else 1.
    other = sorted((k for k in weights if k != j), key=lambda k: (-weights[k].sum(), k))
    keep = [j] + other[:8]
    joint = torch.from_numpy(np.stack([weights[k] for k in keep]))
    marginal = joint.sum(1)
    retained = marginal.sum()
    return SpatialTarget(torch.tensor(keep), marginal/retained, joint/marginal[:, None], j, u,
                         max(0., 1-float(retained)), target_mode != "hard" and not total)
