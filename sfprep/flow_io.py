"""Readers for native flow formats, plus sign/axis convention helpers.

Everything here is ERP-space and depends only on numpy / Pillow / OpenCV, so it
runs anywhere. No spherical/HEALPix code lives here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Sign/axis conventions a dataset's flow might use, relative to "destination =
# pixel + flow". The diagnosis picks whichever warps frame2 onto frame1 best.
FLOW_CONVENTIONS = (
    "identity", "negated", "negate_x", "negate_y",
    "swap_xy", "swap_xy_negated", "swap_xy_negate_x", "swap_xy_negate_y",
)

_FLO_MAGIC = 202021.25
_DPT_MAGIC = 202021.25


def read_flo(path: str | Path) -> np.ndarray:
    """Middlebury .flo -> float32 [H, W, 2] pixel displacement."""
    with open(path, "rb") as handle:
        magic = np.frombuffer(handle.read(4), np.float32)[0]
        if abs(float(magic) - _FLO_MAGIC) > 1e-3:
            raise ValueError(f"Bad .flo magic {magic} in {path}")
        width = int(np.frombuffer(handle.read(4), np.int32)[0])
        height = int(np.frombuffer(handle.read(4), np.int32)[0])
        data = np.frombuffer(handle.read(2 * width * height * 4), np.float32)
    return data.reshape(height, width, 2).astype(np.float32, copy=True)


def read_dpt(path: str | Path) -> np.ndarray:
    """Sintel .dpt depth -> float32 [H, W]."""
    with open(path, "rb") as handle:
        magic = np.frombuffer(handle.read(4), np.float32)[0]
        if abs(float(magic) - _DPT_MAGIC) > 1e-3:
            raise ValueError(f"Bad .dpt magic {magic} in {path}")
        width = int(np.frombuffer(handle.read(4), np.int32)[0])
        height = int(np.frombuffer(handle.read(4), np.int32)[0])
        data = np.frombuffer(handle.read(width * height * 4), np.float32)
    return data.reshape(height, width).astype(np.float32, copy=True)


def read_flow360_npy(path: str | Path) -> np.ndarray:
    """FLOW360/SLOF .npy -> float32 [H, W, 2], handling channel-first storage."""
    flow = np.load(path)
    if flow.ndim != 3:
        raise ValueError(f"Expected 3D flow, got {flow.shape} from {path}")
    if flow.shape[0] in (2, 3) and flow.shape[-1] not in (2, 3):
        flow = np.moveaxis(flow, 0, -1)
    if flow.shape[-1] < 2:
        raise ValueError(f"Expected flow last dim >= 2, got {flow.shape} from {path}")
    return flow[..., :2].astype(np.float32, copy=True)


def read_flow(path: str | Path, flow_format: str) -> np.ndarray:
    if flow_format == "flo":
        return read_flo(path)
    if flow_format == "npy_flow360":
        return read_flow360_npy(path)
    raise ValueError(f"Unsupported flow_format: {flow_format}")


def read_mask(path: str | Path) -> np.ndarray:
    """Mask PNG -> bool [H, W] (True = valid)."""
    from PIL import Image

    return np.array(Image.open(path).convert("L")) > 127


def apply_convention(flow: np.ndarray, name: str) -> np.ndarray:
    """Apply a sign/axis convention to flow [..., 2]."""
    x, y = flow[..., 0], flow[..., 1]
    table = {
        "identity": (x, y), "negated": (-x, -y),
        "negate_x": (-x, y), "negate_y": (x, -y),
        "swap_xy": (y, x), "swap_xy_negated": (-y, -x),
        "swap_xy_negate_x": (-y, x), "swap_xy_negate_y": (y, -x),
    }
    if name not in table:
        raise ValueError(f"Unsupported convention: {name}")
    nx, ny = table[name]
    return np.stack([nx, ny], axis=-1).astype(np.float32, copy=False)


def warp_photometric_error(frame1: np.ndarray, frame2: np.ndarray,
                           flow: np.ndarray, erp_wrap: bool = True) -> float:
    """Mean abs error of frame2 warped to frame1 by `flow` (ERP horizontal wrap).

    The correct convention warps frame2 onto frame1 best; compare against
    zero-flow. Lower is better.
    """
    import cv2

    height, width = frame1.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    map_x = (grid_x + flow[..., 0]).astype(np.float32)
    map_y = (grid_y + flow[..., 1]).astype(np.float32)
    if erp_wrap:
        map_x = np.mod(map_x, float(width)).astype(np.float32)
    border = cv2.BORDER_WRAP if erp_wrap else cv2.BORDER_REPLICATE
    warped = cv2.remap(frame2, map_x, map_y, cv2.INTER_LINEAR, borderMode=border)
    valid = np.isfinite(flow).all(axis=-1)
    if valid.sum() == 0:
        return float("nan")
    diff = np.abs(warped.astype(np.float32) - frame1.astype(np.float32)).mean(axis=-1)
    return float(diff[valid].mean())


def resize_flow(flow: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Resize a flow field to [H, W], scaling vectors proportionally."""
    import cv2

    h, w = hw
    fh, fw = flow.shape[:2]
    if (fh, fw) == (h, w):
        return flow
    out = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
    out[..., 0] *= w / fw
    out[..., 1] *= h / fh
    return out
