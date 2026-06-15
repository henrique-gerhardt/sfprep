"""Replica-360 adapter (arXiv 2301.11880 tangent-images dataset).

Layout per sequence directory:
    NNNN_rgb_pano.jpg
    NNNN_opticalflow_forward_pano.flo    (N -> N+1)
    NNNN_opticalflow_backward_pano.flo   (N -> N-1)
    NNNN_mask_pano.png
    NNNN_depth_pano.dpt
"""

from __future__ import annotations

import re
from typing import List, Optional

from ..flow_io import read_flo
from ..registry import register
from ..schema import PairRecord, make_uid
from .base import Adapter

_RGB = re.compile(r"^(\d+)_rgb_pano\.jpg$")


@register("replica360")
class Replica360Adapter(Adapter):
    default_flow_format = "flo"

    def discover(self, max_pairs: Optional[int] = None) -> List[PairRecord]:
        seq_dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        seq_split = self.split_by_sequence([p.name for p in seq_dirs])
        records: List[PairRecord] = []
        hw = None

        for seq_dir in seq_dirs:
            indices = sorted(m.group(1) for m in (_RGB.match(p.name) for p in seq_dir.iterdir()) if m)
            index_set = set(indices)
            if hw is None and indices:
                f0 = seq_dir / f"{indices[0]}_opticalflow_forward_pano.flo"
                if f0.is_file():
                    h, w, _ = read_flo(f0).shape
                    hw = (h, w)

            for i in indices:
                pad = len(i)
                nxt, prv = f"{int(i)+1:0{pad}d}", f"{int(i)-1:0{pad}d}"
                rgb = seq_dir / f"{i}_rgb_pano.jpg"
                mask = seq_dir / f"{i}_mask_pano.png"
                depth = seq_dir / f"{i}_depth_pano.dpt"
                fwd = seq_dir / f"{i}_opticalflow_forward_pano.flo"
                bwd = seq_dir / f"{i}_opticalflow_backward_pano.flo"
                if fwd.is_file() and nxt in index_set:
                    records.append(self._rec(seq_dir.name, "forward", i, rgb,
                                             seq_dir / f"{nxt}_rgb_pano.jpg", fwd, mask, depth,
                                             seq_split[seq_dir.name], hw))
                if bwd.is_file() and prv in index_set:
                    records.append(self._rec(seq_dir.name, "backward", i, rgb,
                                             seq_dir / f"{prv}_rgb_pano.jpg", bwd, mask, depth,
                                             seq_split[seq_dir.name], hw))
                if max_pairs is not None and len(records) >= max_pairs:
                    return records[:max_pairs]
        return records

    def _rec(self, seq, direction, idx, f1, f2, flow, mask, depth, split, hw) -> PairRecord:
        return PairRecord(
            uid=make_uid(self.name, seq, direction, idx),
            dataset=self.name, sequence=seq, direction=direction, frame_index=idx,
            frame1_rel=self.rel(f1), frame2_rel=self.rel(f2), flow_rel=self.rel(flow),
            flow_format=self.default_flow_format, height=hw[0], width=hw[1], split=split,
            mask_rel=self.rel(mask) if mask.is_file() else None,
            depth_rel=self.rel(depth) if depth.is_file() else None,
            flow_convention=self.default_convention,
        )
