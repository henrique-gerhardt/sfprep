"""MPF-Net adapter (ECCV 2022): City_* and EFTs_Car_* subsets.

Each subset directory holds:
    flow/  ..._Optical_Flow_Frame_NNNNN.flo   (forward, N -> N+1)
    image/ Frame_NNNNN.png

Flow and image counts can disagree (e.g. 1325 flows vs 2000 images). Pairing
joins on frame index and keeps only indices with both a flow file and the N+1
image. Each subset folder is treated as one sequence.
"""

from __future__ import annotations

import re
from typing import List, Optional

from PIL import Image

from ..registry import register
from ..schema import PairRecord, make_uid
from .base import Adapter

_FLOW_IDX = re.compile(r"Frame_(\d+)\.flo$")


@register("mpf")
class MpfAdapter(Adapter):
    default_flow_format = "flo"

    def discover(self, max_pairs: Optional[int] = None) -> List[PairRecord]:
        subsets = sorted(p for p in self.root.iterdir()
                         if p.is_dir() and (p / "flow").is_dir() and (p / "image").is_dir())
        seq_split = self.split_by_sequence([p.name for p in subsets])
        records: List[PairRecord] = []
        hw = None

        for subset in subsets:
            flows = {}
            for fp in (subset / "flow").iterdir():
                m = _FLOW_IDX.search(fp.name)
                if m:
                    flows[m.group(1)] = fp
            for idx in sorted(flows):
                pad = len(idx)
                img1 = subset / "image" / f"Frame_{idx}.png"
                img2 = subset / "image" / f"Frame_{int(idx)+1:0{pad}d}.png"
                if not (img1.is_file() and img2.is_file()):
                    continue
                if hw is None:
                    w, h = Image.open(img1).size
                    hw = (h, w)
                records.append(PairRecord(
                    uid=make_uid(self.name, subset.name, "forward", idx),
                    dataset=self.name, sequence=subset.name, direction="forward",
                    frame_index=idx, frame1_rel=self.rel(img1), frame2_rel=self.rel(img2),
                    flow_rel=self.rel(flows[idx]), flow_format=self.default_flow_format,
                    height=hw[0], width=hw[1], split=seq_split[subset.name],
                    flow_convention=self.default_convention,
                ))
                if max_pairs is not None and len(records) >= max_pairs:
                    return records[:max_pairs]
        return records
