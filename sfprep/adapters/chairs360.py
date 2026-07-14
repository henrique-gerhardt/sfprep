"""Chairs-360 adapter: indexes the standalone generator's output (plan P2B).

The generator (sibling project `chairs360`, `python -m chairs360 generate`)
writes `meta.jsonl` + `frames/<scene>/<idx>_{1,2}.png` + `flow/<scene>/<idx>.flo`
with canonical [du_x, dv_y] flow — so the adapter only reads meta lines, never
pixels, and the convention is pinned to identity. Splits: the generator already
assigned them scene-consistently (same val_every rule as `split_by_sequence`);
the adapter TRUSTS the meta split so generator and shards can never disagree.
"""

from __future__ import annotations

import json
from typing import List, Optional

from ..registry import register
from ..schema import PairRecord, make_uid
from .base import Adapter


@register("chairs360")
class Chairs360Adapter(Adapter):
    default_flow_format = "flo"

    def discover(self, max_pairs: Optional[int] = None) -> List[PairRecord]:
        meta_path = self.root / "meta.jsonl"
        if not meta_path.is_file():
            raise FileNotFoundError(f"[{self.name}] missing {meta_path} — run the "
                                    "chairs360 generator first")
        records: List[PairRecord] = []
        with open(meta_path, "r", encoding="utf-8") as fh:
            for line in fh:
                m = json.loads(line)
                idx, seq = int(m["index"]), m["sequence"]
                records.append(PairRecord(
                    uid=make_uid(self.name, seq, "forward", f"{idx:06d}"),
                    dataset=self.name, sequence=seq, direction="forward",
                    frame_index=f"{idx:06d}",
                    frame1_rel=f"frames/{seq}/{idx:06d}_1.png",
                    frame2_rel=f"frames/{seq}/{idx:06d}_2.png",
                    flow_rel=f"flow/{seq}/{idx:06d}.flo",
                    flow_format=self.default_flow_format,
                    height=int(m["height"]), width=int(m["width"]),
                    split=m["split"], flow_convention="identity",
                ))
                if max_pairs is not None and len(records) >= max_pairs:
                    break
        return records
