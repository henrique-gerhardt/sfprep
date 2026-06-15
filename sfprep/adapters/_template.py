"""TEMPLATE — copy this file to add a new dataset (e.g. FlowScape).

Steps to add a dataset:
  1. Copy this file to sfprep/adapters/<yourdataset>.py
  2. Change @register("template") to @register("<yourtype>")
  3. Implement discover(): walk the dataset, emit one PairRecord per directed
     frame pair. Only index files here — do not read pixels (except one probe
     for height/width).
  4. Import it in sfprep/adapters/__init__.py so it registers.
  5. Add a [[dataset]] block in datasets.toml with type = "<yourtype>".
  6. Run: python -m sfprep diagnose   (verify the flow sign/axis convention)

A PairRecord needs:
  - frame1_rel / frame2_rel : frame paths RELATIVE to the dataset root
  - flow_rel + flow_format  : "flo" (Middlebury) or "npy_flow360", or add a
                              reader in flow_io.read_flow for a new format
  - direction               : "forward" (N->N+1) or "backward" (N->N-1)
  - height / width          : native ERP resolution
  - mask_rel / depth_rel    : optional
The flow_convention is filled from the config default and refined by `diagnose`.
"""

from __future__ import annotations

from typing import List, Optional

from ..registry import register
from ..schema import PairRecord, make_uid
from .base import Adapter


@register("template")
class TemplateAdapter(Adapter):
    default_flow_format = "flo"  # or "npy_flow360"

    def discover(self, max_pairs: Optional[int] = None) -> List[PairRecord]:
        records: List[PairRecord] = []

        # --- replace this block with your dataset's directory walk ---
        sequences = sorted(p for p in self.root.iterdir() if p.is_dir())
        seq_split = self.split_by_sequence([p.name for p in sequences])

        for seq_dir in sequences:
            # discover frames + flow files, find native (height, width), then:
            #
            # records.append(PairRecord(
            #     uid=make_uid(self.name, seq_dir.name, "forward", idx),
            #     dataset=self.name, sequence=seq_dir.name, direction="forward",
            #     frame_index=idx, frame1_rel=self.rel(img1), frame2_rel=self.rel(img2),
            #     flow_rel=self.rel(flow), flow_format=self.default_flow_format,
            #     height=H, width=W, split=seq_split[seq_dir.name],
            #     flow_convention=self.default_convention,
            # ))
            #
            if max_pairs is not None and len(records) >= max_pairs:
                return records[:max_pairs]
        return records
