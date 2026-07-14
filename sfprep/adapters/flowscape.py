"""FlowScape adapter (PanoFlow's release of the Flow360 city-driving data).

Layout:
    <root>/{train,test}/{sunny,cloud,fog,rain}/
        img/MAP_X_Y/NNNNNN.jpg       (100 frames)
        flow/MAP_X_Y/NNNNNN.flo      (99 forward flows, N -> N+1)
        valid/MAP_X_Y/NNNNNN.jpg     (per-frame validity masks)
        flow_viz/, semantic/         (ignored)

Two split subtleties this adapter encodes:
  - The SAME map appears under several weather conditions (same scene, different
    sky) — the train/val carve therefore groups by MAP NAME across weathers, so
    no scene straddles the split via a weather variant.
  - MAP names also repeat between official train/ and test/; sequences are
    namespaced by the official split (like the flow360 adapter) and official
    test stays split="test".
"""

from __future__ import annotations

from typing import List, Optional

from ..flow_io import read_flo
from ..registry import register
from ..schema import PairRecord, make_uid
from .base import Adapter

WEATHERS = ("sunny", "cloud", "fog", "rain")


@register("flowscape")
class FlowScapeAdapter(Adapter):
    default_flow_format = "flo"

    def discover(self, max_pairs: Optional[int] = None) -> List[PairRecord]:
        records: List[PairRecord] = []
        probe_hw = None

        train_maps = sorted({
            m.name
            for w in WEATHERS
            for m in ((self.root / "train" / w / "img").iterdir()
                      if (self.root / "train" / w / "img").is_dir() else [])
            if m.is_dir()
        })
        map_split = self.split_by_sequence(train_maps)

        for official in ("train", "test"):
            for weather in WEATHERS:
                base = self.root / official / weather
                img_root = base / "img"
                if not img_root.is_dir():
                    continue
                for map_dir in sorted(p for p in img_root.iterdir() if p.is_dir()):
                    stems = sorted(p.stem for p in map_dir.iterdir()
                                   if p.suffix.lower() == ".jpg")
                    stem_set = set(stems)
                    seq = f"{official}/{weather}/{map_dir.name}"
                    split = "test" if official == "test" else map_split[map_dir.name]
                    for i, s in enumerate(stems[:-1]):
                        flow = base / "flow" / map_dir.name / f"{s}.flo"
                        nxt = stems[i + 1]
                        if not flow.is_file() or nxt not in stem_set:
                            continue
                        if probe_hw is None:
                            h, w, _ = read_flo(flow).shape
                            probe_hw = (h, w)
                        mask = base / "valid" / map_dir.name / f"{s}.jpg"
                        records.append(PairRecord(
                            uid=make_uid(self.name, seq, "forward", s),
                            dataset=self.name, sequence=seq, direction="forward",
                            frame_index=s,
                            frame1_rel=self.rel(map_dir / f"{s}.jpg"),
                            frame2_rel=self.rel(map_dir / f"{nxt}.jpg"),
                            flow_rel=self.rel(flow),
                            flow_format=self.default_flow_format,
                            height=probe_hw[0], width=probe_hw[1], split=split,
                            mask_rel=self.rel(mask) if mask.is_file() else None,
                            flow_convention=self.default_convention,
                        ))
                        if max_pairs is not None and len(records) >= max_pairs:
                            return records
        return records
