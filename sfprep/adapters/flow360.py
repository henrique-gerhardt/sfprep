"""FLOW360 / SLOF adapter (self-contained).

Layout:
    <root>/{train,test}/<sequence>/frames/NNNN.png
                                  /fflows/NNNN.npy   (forward, N -> N+1)
                                  /bflows/NNNN.npy   (backward, N -> N-1)

Sequence names repeat across train/ and test/, so sequences are namespaced by
their official split to stay globally unique. The official train/test split is
preserved; a slice of train becomes val.

The two flow directions do NOT share a sign convention. ``fflows`` is canonical
as stored; ``bflows`` is stored negated with respect to the frame1 -> frame2
contract, and is emitted with ``negated`` so the shard obeys it. Measured
2026-08-03 on flow360:test, SLOF ``singlerotation`` against the zero-flow
baseline, backward pairs only: identity -28.7%, **negated +8.0%**, negate_x
-1.8%, negate_y -22.6%. Only one of the four is a usable target, and it is not
the one this adapter shipped. The defect was invisible for two reasons: the
zero baseline is invariant under a sign flip, so no data check catches it, and
the dataset's own published evaluator reads ``fflow`` and never ``bflow``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PIL import Image

from ..registry import register
from ..schema import PairRecord, make_uid
from .base import Adapter


def _stems(folder: Path, suffix: str) -> List[str]:
    if not folder.is_dir():
        return []
    return sorted(p.stem for p in folder.iterdir() if p.suffix.lower() == suffix)


@register("flow360")
class Flow360Adapter(Adapter):
    default_flow_format = "npy_flow360"

    def discover(self, max_pairs: Optional[int] = None) -> List[PairRecord]:
        records: List[PairRecord] = []
        probe_hw = None

        train_seqs = sorted(p.name for p in (self.root / "train").iterdir() if p.is_dir())
        seq_split = {
            s: ("val" if (i % self.val_every == self.val_every - 1) else "train")
            for i, s in enumerate(train_seqs)
        }

        for official in ("train", "test"):
            split_dir = self.root / official
            if not split_dir.is_dir():
                continue
            for seq_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                frames = {s: seq_dir / "frames" / f"{s}.png" for s in _stems(seq_dir / "frames", ".png")}
                stems = sorted(frames)
                if probe_hw is None and stems:
                    w, h = Image.open(frames[stems[0]]).size
                    probe_hw = (h, w)
                split = "test" if official == "test" else seq_split[seq_dir.name]
                seq_id = f"{official}/{seq_dir.name}"

                for i, s in enumerate(stems[:-1]):
                    flow = seq_dir / "fflows" / f"{s}.npy"
                    if flow.is_file():
                        records.append(self._rec(seq_id, "forward", s, frames[s],
                                                 frames[stems[i + 1]], flow, split, probe_hw))
                for i, s in enumerate(stems[1:], start=1):
                    flow = seq_dir / "bflows" / f"{s}.npy"
                    if flow.is_file():
                        records.append(self._rec(seq_id, "backward", s, frames[s],
                                                 frames[stems[i - 1]], flow, split, probe_hw))
                if max_pairs is not None and len(records) >= max_pairs:
                    return records[:max_pairs]
        return records

    def _rec(self, seq_id, direction, idx, f1, f2, flow, split, hw) -> PairRecord:
        return PairRecord(
            uid=make_uid(self.name, seq_id, direction, idx),
            dataset=self.name, sequence=seq_id, direction=direction, frame_index=idx,
            frame1_rel=self.rel(f1), frame2_rel=self.rel(f2), flow_rel=self.rel(flow),
            flow_format=self.default_flow_format,
            height=hw[0], width=hw[1], split=split,
            flow_convention="negated" if direction == "backward" else self.default_convention,
        )
