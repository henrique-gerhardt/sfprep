"""FLOW360 / SLOF adapter (self-contained).

Layout:
    <root>/{train,test}/<sequence>/frames/NNNN.png
                                  /fflows/NNNN.npy   (forward, N -> N+1)
                                  /bflows/NNNN.npy   (backward, N -> N-1)

Sequence names repeat across train/ and test/, so sequences are namespaced by
their official split to stay globally unique. The official train/test split is
preserved; a slice of train becomes val.

The two flow directions do NOT share a sign convention, and ``fflows`` is the
one that is wrong. Both files store a vector pointing at the *previous* frame,
so ``fflows/N.npy`` is the negative of the N -> N+1 motion this project's shard
contract requires, while ``bflows/N.npy`` already is the N -> N-1 motion.

Measured 2026-08-03 on flow360:test with frozen TorchVision RAFT-large
(independently trained, unambiguous convention), improvement over the zero-flow
baseline, geodesic global:

    direction   identity   negated
    forward      -82.1%     +39.5%
    backward     +49.3%     -75.5%

Hence ``negated`` forward, ``identity`` backward. Two traps here, both of which
this project fell into first:

* The zero baseline is invariant under a sign flip, so no statistic computed
  from the ground truth alone can detect the defect. It takes a predictor.
* **A model trained against the reversed target reproduces its own published
  table exactly.** SLOF's checkpoints do: our re-implementation of their
  evaluator matches their shipped CSVs to six significant figures while their
  models predict physically reversed motion. Reproducing a paper is a check on
  the pipeline, never on the convention, and SLOF is therefore useless as an
  arbiter of sign. Their own evaluator never reads ``bflow`` at all.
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
            flow_convention="identity" if direction == "backward" else "negated",
        )
