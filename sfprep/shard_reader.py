"""Reference reader for the standard shards — the contract consumers rely on.

Yields normalized ERP frames + GT flow + validity per pair. This is the boundary
the OSLO-RAFT project (HEALPix sampling + SO(3) augmentation) wraps. Streams
shards rather than random-accessing a tar per item; the same shards can also be
read by the `webdataset` library unchanged.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
from PIL import Image


def iter_shard(shard_path: str | Path) -> Iterator[Dict[str, object]]:
    members: Dict[str, bytes] = {}
    current: Optional[str] = None
    with tarfile.open(shard_path, "r") as tar:
        for info in tar:
            uid = info.name.split(".", 1)[0]
            if current is not None and uid != current:
                yield _assemble(current, members)
                members = {}
            current = uid
            members[info.name] = tar.extractfile(info).read()
        if current is not None and members:
            yield _assemble(current, members)


def _assemble(uid: str, members: Dict[str, bytes]) -> Dict[str, object]:
    f1_key = next(k for k in members if k.startswith(f"{uid}.f1."))
    f2_key = next(k for k in members if k.startswith(f"{uid}.f2."))
    geom = np.load(io.BytesIO(members[f"{uid}.npz"]))
    return {
        "uid": uid,
        "frame1": np.array(Image.open(io.BytesIO(members[f1_key])).convert("RGB"), dtype=np.uint8),
        "frame2": np.array(Image.open(io.BytesIO(members[f2_key])).convert("RGB"), dtype=np.uint8),
        "flow": geom["flow"].astype(np.float32),   # [H, W, 2] ERP pixel displacement
        "valid": geom["valid"].astype(bool),       # [H, W]
        "meta": json.loads(members[f"{uid}.json"].decode("utf-8")),
    }


def list_shards(out_dir: str | Path, dataset: Optional[str] = None,
                split: Optional[str] = None) -> List[Path]:
    out_dir = Path(out_dir)
    index = json.loads((out_dir / "shard_index.json").read_text())
    return [out_dir / e["shard"] for e in index["shards"]
            if (not dataset or e["dataset"] == dataset) and (not split or e["split"] == split)]


def iter_split(out_dir: str | Path, dataset: Optional[str] = None,
               split: Optional[str] = None) -> Iterator[Dict[str, object]]:
    for shard in list_shards(out_dir, dataset, split):
        yield from iter_shard(shard)
