"""Canonical pair schema and manifest I/O.

The manifest is the single source of truth: one small JSON line per frame pair,
referencing the original dataset files. It is portable and version-controlled;
the large normalized shards are regenerated from it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

SCHEMA_VERSION = 1

# Native flow encodings; flow_io.read_flow dispatches on this.
FLOW_FORMATS = ("flo", "npy_flow360")


@dataclass
class PairRecord:
    """One directed frame pair, in a dataset-agnostic schema."""

    uid: str
    dataset: str
    sequence: str
    direction: str            # "forward" | "backward"
    frame_index: str

    frame1_rel: str           # paths relative to the dataset root (portable)
    frame2_rel: str
    flow_rel: str
    flow_format: str

    height: int
    width: int
    split: str                # "train" | "val" | "test"

    mask_rel: Optional[str] = None
    depth_rel: Optional[str] = None
    flow_convention: str = "identity"
    extra: Dict[str, str] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"), sort_keys=True)

    @staticmethod
    def from_json(line: str) -> "PairRecord":
        return PairRecord(**json.loads(line))


def make_uid(dataset: str, sequence: str, direction: str, frame_index: str) -> str:
    key = f"{dataset}/{sequence}/{direction}/{frame_index}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def write_manifest(records: Iterable[PairRecord], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.to_json() + "\n")
            count += 1
    return count


def read_manifest(path: str | Path) -> Iterator[PairRecord]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield PairRecord.from_json(line)


def load_manifest(path: str | Path) -> List[PairRecord]:
    return list(read_manifest(path))
