"""Base adapter: turn one raw dataset folder into canonical PairRecords.

Adapters only index files and assign splits. They never read pixels (except a
single probe for the native resolution). All heavy reading happens in
materialize.py, driven by the manifest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

from ..schema import PairRecord

# Set by @register(...) on each subclass.
type_name: str = "base"


class Adapter(ABC):
    default_flow_format: str = "flo"

    def __init__(self, name: str, root: str | Path, default_convention: str = "identity",
                 val_every: int = 6) -> None:
        self.name = name
        self.root = Path(root)
        self.default_convention = default_convention
        self.val_every = max(1, val_every)
        if not self.root.is_dir():
            raise FileNotFoundError(f"[{name}] root not found: {self.root}")

    def rel(self, path: Path) -> str:
        return str(path.relative_to(self.root))

    @abstractmethod
    def discover(self, max_pairs: Optional[int] = None) -> List[PairRecord]:
        ...

    def split_by_sequence(self, sequences: List[str]) -> Dict[str, str]:
        """Deterministic sequence-level holdout so no sequence leaks across splits."""
        ordered = sorted(set(sequences))
        return {
            seq: ("val" if (i % self.val_every == self.val_every - 1) else "train")
            for i, seq in enumerate(ordered)
        }
