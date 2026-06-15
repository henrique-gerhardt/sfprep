"""Load the TOML dataset config (the one place you edit to aggregate datasets)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class DatasetEntry:
    name: str
    type: str
    root: str
    enabled: bool = True
    default_convention: str = "identity"
    pin_convention: bool = False   # if true, diagnosis reports but never overrides


@dataclass
class Config:
    out_dir: str = "data_manifest"
    shards_dir: str = "shards"
    val_every: int = 6
    datasets: List[DatasetEntry] = field(default_factory=list)

    @property
    def enabled_datasets(self) -> List[DatasetEntry]:
        return [d for d in self.datasets if d.enabled]


def load_config(path: str | Path = "datasets.toml") -> Config:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)

    names = set()
    datasets = []
    for entry in raw.get("dataset", []):
        for key in ("name", "type", "root"):
            if key not in entry:
                raise ValueError(f"dataset entry missing '{key}': {entry}")
        if entry["name"] in names:
            raise ValueError(f"Duplicate dataset name: {entry['name']}")
        names.add(entry["name"])
        datasets.append(DatasetEntry(
            name=entry["name"], type=entry["type"], root=entry["root"],
            enabled=entry.get("enabled", True),
            default_convention=entry.get("default_convention", "identity"),
            pin_convention=entry.get("pin_convention", False),
        ))

    return Config(
        out_dir=raw.get("out_dir", "data_manifest"),
        shards_dir=raw.get("shards_dir", "shards"),
        val_every=raw.get("val_every", 6),
        datasets=datasets,
    )
