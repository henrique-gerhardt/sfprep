"""Stage 1: build the unified manifest from the datasets listed in datasets.toml.

Outputs (under config out_dir):
    manifest.jsonl   one PairRecord per line (source of truth)
    datasets.json    per-dataset summary + resolved roots + conventions
"""

from __future__ import annotations

import datetime as _dt
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

from . import adapters  # noqa: F401  (registers adapters)
from .config import Config, load_config
from .registry import get_adapter
from .schema import PairRecord, write_manifest


def _summarize(records: List[PairRecord], root: str, convention: str) -> dict:
    hw = (records[0].height, records[0].width) if records else (0, 0)
    return {
        "root": str(root),
        "pairs": len(records),
        "sequences": len(sorted({r.sequence for r in records})),
        "native_hw": [hw[0], hw[1]],
        "splits": dict(Counter(r.split for r in records)),
        "directions": dict(Counter(r.direction for r in records)),
        "flow_convention": convention,
    }


def build(config: Config, max_pairs: int | None = None) -> dict:
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: List[PairRecord] = []
    summary_datasets: Dict[str, dict] = {}
    roots: Dict[str, str] = {}

    for entry in config.enabled_datasets:
        if not Path(entry.root).is_dir():
            print(f"[skip] {entry.name}: root not found: {entry.root}")
            continue
        adapter_cls = get_adapter(entry.type)
        adapter = adapter_cls(entry.name, entry.root, entry.default_convention, config.val_every)
        records = adapter.discover(max_pairs=max_pairs)
        all_records.extend(records)
        roots[entry.name] = entry.root
        summary_datasets[entry.name] = _summarize(records, entry.root, entry.default_convention)
        summary_datasets[entry.name]["pin_convention"] = entry.pin_convention
        s = summary_datasets[entry.name]
        print(f"[{entry.name}] type={entry.type} pairs={s['pairs']} seqs={s['sequences']} "
              f"hw={s['native_hw']} splits={s['splits']} dirs={s['directions']}")

    dups = [u for u, c in Counter(r.uid for r in all_records).items() if c > 1]
    if dups:
        raise RuntimeError(f"Duplicate UIDs ({len(dups)}); first: {dups[:3]}")

    count = write_manifest(all_records, out_dir / "manifest.jsonl")
    summary = {
        "schema_version": 1,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "roots": roots,
        "datasets": summary_datasets,
        "totals": {"pairs": count, "splits": dict(Counter(r.split for r in all_records))},
    }
    (out_dir / "datasets.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {count} records -> {out_dir / 'manifest.jsonl'}")
    print(f"summary -> {out_dir / 'datasets.json'}  totals={summary['totals']['splits']}")
    return summary


def main(args) -> None:
    build(load_config(args.config), max_pairs=args.max_pairs_per_source)
