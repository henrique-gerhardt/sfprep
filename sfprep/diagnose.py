"""Stage 2: diagnose each dataset's flow sign/axis convention.

Warps frame2 -> frame1 under every candidate convention and measures photometric
error vs zero-flow. The best convention is written into the manifest, but only
when the diagnosis is conclusive (beats zero by --min-improvement); otherwise the
config default is kept. Small-motion datasets (e.g. FLOW360) are often
inconclusive and should rely on their validated default.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from .config import load_config
from .flow_io import (FLOW_CONVENTIONS, apply_convention, read_flow, resize_flow,
                      warp_photometric_error)
from .schema import PairRecord, load_manifest, write_manifest


def _rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def diagnose_dataset(records: List[PairRecord], root: Path, samples: int) -> dict:
    rng = np.random.default_rng(0)
    pick = rng.choice(len(records), size=min(samples, len(records)), replace=False)
    errors: Dict[str, list] = {name: [] for name in FLOW_CONVENTIONS}
    zero: list = []
    for i in pick:
        r = records[int(i)]
        f1, f2 = _rgb(root / r.frame1_rel), _rgb(root / r.frame2_rel)
        flow = resize_flow(read_flow(root / r.flow_rel, r.flow_format), f1.shape[:2])
        zero.append(warp_photometric_error(f1, f2, np.zeros_like(flow)))
        for name in FLOW_CONVENTIONS:
            errors[name].append(warp_photometric_error(f1, f2, apply_convention(flow, name)))
    means = {n: float(np.nanmean(v)) for n, v in errors.items()}
    z = float(np.nanmean(zero))
    best = min(means, key=means.get)
    return {
        "samples": int(len(pick)), "zero_flow_error": z, "convention_errors": means,
        "best_convention": best, "best_error": means[best],
        "improvement_vs_zero_pct": 100.0 * (z - means[best]) / z if z else 0.0,
    }


def main(args) -> None:
    config = load_config(args.config)
    mdir = Path(config.out_dir)
    records = load_manifest(mdir / "manifest.jsonl")
    summary = json.loads((mdir / "datasets.json").read_text())
    roots = {k: Path(v) for k, v in summary["roots"].items()}

    by_dataset: Dict[str, List[PairRecord]] = {}
    for r in records:
        by_dataset.setdefault(r.dataset, []).append(r)

    diagnosed: Dict[str, str] = {}
    for name, recs in by_dataset.items():
        result = diagnose_dataset(recs, roots[name], args.samples)
        default = summary["datasets"][name].get("flow_convention", "identity")
        pinned = summary["datasets"][name].get("pin_convention", False)
        conclusive = result["improvement_vs_zero_pct"] >= args.min_improvement
        if pinned:
            final = default
            tag = f"PINNED -> keep '{default}'"
        elif conclusive:
            final = result["best_convention"]
            tag = "OK"
        else:
            final = default
            tag = f"INCONCLUSIVE<{args.min_improvement:.0f}% -> keep '{default}'"
        result.update(conclusive=conclusive, pinned=pinned,
                      default_convention=default, final_convention=final)
        summary["datasets"][name]["flow_convention"] = final
        summary["datasets"][name]["convention_diagnosis"] = result
        diagnosed[name] = final
        print(f"[{name}] best={result['best_convention']} err={result['best_error']:.3f} "
              f"vs zero={result['zero_flow_error']:.3f} "
              f"(+{result['improvement_vs_zero_pct']:.1f}%) [{tag}]")
        ranked = sorted(result["convention_errors"].items(), key=lambda kv: kv[1])
        print("   ranked:", ", ".join(f"{n}:{e:.2f}" for n, e in ranked[:4]))

    (mdir / "datasets.json").write_text(json.dumps(summary, indent=2))
    if args.apply:
        for r in records:
            r.flow_convention = diagnosed.get(r.dataset, r.flow_convention)
        write_manifest(records, mdir / "manifest.jsonl")
        print(f"\napplied conventions into manifest: {diagnosed}")
    else:
        print("\nre-run with --apply to write conventions into the manifest")
