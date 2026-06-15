"""Stage 3: materialize the manifest into normalized, sharded, regenerable data.

Each frame pair becomes members of a tar shard (WebDataset layout), grouped by
(dataset, split), keyed by record UID:
    <uid>.f1.jpg / .f2.jpg   frames, JPEG q95 ERP (PNG with --lossless)
    <uid>.npz                compressed flow float16 [H,W,2] (convention applied)
                             + valid uint8 [H,W] (finite flow AND dataset mask)
    <uid>.json               per-pair meta

Shards are local-only and fully regenerable from manifest + raw datasets, so the
large data never has to be uploaded. --resume skips existing shards.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from .config import load_config
from .flow_io import apply_convention, read_flow, read_mask
from .schema import PairRecord, load_manifest


def _encode_frame(path: Path, lossless: bool, quality: int) -> tuple[str, bytes]:
    image = Image.open(path).convert("RGB")
    buffer = io.BytesIO()
    if lossless:
        image.save(buffer, format="PNG")
        return "png", buffer.getvalue()
    image.save(buffer, format="JPEG", quality=quality)
    return "jpg", buffer.getvalue()


def _members(record: PairRecord, root: Path, lossless: bool, quality: int) -> Dict[str, bytes]:
    ext, f1 = _encode_frame(root / record.frame1_rel, lossless, quality)
    _, f2 = _encode_frame(root / record.frame2_rel, lossless, quality)

    flow = apply_convention(read_flow(root / record.flow_rel, record.flow_format),
                            record.flow_convention)
    valid = np.isfinite(flow).all(axis=-1)
    if record.mask_rel:
        mask = read_mask(root / record.mask_rel)
        if mask.shape == valid.shape:
            valid &= mask
    flow = np.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)

    geom = io.BytesIO()
    np.savez_compressed(geom, flow=flow, valid=valid.astype(np.uint8))
    meta = {
        "uid": record.uid, "dataset": record.dataset, "sequence": record.sequence,
        "direction": record.direction, "frame_index": record.frame_index,
        "height": int(flow.shape[0]), "width": int(flow.shape[1]),
        "flow_convention": record.flow_convention, "split": record.split,
        "frame1_rel": record.frame1_rel, "frame2_rel": record.frame2_rel,
    }
    return {
        f"{record.uid}.f1.{ext}": f1,
        f"{record.uid}.f2.{ext}": f2,
        f"{record.uid}.npz": geom.getvalue(),
        f"{record.uid}.json": json.dumps(meta, separators=(",", ":")).encode("utf-8"),
    }


def _write_shard(path: Path, records: List[PairRecord], root: Path,
                 lossless: bool, quality: int) -> int:
    tmp = path.with_suffix(".tar.tmp")
    written = 0
    with tarfile.open(tmp, "w") as tar:
        for record in records:
            try:
                members = _members(record, root, lossless, quality)
            except (FileNotFoundError, ValueError) as exc:
                print(f"  [warn] skip {record.uid} ({record.dataset}): {exc}")
                continue
            for member_name, payload in members.items():
                info = tarfile.TarInfo(name=member_name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            written += 1
    tmp.replace(path)
    return written


def main(args) -> None:
    config = load_config(args.config)
    mdir = Path(config.out_dir)
    out_dir = Path(args.out_dir or config.shards_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_manifest(mdir / "manifest.jsonl")
    summary = json.loads((mdir / "datasets.json").read_text())
    roots = {k: Path(v) for k, v in summary["roots"].items()}

    groups: Dict[tuple, List[PairRecord]] = defaultdict(list)
    for r in records:
        if args.datasets and r.dataset not in args.datasets:
            continue
        if args.splits and r.split not in args.splits:
            continue
        groups[(r.dataset, r.split)].append(r)

    shard_index, total = [], 0
    for (dataset, split), recs in sorted(groups.items()):
        recs.sort(key=lambda r: r.uid)
        if args.limit:
            recs = recs[: args.limit]
        n_shards = (len(recs) + args.shard_size - 1) // args.shard_size
        print(f"[{dataset}/{split}] {len(recs)} pairs -> {n_shards} shards")
        for s in range(n_shards):
            chunk = recs[s * args.shard_size:(s + 1) * args.shard_size]
            shard_path = out_dir / f"{dataset}-{split}-{s:05d}.tar"
            if args.resume and shard_path.is_file():
                print(f"  resume: skip {shard_path.name}")
                shard_index.append({"shard": shard_path.name, "dataset": dataset,
                                    "split": split, "pairs": len(chunk), "skipped": True})
                total += len(chunk)
                continue
            written = _write_shard(shard_path, chunk, roots[dataset], args.lossless, args.quality)
            mb = shard_path.stat().st_size / 1e6
            print(f"  {shard_path.name}: {written} pairs, {mb:.1f} MB")
            shard_index.append({"shard": shard_path.name, "dataset": dataset, "split": split,
                                "pairs": written, "size_mb": round(mb, 2)})
            total += written

    index = {"manifest_dir": str(mdir), "shard_size": args.shard_size,
             "frame_format": "png" if args.lossless else "jpg",
             "total_pairs": total, "shards": shard_index}
    (out_dir / "shard_index.json").write_text(json.dumps(index, indent=2))
    print(f"\nmaterialized {total} pairs into {len(shard_index)} shards -> {out_dir}")
