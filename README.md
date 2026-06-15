# sphereflow-dataprep

Normalize **N 360° optical-flow datasets into one coherent standard dataset** for
spherical optical-flow training (consumed by the OSLO-RAFT project). You list
datasets in a single config file; the tool indexes them, verifies each one's flow
convention, and emits a uniform, sharded, training-ready format.

It is intentionally minimal and self-contained: pure `numpy` / `Pillow` / `OpenCV`,
no deep-learning or HEALPix dependencies, so it runs anywhere and can be cited as
the preprocessing artifact behind the paper's dataset section.

## Why two layers (and why the big data never moves)

| layer | what | size | role |
| --- | --- | --- | --- |
| **manifest** | `data_manifest/manifest.jsonl` + `datasets.json` | ~5 MB | source of truth; one line per frame pair, references original files; commit / share this |
| **shards** | `shards/*.tar` | ~28 GB | normalized tensors; regenerated from manifest + raw datasets; local-only, git-ignored, never uploaded |

You move around the tiny manifest and this code. The heavy normalized data is
rebuilt on demand wherever the raw datasets are mounted (`--resume` + `rsync`
only touch changed shards).

## Install

```bash
python -m venv .venv && source .venv/bin/activate     # Python >= 3.11 (uses stdlib tomllib)
pip install -r requirements.txt
```

## Quickstart

```bash
# 1. Index every enabled dataset from datasets.toml into one manifest
python -m sfprep build

# 2. Detect each dataset's flow sign/axis convention and write it into the manifest
python -m sfprep diagnose --samples 40 --apply

# 3. Materialize normalized, compressed, sharded tensors
python -m sfprep materialize --resume

# inspect the current manifest summary at any time
python -m sfprep info
```

## Datasets currently aggregated

For the paper's dataset section. All are 360° equirectangular (ERP).

| dataset | type | pairs | native H×W | flow convention | reference |
| --- | --- | ---: | --- | --- | --- |
| FLOW360 (SLOF) | `flow360` | 7,913 | 512×1024 | `identity` (pinned) | Bhandari et al., *Revisiting Optical Flow Estimation in 360° Videos*, ICPR 2021 |
| Replica-360 | `replica360` | 1,908 | 640×1280 | `identity` (+83% vs zero) | Li et al., *Optical Flow Estimation in 360° Videos: Dataset, Model and Application*, arXiv:2301.11880 |
| MPF-Net (City + EFT) | `mpf` | 4,188 | 512×1024 | `negated` (+14% vs zero) | *Learning Optical Flow from a Few Matches / MPF-Net*, ECCV 2022 |
| **total** | | **14,009** | | | |

Replica also ships per-pixel masks (used) and depth (indexed, not yet used).
OmniFlow is intentionally excluded (180° FOV, not full sphere); add a masked
adapter only if data-starved.

## Standard output format

### Manifest (`data_manifest/`)
- `manifest.jsonl` — one `PairRecord` per directed frame pair: `uid`, `dataset`,
  `sequence`, `direction` (forward/backward), frame/flow paths relative to the
  dataset root, `flow_format`, `height`, `width`, `split`, optional mask/depth,
  and the diagnosed `flow_convention`.
- `datasets.json` — per-dataset summary, resolved roots, and the convention
  diagnosis report.

### Shards (`shards/`)
WebDataset-style tar shards named `<dataset>-<split>-<NNNNN>.tar`. Per pair,
keyed by 16-hex UID:

| member | content |
| --- | --- |
| `<uid>.f1.jpg` / `.f2.jpg` | frame1 / frame2, JPEG q95 ERP (PNG with `--lossless`) |
| `<uid>.npz` | compressed `flow` float16 `[H,W,2]` (canonical convention applied) + `valid` uint8 `[H,W]` |
| `<uid>.json` | per-pair meta |

### Read contract (what downstream consumes)

```python
from sfprep import iter_split
for s in iter_split("shards", dataset="replica360", split="train"):
    s["frame1"], s["frame2"]   # uint8 [H,W,3] ERP
    s["flow"]                  # float32 [H,W,2] ERP pixel displacement, convention applied
    s["valid"]                 # bool [H,W]
    s["meta"]                  # dataset, direction, hw, convention, source paths
```

This is the boundary the OSLO-RAFT project wraps with HEALPix sampling + SO(3)
augmentation. The same shards are readable by the `webdataset` library unchanged.

## How to add a dataset (e.g. FlowScape)

1. **Adapter.** Copy `sfprep/adapters/_template.py` to `sfprep/adapters/flowscape.py`,
   set `@register("flowscape")`, and implement `discover()` to emit one
   `PairRecord` per directed frame pair (index files only — no pixel reads except
   one resolution probe). Reuse `flow_format="flo"` / `"npy_flow360"`, or add a
   reader in `sfprep/flow_io.read_flow` for a new flow encoding.
2. **Register.** Add `from . import flowscape` to `sfprep/adapters/__init__.py`.
3. **Configure.** Add a `[[dataset]]` block in `datasets.toml` with
   `type = "flowscape"` and its `root`.
4. **Verify the convention.** `python -m sfprep build && python -m sfprep diagnose`.
   If it conclusively beats zero-flow, `--apply` writes the convention; otherwise
   set a `default_convention` and/or `pin_convention = true`.

That's the whole extension surface — one adapter file, one import, one config block.

## Config reference (`datasets.toml`)

```toml
out_dir    = "data_manifest"   # manifest + summary output
shards_dir = "shards"          # default shard output
val_every  = 6                 # every Nth sequence -> val (sequence-level holdout)

[[dataset]]
name = "flow360"               # label in the manifest / shards
type = "flow360"               # which adapter (must be @register-ed)
root = "/abs/path/to/dataset"
enabled = true
default_convention = "identity"  # used until diagnosis conclusively overrides
pin_convention = true            # optional: lock the convention, ignore diagnosis
```

## Notes / gotchas

- **FLOW360 convention is pinned** to `identity`. Its GT motion is tiny (~±1.5 px),
  so photometric diagnosis is inconclusive/noisy; pinning uses the convention the
  model repo already validated, regardless of sample.
- **MPF flow/image counts differ** (e.g. 1,325 flows vs 2,000 images). Pairing
  joins on frame index and keeps only indices with both a flow file and the N+1
  image.
- **MPF val split is lumpy** — 6 large uneven sequences put one whole subset in
  val. That is a fine held-out-domain split; tune `val_every` if you want balance.
- **Shard size** scales with `--quality` (default 95) and resolution; flow/valid
  are compressed, frames dominate. The manifest is unaffected.
