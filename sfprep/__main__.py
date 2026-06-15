"""Single CLI entrypoint: python -m sfprep <command>.

Commands:
    build        index all datasets in datasets.toml -> manifest
    diagnose     detect each dataset's flow convention (--apply to write it)
    materialize  write normalized, sharded tensors from the manifest
    info         print the current manifest summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import build as build_mod
from . import diagnose as diagnose_mod
from . import materialize as materialize_mod
from .config import load_config


def _info(args) -> None:
    summary = json.loads((Path(load_config(args.config).out_dir) / "datasets.json").read_text())
    print(f"created: {summary['created']}  totals: {summary['totals']}")
    for name, d in summary["datasets"].items():
        print(f"  {name:12} pairs={d['pairs']:5} hw={d['native_hw']} "
              f"convention={d['flow_convention']} splits={d['splits']}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="sfprep", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="datasets.toml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="index datasets into the manifest")
    p_build.add_argument("--max-pairs-per-source", type=int, default=None)
    p_build.set_defaults(func=build_mod.main)

    p_diag = sub.add_parser("diagnose", help="detect flow sign/axis conventions")
    p_diag.add_argument("--samples", type=int, default=40)
    p_diag.add_argument("--min-improvement", type=float, default=5.0)
    p_diag.add_argument("--apply", action="store_true")
    p_diag.set_defaults(func=diagnose_mod.main)

    p_mat = sub.add_parser("materialize", help="write normalized sharded tensors")
    p_mat.add_argument("--out-dir", default=None)
    p_mat.add_argument("--datasets", nargs="+", default=None)
    p_mat.add_argument("--splits", nargs="+", default=None)
    p_mat.add_argument("--shard-size", type=int, default=256)
    p_mat.add_argument("--quality", type=int, default=95)
    p_mat.add_argument("--lossless", action="store_true")
    p_mat.add_argument("--limit", type=int, default=None)
    p_mat.add_argument("--resume", action="store_true")
    p_mat.set_defaults(func=materialize_mod.main)

    p_info = sub.add_parser("info", help="print the manifest summary")
    p_info.set_defaults(func=_info)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
