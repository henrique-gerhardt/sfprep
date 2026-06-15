"""sphereflow-dataprep: normalize N 360-degree optical-flow datasets into one
standard, sharded format for downstream spherical-flow training (OSLO-RAFT)."""

from .schema import PairRecord, read_manifest, write_manifest, load_manifest
from .shard_reader import iter_split, iter_shard, list_shards

__all__ = [
    "PairRecord", "read_manifest", "write_manifest", "load_manifest",
    "iter_split", "iter_shard", "list_shards",
]
