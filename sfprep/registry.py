"""Adapter registry. Each dataset layout registers under a `type` name used in
datasets.toml. To add a dataset, write an adapter and decorate it with
@register("your_type")."""

from __future__ import annotations

from typing import Dict, Type

_REGISTRY: Dict[str, Type] = {}


def register(type_name: str):
    def deco(cls):
        if type_name in _REGISTRY:
            raise ValueError(f"Adapter type already registered: {type_name}")
        _REGISTRY[type_name] = cls
        cls.type_name = type_name
        return cls
    return deco


def get_adapter(type_name: str) -> Type:
    if type_name not in _REGISTRY:
        raise KeyError(f"Unknown adapter type '{type_name}'. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[type_name]


def known_types() -> list[str]:
    return sorted(_REGISTRY)
