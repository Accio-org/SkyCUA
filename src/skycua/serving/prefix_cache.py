"""Prefix reuse policy shared by native and unified replicas."""

import os


def prefix_cache_enabled(*, verified=False):
    override = os.environ.get("SKYCUA_PREFIX_CACHE")
    if override is None:
        return verified
    if override not in ("0", "1"):
        raise ValueError("SKYCUA_PREFIX_CACHE must be 0 or 1")
    return override == "1"
