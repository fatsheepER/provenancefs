"""Go architecture feature settings and build tags (Go 1.25 internal/buildcfg)."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Little-endian targets use the same setting, but a different build-tag prefix.
ARCH_ENV = {
    "386": "GO386",
    "amd64": "GOAMD64",
    "arm": "GOARM",
    "arm64": "GOARM64",
    "mips": "GOMIPS",
    "mipsle": "GOMIPS",
    "mips64": "GOMIPS64",
    "mips64le": "GOMIPS64",
    "ppc64": "GOPPC64",
    "ppc64le": "GOPPC64",
    "riscv64": "GORISCV64",
    "wasm": "GOWASM",
}

_LEVELS = {
    "GOAMD64": ("v1", "v2", "v3", "v4"),
    "GOPPC64": ("power8", "power9", "power10"),
    "GORISCV64": ("rva20u64", "rva22u64", "rva23u64"),
}


@dataclass(frozen=True, slots=True)
class ArchFeatures:
    # Options such as ARM floating-point mode affect the binary without adding a tag.
    setting: str
    tags: frozenset[str]


def parse_arch_features(key: str, value: str) -> ArchFeatures | None:
    """Return canonical settings and tag suffixes. Never guess an unsupported level."""
    if key in _LEVELS:
        levels = _LEVELS[key]
        if value in levels:
            return ArchFeatures(value, frozenset(levels[: levels.index(value) + 1]))
    elif key == "GOARM":
        level, _, mode = value.partition(",")
        if not mode and value == level:
            mode = "softfloat" if level == "5" else "hardfloat"
        if level in ("5", "6", "7") and mode in ("hardfloat", "softfloat"):
            return ArchFeatures(f"{level},{mode}", frozenset(str(i) for i in range(5, int(level) + 1)))
    elif key == "GOARM64":
        version, *options = value.split(",")
        if re.fullmatch(r"v(8\.[0-9]|9\.[0-5])", version) and set(options) <= {"lse", "crypto"}:
            major, minor = version.split(".")
            tags = {f"{major}.{i}" for i in range(int(minor) + 1)}
            if major == "v9":
                tags.update(f"v8.{i}" for i in range(min(9, int(minor) + 5) + 1))
            # LSE is mandatory from v8.1 onwards.
            lse = version != "v8.0" or "lse" in options
            setting = version + (",lse" if lse else "") + (",crypto" if "crypto" in options else "")
            return ArchFeatures(setting, frozenset(tags))
    elif key == "GOWASM":
        features = frozenset(filter(None, value.split(",")))
        if features <= {"satconv", "signext"}:
            return ArchFeatures(",".join(sorted(features)), features)
    elif (key == "GO386" and value in ("sse2", "softfloat")) or (
        key in ("GOMIPS", "GOMIPS64") and value in ("hardfloat", "softfloat")
    ):
        return ArchFeatures(value, frozenset({value}))
    return None
