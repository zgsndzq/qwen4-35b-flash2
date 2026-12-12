#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Check that every switch in features.ini still has a reader.

Why this exists: a switch that is accepted but read nowhere means the code
behind it was lost in an upstream merge. The build must fail the review, not
silently ship a fork that no longer has its feature.

Control points:
  QWEN4_BUILD_*   tools/build_qwen4.py (CMake flag mapping)
  QWEN4_PATCH_*   patches/ (file inventory) or the build script
  UPPER_CASE      getenv("KEY") in the engine source or os.environ.get("KEY") in the Python server
  other-key       "--key" in <engine>/src/program/generate.cpp

The overlay lives in E:/qwen4/src/qwen4, the engine it reads is the fork in
this repo (override with QWEN4_FORK or --fork).
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

OVERLAY = Path(__file__).resolve().parents[1]
FORK = Path(os.environ.get("QWEN4_FORK", str(OVERLAY.parent))).resolve()
ENGINE = FORK / "engine"
BUILD = OVERLAY / "tools" / "build_qwen4.py"
PATCHES = OVERLAY / "patches"
INI = OVERLAY / "features.ini"
EXTS = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}


def _rel(path: Path) -> str:
    for base in (OVERLAY, FORK):
        try:
            return str(path.relative_to(base))
        except ValueError:
            continue
    return str(path)


def read_ini(path: Path):
    out, section = [], ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = raw.split(";")[0].split("#")[0].strip()
        if not text:
            continue
        if text.startswith("["):
            section = text.strip("[]").strip()
            continue
        if "=" in text:
            key, value = text.split("=", 1)
            out.append((section or "-", key.strip(), value.strip()))
    return out


def _sources():
    out = {
        p: p.read_text(encoding="utf-8", errors="replace")
        for p in ENGINE.rglob("*")
        if p.suffix in EXTS and p.is_file()
    }
    for p in (FORK / "terminal").rglob("*.py"):          # server-side switches (STRATA_*): readers live in terminal/serve/*.py
        if ".venv" not in p.parts:
            out[p] = p.read_text(encoding="utf-8", errors="replace")
    return out


def _find_env(key: str, sources) -> str | None:
    pat = re.compile(r'(?:getenv|environ\.get)\s*\(\s*"%s"' % re.escape(key))
    for path, text in sources.items():
        for n, line in enumerate(text.splitlines(), 1):
            if pat.search(line):
                return f"{_rel(path)}:{n}"
    return None


def _find_arg(key: str) -> str | None:
    argcpp = ENGINE / "src" / "program" / "generate.cpp"
    if not argcpp.exists():
        return None
    text = argcpp.read_text(encoding="utf-8", errors="replace")
    if f'"--{key}"' in text or f'"{key}"' in text:
        return _rel(argcpp)
    return None


def _find_build(key: str) -> str | None:
    text = BUILD.read_text(encoding="utf-8", errors="replace") if BUILD.exists() else ""
    if key in text:
        return _rel(BUILD)
    return None


def _find_patch(key: str) -> str | None:
    if PATCHES.exists():
        for p in PATCHES.rglob("*"):
            if p.is_file() and key in p.name:
                return _rel(p)
    return _find_build(key)


def main(argv=None) -> int:
    global FORK, ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--fork", default=str(FORK),
                    help="engine checkout to read (default: QWEN4_FORK or the repo root)")
    ns = ap.parse_args(argv)

    FORK = Path(ns.fork).resolve()
    ENGINE = FORK / "engine"
    if not ENGINE.is_dir():
        print(f"no engine source at {ENGINE}")
        return 2

    keys = list(dict.fromkeys(read_ini(INI)))
    sources = _sources()
    dead = []
    width = max((len(k) for _, k, _ in keys), default=1)

    for section, key, value in keys:
        if key.startswith("QWEN4_BUILD_"):
            site = _find_build(key)
            kind = "build"
        elif key.startswith("QWEN4_PATCH_"):
            site = _find_patch(key)
            kind = "patch"
        elif key.replace("_", "").isalnum() and key.isupper():
            site = _find_env(key, sources)
            kind = "env"
        else:
            site = _find_arg(key)
            kind = "arg"

        if site is None:
            dead.append(key)
            print(f"{key:<{width}}  {section:<8} DEAD -- no {kind} reader")
        elif ns.verbose:
            print(f"{key:<{width}}  {section:<8} {kind:<5} {site}")

    print(f"\n{len(keys)} switches, {len(dead)} without a reader")
    if dead:
        print("missing: " + ", ".join(dead))
        print("A switch read nowhere means the code behind it is gone.")
    return 1 if dead else 0


if __name__ == "__main__":
    raise SystemExit(main())
