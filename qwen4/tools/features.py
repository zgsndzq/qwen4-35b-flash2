#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Read qwen4/features.ini the same way qwen27b does.

Two kinds of keys:
  UPPER_CASE      -> an environment variable
  some-arg-name   -> an argument without the leading dashes

Sections are filters, not ownership: [common] (or no header) always applies,
a named section applies only when the caller asks for it.

The launcher passes launch numbers from run/llmserver-*.json; this file is for
switches only. Explicit CLI arguments still win because the caller applies the
JSON after this module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INI = ROOT / "features.ini"


def _strip_comment(line: str) -> str:
    # ';' or '#' starts a comment, exactly like the engine's feature reader.
    cut = len(line)
    for ch in (";", "#"):
        pos = line.find(ch)
        if pos != -1:
            cut = min(cut, pos)
    return line[:cut].strip()


def read_ini(path: Path) -> list[tuple[str, str, str]]:
    """[(section, key, value)] with comments and blanks dropped."""
    out: list[tuple[str, str, str]] = []
    section = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = _strip_comment(raw)
        if not line:
            continue
        if line.startswith("["):
            close = line.find("]")
            section = (line[1:close] if close != -1 else line[1:]).strip()
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if key:
            out.append((section, key, value))
    return out


def _is_env_name(key: str) -> bool:
    return bool(key) and key[0].isupper() and all(
        c.isupper() or c.isdigit() or c == "_" for c in key
    )


def _truthy(value: str) -> bool:
    return value.strip().lower() not in ("0", "false", "off", "no", "")


def load(path: Path | str | None = None, section: str = "") -> tuple[dict[str, str], list[str]]:
    """Return (environment, argv) for one section, in file order."""
    ini = Path(path) if path else DEFAULT_INI
    env: dict[str, str] = {}
    args: list[str] = []
    for sec, key, value in read_ini(ini):
        if sec and sec != "common" and sec != section:
            continue
        if _is_env_name(key):
            env[key] = value
            continue
        if key.startswith("--"):
            key = key[2:]
        if _truthy(value):
            args.extend([f"--{key}", value])
    return env, args


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read features.ini")
    ap.add_argument("--file", default=str(DEFAULT_INI))
    ap.add_argument("--section", default="")
    ap.add_argument("--format", choices=("json", "env", "args", "ini"), default="json")
    ns = ap.parse_args(list(argv) if argv is not None else None)

    env, args = load(ns.file, ns.section)
    if ns.format == "env":
        for key, value in env.items():
            print(f"{key}={value}")
    elif ns.format == "args":
        print(" ".join(args))
    elif ns.format == "ini":
        for sec, key, value in read_ini(Path(ns.file)):
            print(f"[{sec or '-'}] {key} = {value}")
    else:
        print(json.dumps({"env": env, "args": args}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
