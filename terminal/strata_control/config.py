"""The run config (llmserver.json / strata-<model>.json) read at the entry as a plain key:value tree.

The engine takes a flat argv list of options (``["--kv", "fp16", "--mmap-experts", ...]``).  In the file a person
writes that list the readable way - a key:value object under ``"args"`` (and ``"user_args"``) - and this class
reassembles the flat argv string from it, once, at the entry that loads the config (``serve.server``).  Every
downstream consumer (``user_args``, the engine argument builders, ``runconfig``) keeps the flat list it has always
had; none of them change.

Both file forms are valid and read back to the same argv:
* key:value object:  ``"args": {"kv": "fp16", "mmap-experts": true, "lookup-sizes": "4,8,12,16"}``
* old flat list:     ``"args": ["--kv", "fp16", "--mmap-experts", "--lookup-sizes", "4,8,12,16"]``

Key rules of the key:value form: the key is one option (leading ``--`` optional); its value is what follows it.
``true`` is a bare flag, ``false``/``null`` leaves the option out, a list is a multi-value option's several
entries, anything else a single value.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class Config:
    """Parses the run config's JSON at the entry and hands back a dict whose ``"args"``/``"user_args"`` are the flat
    argv list the engine takes.  A key:value object under them becomes that flat list (see the module docstring); a
    config that already keeps the old flat list form is returned unchanged."""

    @staticmethod
    def _expand(obj: Any) -> list[str]:
        out: list[str] = []
        for key, val in obj.items():
            flag = key if isinstance(key, str) and key.startswith("--") else "--" + str(key)
            if val is False or val is None:
                continue
            if val is True:
                out.append(flag)
            elif isinstance(val, (list, tuple)):
                out.append(flag)
                out.extend(str(v) for v in val)
            else:
                out.append(flag)
                out.append(str(val))
        return out

    @classmethod
    def parse(cls, obj: Any) -> Any:
        """A loaded config object with its ``"args"``/``"user_args"`` (a key:value object) flattened to the argv list."""
        if not isinstance(obj, dict):
            return obj
        out = dict(obj)
        for key in ("args", "user_args"):
            if isinstance(out.get(key), dict):
                out[key] = cls._expand(out[key])
        return out

    @classmethod
    def from_text(cls, text: str, path: Any) -> dict:
        """The config from already-read text (the launch hashes the bytes separately; this only parses them)."""
        try:
            return cls.parse(json.loads(text))
        except json.JSONDecodeError as e:
            raise SystemExit(
                f"[strata] {path} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}. In \"args\"/"
                '"user_args" each option is a "key": value pair (or a bare list entry in the old flat form).') from None

    @classmethod
    def from_path(cls, path) -> dict:
        return cls.from_text(Path(path).read_text(encoding="utf-8-sig"), path)   # Notepad adds a BOM
