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

    @staticmethod
    def _flat(value: Any) -> list[str]:
        """An ``args``/``user_args`` value as a flat argv list (dict form expanded, list form kept)."""
        if value is None:
            return []
        if isinstance(value, dict):
            return Config._expand(value)
        return list(value)

    @classmethod
    def _merge_model(cls, base: dict, main: dict) -> dict:
        """Merge a model_config (base) into the run config (main).  Scalars from the run config win; dicts
        (vision, dflash2, ...) merge key by key; args/user_args concatenate model first so the model's file
        flags stay at the front of the engine argv."""
        out = dict(base)
        for key, value in main.items():
            if key in ("args", "user_args"):
                continue
            if key in out and isinstance(out[key], dict) and isinstance(value, dict):
                out[key] = {**out[key], **value}
            else:
                out[key] = value
        for key in ("args", "user_args"):
            if key in base or key in main:
                out[key] = cls._flat(base.get(key)) + cls._flat(main.get(key))
        return out

    @classmethod
    def _resolve_model_config(cls, obj: Any, path: Any) -> Any:
        """Follow an optional ``"model_config"`` reference (a path relative to the run config's own folder).
        Configs without the key are returned untouched, so the split is fully backward compatible."""
        if not isinstance(obj, dict):
            return obj
        ref = obj.pop("model_config", None)
        if not ref or not isinstance(ref, str):
            return obj
        mp = Path(ref)
        if not mp.is_absolute():
            mp = Path(path).resolve().parent / mp
        if not mp.is_file():
            raise SystemExit(f"[strata] {path}: model_config {ref!r} not found ({mp})")
        try:
            model = json.loads(mp.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as e:
            raise SystemExit(
                f"[strata] {mp} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}.") from None
        if not isinstance(model, dict):
            raise SystemExit(f"[strata] {mp}: model_config must be a JSON object")
        return cls._merge_model(model, obj)

    @classmethod
    def from_text(cls, text: str, path: Any) -> dict:
        """The config from already-read text (the launch hashes the bytes separately; this only parses them)."""
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            raise SystemExit(
                f"[strata] {path} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}. In \"args\"/"
                '"user_args" each option is a "key": value pair (or a bare list entry in the old flat form).') from None
        return cls.parse(cls._resolve_model_config(obj, path))

    @classmethod
    def from_path(cls, path) -> dict:
        return cls.from_text(Path(path).read_text(encoding="utf-8-sig"), path)   # Notepad adds a BOM
