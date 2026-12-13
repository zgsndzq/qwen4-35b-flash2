#!/usr/bin/env python3
"""Build the Qwen4 Windows x64 release zip.

The archive mirrors the src tree, so the launchers in runtime/ work unchanged:
a launcher does `set ROOT=%~dp0..` (the package root) and then finds bin/,
terminal/ and runtime/ right there — exactly as it does inside src/.

    <root>/bin/          strata.exe + CUDA/MSVC DLLs
    <root>/runtime/      the whole src/runtime: configs, launchers, test.bat
    <root>/terminal/     serve, strata_cli, strata_control, data, tools
    <root>/llmchat/      terminal chat client
    <root>/models/       empty; the weights go here (qwen4/...)
    <root>/README.md VERSION SHA256SUMS.txt

No bundled Python: the user installs 3.12+ and pip installs the requirements.
Only the shipped configs change: model_root -> models/qwen4, cwd -> ".", log -> runtime/logs.

    python tools/packaging/qwen4_release.py --version 0.1.75.12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]          # .../src
OUT = REPO.parent / "release"
BIN = REPO / "bin"

DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll",
        "msvcp140.dll", "msvcp140_atomic_wait.dll",
        "vcruntime140.dll", "vcruntime140_1.dll")

# the configs in src/runtime that ship, and the module name each one is (for the README)
CONFIGS = ("llmserver.json", "llmserver-mtp.json", "llmserver-swift.json", "llmserver-abliterated.json",
           "llmserver512k.json", "llmserver-abliterated-portable.json")

# the packaged model root inside the archive; the bare names in the configs stay as they are
PACKAGE_MODEL_ROOT = "models/qwen4"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_dir(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".git"))


def ship_config(src: Path, dst: Path):
    """Copy a runtime config with the three package-specific fields set; the model names stay untouched."""
    cfg = json.loads(src.read_text(encoding="utf-8-sig"))
    cfg["model_root"] = PACKAGE_MODEL_ROOT
    cfg["cwd"] = "."
    cfg["log"] = "runtime/logs/" + src.name.replace(".json", ".log")
    cfg["exe"] = "bin/strata.exe"
    cfg["lib_dirs"] = ["bin"]
    cfg.pop("slot_save_path", None)
    cfg.pop("vision", None)
    dst.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--engine-version", default="0.1.78")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    name = "Qwen4-35B-A3B-Flash2-Windows-x64-%s" % args.version
    stage = OUT / ("build-" + name)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()

    # 1. bin/: the compiled engine + the DLLs it loads (same name the launchers expect under %ROOT%\bin)
    b = stage / "bin"
    b.mkdir()
    shutil.copy2(BIN / "strata.exe", b / "strata.exe")
    for dll in DLLS:
        shutil.copy2(BIN / dll, b / dll)
    shutil.copy2(BIN / "strata.BUILD.json", b / "BUILD.json")

    # 2. runtime/: the whole src/runtime, so "bring the runtime folder" is literally a copy. The launchers and
    #    test.bat work as-is (they resolve ROOT to the folder above runtime/, which is the package root).
    copy_dir(REPO / "runtime", stage / "runtime")
    for cfg in CONFIGS:
        src = stage / "runtime" / cfg
        if not src.exists():
            raise SystemExit("missing runtime config: %s" % src)
        ship_config(src, src)
    (stage / "runtime" / "logs").mkdir(exist_ok=True)
    (stage / "runtime" / "logs" / ".gitkeep").write_text("")

    # 3. terminal/ + llmchat/: the program files the launchers' %ROOT%\terminal and %ROOT%\llmchat point at
    for d in ("serve", "strata_cli", "strata_control", "data", "tools"):
        copy_dir(REPO / "terminal" / d, stage / "terminal" / d)
    shutil.copy2(REPO / "terminal" / "requirements.txt", stage / "terminal" / "requirements.txt")
    copy_dir(REPO / "llmchat", stage / "llmchat")

    # 4. models/: empty, the weights go here
    (stage / "models").mkdir()
    (stage / "models" / ".gitkeep").write_text("")

    # 5. docs + checksums
    tpl = HERE / "qwen4-win"
    for md in ("README.md", "RELEASE_NOTES.md"):
        text = (tpl / md).read_text(encoding="utf-8").replace("{{VERSION}}", args.version).replace(
            "{{ENGINE_VERSION}}", args.engine_version)
        (stage / md).write_text(text, encoding="utf-8", newline="\n")
    (stage / "VERSION").write_text(args.version + "\n", encoding="utf-8")
    sums = [f"{sha256(b / f)}  bin/{f}" for f in ("strata.exe",) + DLLS]
    for cfg in CONFIGS:
        sums.append(f"{sha256(stage / 'runtime' / cfg)}  runtime/{cfg}")
    for bat in sorted((stage / "runtime").glob("*.bat")):
        sums.append(f"{sha256(bat)}  runtime/{bat.name}")
    (stage / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")

    # 6. zip + top-level sha256
    archive = OUT / (name + ".zip")
    if archive.exists():
        archive.unlink()
    count = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                zf.write(path, "%s/%s" % (name, path.relative_to(stage).as_posix()))
                count += 1
    digest = sha256(archive)
    (OUT / (archive.name + ".sha256")).write_text(f"{digest}  {archive.name}\n", encoding="utf-8", newline="\n")
    print(f"{archive}\n  files {count}\n  bytes {archive.stat().st_size}\n  sha256 {digest}\n  stage {stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
