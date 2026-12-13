#!/usr/bin/env python3
"""Build the Qwen4 Windows x64 release: engine/ + runtime/ + a zip.

No bundled Python, no downloads. Python 3.12+ and `pip install -r
runtime/terminal/requirements.txt` are the user's job; everything else is here.

    python tools/packaging/qwen4_release.py --version 0.1.75.11

Layout inside the archive:
    engine/                       strata.exe + CUDA/MSVC DLLs + BUILD.json
    runtime/configs/              one llmserver*.json per model card
    runtime/*.bat                 one launcher per card
    runtime/terminal/             serve, cli, control, data, tools
    runtime/llmchat/              terminal chat client
    models/                       (empty; weights go here)
    README.md VERSION SHA256SUMS.txt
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
OUT = REPO.parent / "release"   # .../release
BIN = REPO / "bin"

DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll",
        "msvcp140.dll", "msvcp140_atomic_wait.dll",
        "vcruntime140.dll", "vcruntime140_1.dll")

# one model card per (source config, packaged config, launcher)
CARDS = (
    ("llmserver.json", "llmserver.json", "llmserver.bat"),
    ("llmserver-mtp.json", "llmserver-mtp.json", "llmserver-mtp.bat"),
    ("llmserver-swift.json", "llmserver-swift.json", "llmserver-swift.bat"),
    ("llmserver-abliterated.json", "llmserver-abliterated.json", "llmserver-abliterated.bat"),
)

MODEL_ROOT = "models/qwen4"
REPLACE = {
    "E:/qwen4/models/alesha-pack/packs/qwen4-gsq-iq3xxs/tokenizer": f"{MODEL_ROOT}/packs/qwen4-gsq-iq3xxs/tokenizer",
    "E:/qwen4/models/alesha-pack/packs/qwen4-gsq-iq3xxs": f"{MODEL_ROOT}/packs/qwen4-gsq-iq3xxs",
    "E:/qwen4/models/alesha-pack/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf": f"{MODEL_ROOT}/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf",
    "E:/qwen4/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf": f"{MODEL_ROOT}/standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    "E:/qwen4/models/dflash2/expert-profile-40x256.bin": f"{MODEL_ROOT}/dflash2/expert-profile-40x256.bin",
    "E:/qwen4/models/dflash2/dflash2-q4_0-sel4.pack": f"{MODEL_ROOT}/dflash2/dflash2-q4_0-sel4.pack",
    "E:/qwen4/models/mtp/rt": f"{MODEL_ROOT}/mtp/rt",
    "E:/qwen4/src/terminal/data/draft_vocab.bin": "runtime/terminal/data/draft_vocab.bin",
    "E:/qwen4/models/swift-iq3xxs/pack/tokenizer": f"{MODEL_ROOT}/swift/pack/tokenizer",
    "E:/qwen4/models/swift-iq3xxs/pack": f"{MODEL_ROOT}/swift/pack",
    "E:/qwen4/models/swift-iq3xxs/Swift-IQ3_XXS-trunk40.gguf": f"{MODEL_ROOT}/swift/Swift-IQ3_XXS-trunk40.gguf",
    "E:/qwen4/models/swift-iq3xxs/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf": f"{MODEL_ROOT}/swift/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    "E:/qwen4/models/qwen4-abliterated-iq3xxs/pack/tokenizer": f"{MODEL_ROOT}/abliterated/pack/tokenizer",
    "E:/qwen4/models/qwen4-abliterated-iq3xxs/pack": f"{MODEL_ROOT}/abliterated/pack",
    "E:/qwen4/models/qwen4-abliterated-iq3xxs/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-trunk40.gguf": f"{MODEL_ROOT}/abliterated/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-trunk40.gguf",
    "E:/qwen4/models/qwen4-abliterated-iq3xxs/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf": f"{MODEL_ROOT}/abliterated/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def swap(value):
    return REPLACE.get(value, value) if isinstance(value, str) else value


def write_config(cfg_dir: Path, source_name: str, target_name: str):
    cfg = json.loads((REPO / source_name).read_text(encoding="utf-8-sig"))
    cfg["exe"] = "engine/strata.exe"
    cfg["cwd"] = "."
    cfg["port"] = 18080
    cfg["log"] = "runtime/logs/" + target_name.replace(".json", ".log")
    cfg["lib_dirs"] = ["engine"]
    cfg.pop("slot_save_path", None)
    cfg.pop("vision", None)
    cfg["tokenizer"] = swap(cfg.get("tokenizer", ""))
    if "dflash2" in cfg:
        cfg["dflash2"]["pack"] = swap(cfg["dflash2"].get("pack", ""))
    cfg["args"] = [swap(a) for a in cfg.get("args", [])]
    out = cfg_dir / target_name
    out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    leftover = [a for a in cfg["args"] if str(a).startswith(("E:/qwen4/", "F:/", "C:/Users"))]
    if leftover:
        print("  WARNING local path left in %s: %s" % (target_name, leftover[:3]))
    return out


def write_launcher(runtime: Path, config_name: str, bat_name: str):
    text = f"""@echo off
cd /d "%~dp0.."
set "CONFIG=%~dp0configs\\{config_name}"
set "PORT=18080"
set "PY=python"
where %PY% >nul 2>&1
if errorlevel 1 (
  echo Python 3.12+ is required on PATH. Install it, then run this again.
  pause
  exit /b 1
)
if not exist "%CONFIG%" (
  echo Missing %CONFIG%.
  pause
  exit /b 1
)
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do (
  echo port %PORT% is held by pid %%P, stopping it
  taskkill /F /T /PID %%P >nul 2>&1
)
taskkill /F /IM strata.exe >nul 2>&1
ping -n 2 127.0.0.1 >nul
title strata-server {config_name} :%PORT%
"%PY%" "%~dp0terminal\\serve\\server.py" --engine strata --config "%CONFIG%" --port %PORT%
if not defined STRATA_NO_PAUSE pause
"""
    (runtime / bat_name).write_bytes(text.replace("\n", "\r\n").encode("utf-8"))


def copy_dir(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".git"))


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

    # engine: the compiled binary + its runtime DLLs, no fallback binaries
    eng = stage / "engine"
    eng.mkdir()
    shutil.copy2(BIN / "strata.exe", eng / "strata.exe")
    for dll in DLLS:
        shutil.copy2(BIN / dll, eng / dll)
    shutil.copy2(BIN / "strata.BUILD.json", eng / "BUILD.json")

    # runtime: program files, configs and launchers, all in one folder
    rt = stage / "runtime"
    rt.mkdir()
    for d in ("serve", "strata_cli", "strata_control", "data", "tools"):
        copy_dir(REPO / "terminal" / d, rt / "terminal" / d)
    for f in ("requirements.txt",):
        shutil.copy2(REPO / "terminal" / f, rt / "terminal" / f)
    copy_dir(REPO / "llmchat", rt / "llmchat")
    cfg_dir = rt / "configs"
    cfg_dir.mkdir()
    for src, tgt, bat in CARDS:
        write_config(cfg_dir, src, tgt)
        write_launcher(rt, tgt, bat)
    (rt / "logs").mkdir()
    (rt / "logs" / ".gitkeep").write_text("")
    (stage / "models").mkdir()
    (stage / "models" / ".gitkeep").write_text("")

    # docs + checksums
    tpl = HERE / "qwen4-win"
    for md in ("README.md", "RELEASE_NOTES.md"):
        text = (tpl / md).read_text(encoding="utf-8").replace("{{VERSION}}", args.version).replace("{{ENGINE_VERSION}}", args.engine_version)
        (stage / md).write_text(text, encoding="utf-8", newline="\n")
    (stage / "VERSION").write_text(args.version + "\n", encoding="utf-8")
    sums = [f"{sha256(eng / f)}  engine/{f}" for f in ("strata.exe",) + DLLS]
    for src, tgt, bat in CARDS:
        sums.append(f"{sha256(cfg_dir / tgt)}  runtime/configs/{tgt}")
        sums.append(f"{sha256(rt / bat)}  runtime/{bat}")
    (stage / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")

    # zip + top-level sha256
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
