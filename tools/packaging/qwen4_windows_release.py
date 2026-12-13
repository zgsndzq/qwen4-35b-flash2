#!/usr/bin/env python
"""Build the Qwen4-35B-A3B Flash2 Windows x64 release archive.

One command stages the whole terminal runtime (bundled CPython, the Strata
HTTP server, strata_cli, strata_control, tools, docs, the app and llmchat),
adds the Flash2 engine with the CUDA and MSVC DLLs it loads, drops in the
editable engine config and the launchers, and writes a zip plus its SHA256.

Model weights are never part of the archive: they are 28.7 GB and licensed
separately: llmserver-qwen4.json names their paths, so a download from
Hugging Face into any folder only needs those six lines edited.

    python tools/packaging/qwen4_windows_release.py --version 0.1.75.3 ^
        --engine-dir E:/qwen4/src/alesha-build-avx --out E:/qwen4/release

Add --publish to create the GitHub release with gh (it needs `gh auth login`).
Everything is written under --out: the staging folder, the zip and the
.sha256 file. Nothing outside it is touched except a temporary folder for the
terminal build, which is removed on success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEMPLATES = HERE / "qwen4-win"

#: the run tree carries these, but they are build output, VCS data or personal
EXCLUDE_DIRS = {
    ".git", ".github", ".venv", "__pycache__", "node_modules", ".pytest_cache",
    "engine-loop", "build-q4lite", "build-vision", "build", "configs-archive",
    "logs", "models",
}
EXCLUDE_FILE_PATTERNS = ("*.pyc", "*.pyo", "*.log", "*.gguf", "*.safetensors", "*.part", "*.tmp",
                         "llmchat_session_*.json")
#: launchers and configs in the repo that carry this machine's absolute paths
EXCLUDE_FILES = {
    "llmserver.bat",
    "llmserver-qwen4-standard.bat",
    "llmserver-qwen4-alesha.json",
    "llmserver-qwen4-poly-iq4.json",
    "SHA256SUMS-0226.txt",
    ".gitattributes",
    ".gitignore",
}
#: run/README.md is the repository readme; the package ships its own README.md
RENAME_FILES = {"README.md": "docs/REPO-README.md"}
#: run/engine is the engine's C++ source; the binary lives in engine/
RENAME_DIRS = {"engine": "engine-src"}

ENGINE_DLLS_CUDA = ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")
ENGINE_DLLS_MSVC = ("msvcp140.dll", "msvcp140_atomic_wait.dll",
                    "vcruntime140.dll", "vcruntime140_1.dll")

#: the six model paths in the engine config, as packaged (relative, forward slashes)
MODEL_ROOT = "models/qwen4"
#: pinned prompt chunk. auto:2048 lets the engine pick 8192, whose prefill
#: buffers need more host commit than a 32 GB Windows box has left once the
#: 10.9 GiB expert copy is pinned: it then dies with "the token id buffer (out
#: of memory)". 2048 starts everywhere; raise it in llmserver-qwen4.json on a
#: machine with headroom, it only affects prefill of long prompts.
PREFILL_CHUNK = "2048"
CONFIG_REPLACEMENTS = {
    "E:/qwen4/models/alesha-pack/packs/qwen4-gsq-iq3xxs": f"{MODEL_ROOT}/packs/qwen4-gsq-iq3xxs",
    "E:/qwen4/models/alesha-pack/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf":
        f"{MODEL_ROOT}/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf",
    "E:/qwen4/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf":
        f"{MODEL_ROOT}/standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    "E:/qwen4/models/dflash2/expert-profile-40x256.bin":
        f"{MODEL_ROOT}/dflash2/expert-profile-40x256.bin",
    "E:/qwen4/models/dflash2/dflash2-q4_0-sel4.pack":
        f"{MODEL_ROOT}/dflash2/dflash2-q4_0-sel4.pack",
    "E:/qwen4/models/alesha-pack/packs/qwen4-gsq-iq3xxs/tokenizer":
        f"{MODEL_ROOT}/packs/qwen4-gsq-iq3xxs/tokenizer",
    # MTP drafter: the draft head is inside shard 1; rt + draft vocab are small files next to the weights.
    "E:/qwen4/models/mtp/rt": f"{MODEL_ROOT}/mtp/rt",
    "E:/qwen4/src/terminal/data/draft_vocab.bin": f"{MODEL_ROOT}/mtp/draft_vocab.bin",
    # Swift (UkisAI) finetune, engine-adapted weights.
    "E:/qwen4/models/swift-iq3xxs/pack/tokenizer": f"{MODEL_ROOT}/swift/pack/tokenizer",
    "E:/qwen4/models/swift-iq3xxs/pack": f"{MODEL_ROOT}/swift/pack",
    "E:/qwen4/models/swift-iq3xxs/Swift-IQ3_XXS-trunk40.gguf": f"{MODEL_ROOT}/swift/Swift-IQ3_XXS-trunk40.gguf",
    "E:/qwen4/models/swift-iq3xxs/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf":
        f"{MODEL_ROOT}/swift/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    # Abliterated (SC117) weights, engine-adapted.
    "E:/qwen4/models/qwen4-abliterated-iq3xxs/pack/tokenizer": f"{MODEL_ROOT}/abliterated/pack/tokenizer",
    "E:/qwen4/models/qwen4-abliterated-iq3xxs/pack": f"{MODEL_ROOT}/abliterated/pack",
    "E:/qwen4/models/qwen4-abliterated-iq3xxs/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-trunk40.gguf":
        f"{MODEL_ROOT}/abliterated/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-trunk40.gguf",
    "E:/qwen4/models/qwen4-abliterated-iq3xxs/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf":
        f"{MODEL_ROOT}/abliterated/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf",
}

#: one entry per model card shipped in the archive: (source config, packaged config name, launcher bat)
MODEL_CARDS = (
    # (source config in the repo, packaged name, launcher). The packaged names are the source names so the
    # launchers copied from the repo (CONFIG=llmserver-mtp.json etc.) work unchanged; llmserver.bat comes from
    # the template because the repo copy carries this machine's absolute paths and is in EXCLUDE_FILES.
    ("llmserver.json", "llmserver.json", "llmserver.bat"),
    ("llmserver-mtp.json", "llmserver-mtp.json", "llmserver-mtp.bat"),
    ("llmserver-swift.json", "llmserver-swift.json", "llmserver-swift.bat"),
    ("llmserver-abliterated.json", "llmserver-abliterated.json", "llmserver-abliterated.bat"),
)


def log(message: str) -> None:
    print(message, flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ignored(name: str) -> bool:
    if name in EXCLUDE_FILES:
        return True
    return any(Path(name).match(pattern) for pattern in EXCLUDE_FILE_PATTERNS)


def package_rel(parts) -> Path:
    """Map a path inside the repo to its place in the package."""
    parts = list(parts)
    if parts and parts[0] in RENAME_DIRS:
        parts[0] = RENAME_DIRS[parts[0]]
    return Path(*parts) if parts else Path()


def copy_run_tree(dest: Path) -> list[str]:
    """Copy the whole repository tree over the staged runtime, minus build output."""
    copied = 0
    for current, dirs, files in os.walk(REPO):
        here = Path(current)
        rel_parts = here.relative_to(REPO).parts
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        dest_dir = dest / package_rel(rel_parts)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            if ignored(name):
                continue
            source = here / name
            original = "/".join(rel_parts + (name,))
            target = dest / RENAME_FILES.get(original, package_rel(rel_parts + (name,)))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied += 1
    return [f"{copied} files"]


def stage_terminal(out_dir: Path, keep: bool) -> Path:
    """Run package_terminal.py and return the staged folder it kept."""
    staging_root = out_dir / "_terminal"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True)
    cmd = [sys.executable, "-u", str(HERE / "package_terminal.py"),
           "--out", str(staging_root), "--keep-staging",
           "--target", "windows-x86_64"]
    log("staging the terminal runtime (bundled interpreter + payload)")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout[-4000:])
        sys.stderr.write(result.stderr[-4000:])
        raise SystemExit("package_terminal.py failed")
    match = re.search(r"staging kept at (.+)", result.stdout)
    if not match:
        raise SystemExit("package_terminal.py printed no staging path")
    staged = Path(match.group(1).strip())
    root = max(staged.iterdir(), key=lambda p: p.is_dir())
    log("  staged %s" % root.name)
    return root


def write_config(dest: Path, source: Path, target_name: str = "llmserver-qwen4.json") -> None:
    cfg = json.loads(source.read_text(encoding="utf-8-sig"))
    # Paths are relative to the package root: the launcher does `cd /d <runtime>/..` before starting the server.
    cfg["exe"] = "engine/strata.exe"
    cfg["cwd"] = "."
    cfg["port"] = 18080
    cfg["log"] = "runtime/logs/" + target_name.replace(".json", ".log")
    cfg["lib_dirs"] = ["engine"]
    # Keep each card's own display_name so the four configs are distinguishable in the UI.
    cfg.pop("slot_save_path", None)
    cfg.pop("vision", None)

    def swap(value):
        return CONFIG_REPLACEMENTS.get(value, value)

    cfg["tokenizer"] = swap(cfg.get("tokenizer", ""))
    cfg.setdefault("dflash2", {})["pack"] = swap(cfg["dflash2"].get("pack", ""))
    cfg["args"] = [swap(arg) for arg in cfg.get("args", [])]
    args = cfg["args"]
    for i, item in enumerate(args):
        if item == "--prefill" and i + 1 < len(args):
            args[i + 1] = PREFILL_CHUNK
    for value in cfg["args"]:
        if value.startswith("E:/qwen4/"):
            log("  warning: config still points at a local path: %s" % value)

    target = dest / target_name
    target.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8", newline="\n")


def write_launcher(runtime: Path, config_name: str, bat_name: str) -> None:
    """Write one launcher into runtime/. It cd's to the package root, uses the user's Python 3.12+, and starts
    the server from runtime/terminal/serve with runtime/configs/<config_name>."""
    text = f"""@echo off
cd /d "%~dp0.."

rem Edit the model paths in runtime\\configs\\{config_name} if you did not use the default layout.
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


def copy_templates(dest: Path, version: str, engine_version: str) -> None:
    for source in sorted(TEMPLATES.rglob("*")):
        if not source.is_file():
            continue
        if source.suffix in (".bat", ".cmd"):
            continue  # launchers are generated into runtime/ by write_launcher()
        rel = source.relative_to(TEMPLATES)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        text = source.read_bytes()
        if source.suffix in (".bat", ".cmd"):
            text = text.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        elif source.suffix in (".md", ".txt", ".py", ".json"):
            text = (text.decode("utf-8")
                    .replace("{{VERSION}}", version)
                    .replace("{{ENGINE_VERSION}}", engine_version)
                    .encode("utf-8"))
        target.write_bytes(text)


def copy_engine(dest: Path, engine_dir: Path, cuda_bin: Path, msvc_bin: Path) -> None:
    engine = dest / "engine"
    engine.mkdir(parents=True, exist_ok=True)
    exe = engine_dir / "strata.exe"
    if not exe.exists():
        raise SystemExit("no strata.exe in %s" % engine_dir)
    shutil.copy2(exe, engine / "strata.exe")
    for name in ENGINE_DLLS_CUDA:
        source = cuda_bin / name
        if not source.exists():
            raise SystemExit("missing CUDA runtime DLL: %s" % source)
        shutil.copy2(source, engine / name)
    for name in ENGINE_DLLS_MSVC:
        source = msvc_bin / name
        if not source.exists():
            raise SystemExit("missing MSVC runtime DLL: %s" % source)
        shutil.copy2(source, engine / name)
    log("  engine %s + %d runtime DLLs" % (exe.name, len(ENGINE_DLLS_CUDA) + len(ENGINE_DLLS_MSVC)))


def copy_licenses(dest: Path) -> None:
    licences = dest / "licenses"
    licences.mkdir(exist_ok=True)
    shutil.copy2(REPO / "LICENSE", dest / "LICENSE")
    notices = REPO / "tools" / "packaging" / "notices"
    for source, name in ((notices / "nvidia-cuda-runtime.txt", "CUDA.txt"),
                         (notices / "microsoft-vc-runtime.txt", "MSVC.txt"),
                         (notices / "strata-static-components.txt", "STRATA.txt")):
        if source.exists():
            shutil.copy2(source, licences / name)


def write_checksums(dest: Path) -> None:
    lines = []
    config_files = ["runtime/configs/" + target for _src, target, _bat in MODEL_CARDS]
    launchers = ["runtime/" + bat for _src, _target, bat in MODEL_CARDS]
    for rel in ("engine/strata.exe",
                "engine/cublas64_12.dll", "engine/cublasLt64_12.dll", "engine/cudart64_12.dll",
                "engine/msvcp140.dll", "engine/msvcp140_atomic_wait.dll",
                "engine/vcruntime140.dll", "engine/vcruntime140_1.dll") + tuple(config_files) + tuple(launchers) + (
                "runtime/llmchat/llmchat.bat", "runtime/llmchat/config.json"):
        path = dest / rel
        if path.exists():
            lines.append("%s  %s" % (sha256(path), rel))
    (dest / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def zip_folder(root: Path, out_dir: Path, name: str) -> Path:
    archive = out_dir / (name + ".zip")
    if archive.exists():
        archive.unlink()
    count = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if "__pycache__" in rel or rel.endswith(".pyc"):
                continue
            zf.write(path, "%s/%s" % (name, rel))
            count += 1
    log("  %d files, %d bytes" % (count, archive.stat().st_size))
    return archive


def publish(archive: Path, tag: str, title: str, body: Path, target: str, repo: str) -> None:
    cmd = ["gh", "release", "create", tag, str(archive), str(archive) + ".sha256",
           "--repo", repo, "--title", title, "--notes-file", str(body)]
    if target:
        cmd += ["--target", target]
    log("publishing: %s" % " ".join(cmd))
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        raise SystemExit("gh release create failed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="package version, e.g. 0.1.75.3")
    parser.add_argument("--engine-version", default="0.1.75.2", help="engine binary version")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "release"),
                        help="where the staging folder, zip and sha256 go")
    parser.add_argument("--engine-dir", default="E:/qwen4/src/alesha-build-avx",
                        help="folder holding strata.exe")
    parser.add_argument("--cuda-bin", default="F:/super/tools/cuda/bin",
                        help="folder holding the CUDA 12 runtime DLLs")
    parser.add_argument("--msvc-bin", default="C:/Windows/System32",
                        help="folder holding the MSVC runtime DLLs")
    parser.add_argument("--name", default="Qwen4-35B-A3B-Flash2-Windows-x64",
                        help="archive / release asset name")
    parser.add_argument("--tag", default=None, help="release tag (default: qwen4-v<version>-win-sm89)")
    parser.add_argument("--repo", default="zgsndzq/qwen4-35b-flash2")
    parser.add_argument("--target", default="", help="commit or branch to tag (default: HEAD)")
    parser.add_argument("--publish", action="store_true", help="run gh release create at the end")
    parser.add_argument("--keep-staging", action="store_true", help="keep the staging folder")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    build_name = "build-qwen4-win-%s" % args.version
    dest = out_dir / build_name
    if dest.exists():
        # move the previous staging aside instead of deleting it: a half-removed
        # folder is worse than a spare one, and it stays around for comparison
        spare = dest.with_name(dest.name + ".prev")
        n = 1
        while spare.exists():
            spare = dest.with_name("%s.prev%d" % (dest.name, n))
            n += 1
        dest.rename(spare)
        log("previous staging moved to %s" % spare)

    # No bundled Python: the user installs Python 3.12+ themselves. Stage the program files straight from the
    # repo into runtime/, so everything a user needs to launch sits under one folder.
    runtime = dest / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    log("copying program files into runtime/ (no bundled Python — user installs 3.12+)")
    copied = copy_run_tree(runtime)
    log("  %d files" % len(copied))

    log("engine")
    copy_engine(dest, Path(args.engine_dir), Path(args.cuda_bin), Path(args.msvc_bin))

    log("config and launchers (four model cards) -> runtime/")
    cfg_dir = runtime / "configs"
    cfg_dir.mkdir(exist_ok=True)
    for source_name, target_name, bat_name in MODEL_CARDS:
        source = REPO / source_name
        if not source.exists():
            raise SystemExit("missing model config: %s" % source)
        write_config(cfg_dir, source, target_name)
        write_launcher(runtime, target_name, bat_name)
        log("  %s -> runtime/configs/%s + runtime/%s" % (source_name, target_name, bat_name))
    copy_templates(dest, args.version, args.engine_version)
    copy_licenses(dest)
    (dest / "VERSION").write_text(args.version + "\n", encoding="utf-8")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40}", commit):
        (dest / "COMMIT").write_text(commit + "\n", encoding="utf-8")
    (runtime / "logs").mkdir(exist_ok=True)
    (dest / "models").mkdir(exist_ok=True)
    # zip has no empty folders: the server opens runtime/logs/*.log on the
    # first start, and llmchat writes its sessions into runtime/llmchat/data
    for keep in ("runtime/logs/.gitkeep", "runtime/llmchat/data/.gitkeep"):
        path = dest / keep
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    write_checksums(dest)

    log("archive")
    name = "%s-%s" % (args.name, args.version)
    archive = zip_folder(dest, out_dir, name)
    digest = sha256(archive)
    (out_dir / (archive.name + ".sha256")).write_text("%s  %s\n" % (digest, archive.name),
                                                      encoding="utf-8", newline="\n")
    log("")
    log("%s" % archive)
    log("  bytes  %d" % archive.stat().st_size)
    log("  sha256 %s" % digest)
    log("  staging %s" % dest)

    if args.publish:
        tag = args.tag or ("qwen4-v%s-win-sm89" % args.version)
        publish(archive, tag, "Qwen4-35B-A3B Flash2 — Windows x64 (sm_89, %s)" % args.version,
                dest / "RELEASE_NOTES.md", args.target, args.repo)
    else:
        log("")
        log("not published. review %s, then either rerun with --publish or:" % dest)
        log("  gh release create %s \"%s\" \"%s.sha256\" --repo %s --title \"...\" --notes-file \"%s\""
            % (args.tag or ("qwen4-v%s-win-sm89" % args.version), archive, archive, args.repo,
               dest / "RELEASE_NOTES.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
