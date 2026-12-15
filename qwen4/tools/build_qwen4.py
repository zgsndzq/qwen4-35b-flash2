#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build qwen4-local from features.ini.

This is the only place that turns feature switches into CMake flags. The
engine's launch numbers stay in llmserver.json; this script only builds.

Output, always the same two paths:
    bin/strata.exe          the engine
    bin/strata.BUILD.json   commit, branch, build time, feature switches
plus the CUDA / MSVC runtime DLLs beside the exe, because the loader needs
them at startup. The old `artifacts/strata-qwen4-<commit>-avx.exe` naming is
gone on purpose: a hash in the file name is not a version, and a launch config
that points at one turns stale the moment someone rebuilds.

The overlay (this file, features.ini, patches/) lives in E:/qwen4/src/qwen4;
the engine source it builds is this same repository (engine/).

Usage:
    python src/qwen4/tools/build_qwen4.py
    python src/qwen4/tools/build_qwen4.py --build-dir E:/qwen4/build/qwen4-local
    python src/qwen4/tools/build_qwen4.py --configure-only
    python src/qwen4/tools/build_qwen4.py --fork D:/elsewhere/Strata
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

OVERLAY = Path(__file__).resolve().parents[1]
FORK = Path(os.environ.get("QWEN4_FORK", str(OVERLAY.parent))).resolve()
sys.path.insert(0, str(OVERLAY / "tools"))
from features import load  # noqa: E402

# Every QWEN4_BUILD_* key in features.ini must appear here; check_features.py
# uses this mapping as the control point.
BUILD_KEYS = {
    "QWEN4_BUILD_AVX": "GGML_AVX",
    "QWEN4_BUILD_AVX2": "GGML_AVX2",
    "QWEN4_BUILD_AVX512": "GGML_AVX512",
    "QWEN4_BUILD_AVX512_VBMI": "GGML_AVX512_VBMI",
    "QWEN4_BUILD_AVX512_VNNI": "GGML_AVX512_VNNI",
    "QWEN4_BUILD_AVX512_BF16": "GGML_AVX512_BF16",
}

PATCH_KEYS = {
    "QWEN4_PATCH_MSVC_FAR_STACK": "upstream PR #20: far macro + /STACK:33554432",
    "QWEN4_PATCH_DFLASH2_PREFILL_ALIAS": "alesha #18: prefill-head-alias with DFlash2",
    "QWEN4_PATCH_IQ4XS_FUSED_DOWN": "alesha #19: IQ4XS fused down (only for UD-IQ4_XS)",
    "QWEN4_PATCH_DFLASH2_SPLIT_TAPS": "alesha #21: DFlash2 taps on layer split",
}

TOOLS = Path(os.environ.get("QWEN4_TOOLS", "F:/super/tools"))
MSVC = TOOLS / "msvc" / "VC" / "Tools" / "MSVC" / "14.44.35207"
SDK = TOOLS / "sdk" / "c"
SDKVER = "10.0.22621.0"
CUDA = TOOLS / "cuda"
NINJA = TOOLS / "ninja" / "ninja.exe"


def _truthy(value: str) -> bool:
    return value.strip().lower() not in ("0", "false", "off", "no", "")


def _int(features: dict[str, str], key: str, default: int) -> int:
    try:
        return int(features.get(key, default))
    except ValueError:
        return default


def _env_for_msvc() -> dict[str, str]:
    env = os.environ.copy()
    path = [
        str(MSVC / "bin" / "Hostx64" / "x64"),
        str(SDK / "bin" / SDKVER / "x64"),
        str(CUDA / "bin"),
        str(NINJA.parent),
    ]
    env["PATH"] = ";".join(path + [env.get("PATH", "")])
    env["INCLUDE"] = ";".join([
        str(MSVC / "include"),
        str(SDK / "Include" / SDKVER / "um"),
        str(SDK / "Include" / SDKVER / "shared"),
        str(SDK / "Include" / SDKVER / "ucrt"),
        str(SDK / "Include" / SDKVER / "winrt"),
    ])
    env["LIB"] = ";".join([
        str(MSVC / "lib" / "x64"),
        str(SDK / "ucrt" / "x64"),
        str(SDK / "um" / "x64"),
    ])
    return env


def _cmake_args(features: dict[str, str], build_dir: Path) -> list[str]:
    args = [
        "-S", str(FORK / "engine"),
        "-B", str(build_dir),
        "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={NINJA}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=89",
        "-DSTRATA_GEOMETRY=q4_lite",
        f"-DSTRATA_WINDOW_MAX_T={_int(features, 'QWEN4_BUILD_WINDOW_MAX_T', 16)}",
        # QWEN4_BUILD_STACK_MB: the DFlash2 verify capture overflows the 1 MiB
        # Windows main-thread stack. Keep the linker flag even after PR #20 is
        # cherry-picked; it is harmless when the upstream CMake already adds it.
        "-DCMAKE_EXE_LINKER_FLAGS=/STACK:%d" % (_int(features, "QWEN4_BUILD_STACK_MB", 32) * 1024 * 1024),
    ]
    if MSVC.exists():
        cl = MSVC / "bin" / "Hostx64" / "x64" / "cl.exe"
        args += [f"-DCMAKE_C_COMPILER={cl}", f"-DCMAKE_CXX_COMPILER={cl}"]
    if (CUDA / "bin" / "nvcc.exe").exists():
        args.append(f"-DCMAKE_CUDA_COMPILER={CUDA / 'bin' / 'nvcc.exe'}")
    for key, cmake_var in BUILD_KEYS.items():
        args.append(f"-D{cmake_var}={'ON' if _truthy(features.get(key, '0')) else 'OFF'}")
    return args


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(FORK), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


# The engine always lands at bin/strata.exe: one fixed name, next to the DLLs
# it loads. The commit it was built from lives in bin/strata.BUILD.json, so a
# launch config, a batch file or a release script never has to guess a name.
BIN = FORK / "bin"
RUNTIME_DLLS = {
    "cublas64_12.dll": CUDA / "bin",
    "cublasLt64_12.dll": CUDA / "bin",
    "cudart64_12.dll": CUDA / "bin",
    "msvcp140.dll": Path(r"C:/Windows/System32"),
    "msvcp140_atomic_wait.dll": Path(r"C:/Windows/System32"),
    "vcruntime140.dll": Path(r"C:/Windows/System32"),
    "vcruntime140_1.dll": Path(r"C:/Windows/System32"),
}


def _stage_runtime() -> list[str]:
    """Put the DLLs next to the exe. cublas64_12 loads cublasLt64_12 during
    loader startup, so a missing one is not a warning: the exe never runs."""
    BIN.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, folder in RUNTIME_DLLS.items():
        src, dst = folder / name, BIN / name
        if not src.exists():
            if not dst.exists():
                missing.append(str(src))
            continue
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    return missing


def stage(exe: Path) -> Path:
    """bin/strata.exe <- the build output, DLLs beside it.

    When the engine is running from bin/strata.exe the copy fails with
    PermissionError (WinError 32): the file is locked by the running process.
    That is the self-hosting case -- building the binary you are running inside.
    --no-stage keeps the build output in build-dir only, so a rebuild can be
    verified without touching the live copy; the swap then happens outside, by
    whoever can stop the service.
    """
    out = BIN / "strata.exe"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(exe, out)
    except PermissionError as e:
        print(f"warning: {out} is in use (running engine); left the build in place.\n"
              f"  {e}\n  Re-run with --no-stage to skip staging, or stop the service first.",
              file=sys.stderr)
        return exe
    missing = _stage_runtime()
    if missing:
        print("warning: runtime DLL left beside the exe is stale, not found at:\n  "
              + "\n  ".join(missing), file=sys.stderr)
    return out


def main(argv=None) -> int:
    global FORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="E:/qwen4/build/qwen4-local")
    ap.add_argument("--configure-only", action="store_true")
    ap.add_argument("--no-stage", action="store_true",
                    help="build only; leave the output in build-dir and do not touch "
                         "bin/strata.exe (use when the engine is running from there)")
    ap.add_argument("--section", default="common")
    ap.add_argument("--fork", default=str(FORK),
                    help="engine checkout to build (default: QWEN4_FORK or the repo root)")
    ns = ap.parse_args(argv)

    FORK = Path(ns.fork).resolve()
    if not (FORK / "engine" / "CMakeLists.txt").is_file():
        print(f"no engine source at {FORK}/engine", file=sys.stderr)
        return 2

    features, _ = load(OVERLAY / "features.ini", ns.section)
    build_dir = Path(ns.build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    env = _env_for_msvc()

    if not NINJA.exists():
        print(f"missing ninja: {NINJA}", file=sys.stderr)
        return 2

    print("feature build:", _git_head())
    for key, cmake_var in BUILD_KEYS.items():
        print(f"  {key:<30} {cmake_var}={features.get(key, '0')}")
    for key, note in PATCH_KEYS.items():
        print(f"  {key:<30} {features.get(key, '0')}  ({note})")

    args = _cmake_args(features, build_dir)
    print("cmake", " ".join(args))
    rc = subprocess.call(["cmake", *args], env=env)
    if rc != 0:
        return rc
    if ns.configure_only:
        return 0

    rc = subprocess.call(
        ["cmake", "--build", str(build_dir), "--target", "strata", "-j", "8"],
        env=env,
    )
    if rc != 0:
        return rc

    exe = build_dir / "strata.exe"
    if not exe.exists():
        print(f"build finished but {exe} is missing", file=sys.stderr)
        return 3
    if ns.no_stage:
        print(f"built {exe} (not staged; bin/strata.exe untouched)")
        return 0
    out = stage(exe)
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "commit": _git_head(),
        "branch": subprocess.check_output(
            ["git", "-C", str(FORK), "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip(),
        "build_dir": str(build_dir),
        "artifact": "bin/strata.exe",
        "features": features,
    }
    (BIN / "strata.BUILD.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"artifact: {out}")
    print(f"manifest: {BIN / 'strata.BUILD.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
