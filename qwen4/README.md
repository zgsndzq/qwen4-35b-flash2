# qwen4 overlay

Our part of the single tree in this repo. The engine and the server stay as
close to upstream as possible; everything ours lives here.

```
src/                          the one source repo, origin = zgsndzq/qwen4-35b-flash2
  engine/                     upstream engine tree (Niko1221/Strata main)
  terminal/                   server + CLI, upstream tree with our edits
  qwen4/                      this directory
    README.md                 this file
    VENDOR.md                 base commit, upstream rules, what is ours
    features.ini              build / patch switches
    patches/                  only real source patches, if any
    tools/
      features.py             INI reader (env vars + argv)
      check_features.py       every key must still have a reader
      build_qwen4.py          features.ini -> CMake -> artifact
  llmserver.json llmserver.bat
```

Upstreams are remotes, not second checkouts: `origin` is ours,
`upstream-niko` is `Niko1221/Strata` (engine baseline), `upstream` is
`saatvik-viniak/Strata` (the server-side history we came from).

## Build

```bat
cd E:\qwen4\run
python qwen4\tools\check_features.py --verbose
python qwen4\tools\build_qwen4.py
```

Artifacts go to `E:/qwen4/artifacts/strata-qwen4-<commit>-avx.exe` with a
`.BUILD.json` manifest recording the engine commit, branch and every switch.
The build script does not start the server.

By default it builds `engine/` in this repo. `--fork D:/path/to/Strata` (or
`QWEN4_FORK`) points it at another checkout.

## Update upstream

1. `git fetch upstream-niko`
2. Engine only: `git checkout upstream-niko/main -- engine/`
   Whole tree: `git merge upstream-niko/main` (conflicts in `terminal/` stay ours,
   `engine/` takes upstream).
3. `python qwen4\tools\check_features.py --verbose` must report 0 dead switches.
4. Build, compare 3K / 45K / 128K against `artifacts/strata-0.1.75.2-avx-golden-20261207.exe`.
5. Point `llmserver.json` at the new artifact only after the comparison passes.

Launch numbers are not here: they live in `llmserver.json`.
