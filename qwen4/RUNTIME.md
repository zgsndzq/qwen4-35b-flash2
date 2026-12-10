# The engine runtime (`bin/`)

Two engines, one fixed name for the live one. Neither is in git (see
`.gitignore`: `strata.exe` is 101.6 MiB, over GitHub's 100 MiB limit).

| file | what | sha256 |
| --- | --- | --- |
| `strata.exe` | current engine, built from `38bb9a779` (see `strata.BUILD.json`) | `6af46e07ff174d315c6dca23e178a05545c90fa36ca4e4716a03168cb43ce2c7` |
| `strata-golden-0.1.75.2-avx.exe` | frozen known-good: 76.6 tok/s at 32K, fp16 KV, DFlash2, AVX512 | `232ddc26ff72cd6e1ba4ce9f53152ccf8c1b0374c2d7400cd3c1353ebac34d53` |
| `strata-vision.exe` | picture reader, CPU build (`vision.gpu = false`) | `1048709a4818a2b48740b4f1ce2bd7c39c7a9e7f37ddf2a88a371039d57e4f65` |

`strata.exe` + the DLLs beside it are a runnable directory: Windows resolves
`cublas64_12.dll`, `cublasLt64_12.dll`, `cudart64_12.dll`, `msvcp140*.dll` and
`vcruntime140*.dll` from the exe's own folder. Nothing is read from the CUDA
toolkit at run time.

## Rebuild

```bat
cd E:\qwen4\src
python qwen4\tools\build_qwen4.py          :: -> bin\strata.exe + bin\strata.BUILD.json
python ..\scripts\build_vision.py          :: -> bin\strata-vision.exe
```

Overwrite `strata.exe` only after comparing 3K / 45K / 128K against the golden
binary; the golden one stays where it is either way.
