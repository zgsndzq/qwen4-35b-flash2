# Copy drafter 的显存账：为什么 30K prompt 掉速，以及按 24-token 实战数据怎么放

状态：**静态分析，未改配置、未动 `configs-archive/`、未启动服务。** 2026-12-11。

## 1. 现象与矛盾

用户实测：优化后的 copy-drafter 模式，一开始快，上下文一多（~30K）速度掉得厉害。
但优化前（BASE / 512K 配置）能上 512K 上下文，300K 内几乎无影响。

三个配置的**唯一差异**（`llmserver512k.json` / `llmserver.baseline-copypaste.json` / `llmserver.json`）：

| 参数 | 512K | BASE | NOW（优化后） |
|---|---|---|---|
| max-context | 524288 | 307200 | 307200 |
| kv / kv-resident | fp16 / 8192 | 同 | 同 |
| expert-cache / vram-reserve / ram-experts | 6000 / 900 / 12 | 同 | 同 |
| prefill | auto:2048 | 同 | 同 |
| spec / suffix-draft / lookup-chain | 6 / 4 / 4 | 同 | **8 / 4 / 4** |
| lookup-max-t / sizes | 8 / 4,8 | 同 | **12 / 4,8,12** |
| 编译 WIN_MAX_T | 16 | 16 | **64** |
| env | 无 | 无 | WAYS16 / min3 / max128 / buckets0 |

上下文/KV/专家/RAM 全一样。所以掉速只可能来自 `spec 8`、`lookup 12`、`WIN64` 三项——不是上下文本身的引擎税。

## 2. 真正的掉速点不是 decode，是 prefill

日志铁证（`strata-alesha-v2.log`）：

```
no VRAM for a super-chunk on CUDA0 (266 MiB free;
  the smallest, 9728 tokens, needs 464 MiB with the 96 MiB margin)
strata prefill: layer-major still off, 144 long prompts in a row
```

- prefill 的 layer-major / super-chunk 需要 **464 + 96 = 560 MiB**
- 现在只剩 **266 MiB** → 长 prompt 全部退化到 chunk-major 小路径，prefill 被切碎
- 这是首字延迟和长输入吞吐掉的原因，跟专家命中无关

decode 侧其实没坏：30K 请求 85–100 t/s，专家命中 74–77%，KV streaming 96–99% hit VRAM，
suffix 草稿 160/186 接受。日志里 48/66 t/s 那几行是 8-token 的 STOP 样本，不能当速度证据。

## 3. 显存是怎么被吃掉的

### 3.1 窗口图随 kVerifyMaxT 缩放（关键）

`window_limits.hpp`: `kWindowMaxT = STRATA_VERIFY_MAX_T`，`kVerifyMaxT = kWindowMaxT`。
`verify.hpp` 里一批 buffer 按它定尺寸：

```
int brow_[kWindowMaxT];  int last_rows_[kWindowMaxT];
int32_t b_out_[kWindowMaxT];  int64_t last_pos_b_[kWindowMaxT];
int32_t* d_spec_  // kVerifyMaxT 个 draft id + kVerifyMaxT 个 q row
uint32_t* h_nf_ / m_nf_  // kVerifyMaxT × kNonfiniteBlocks
```

**WIN16 → WIN64：每个窗口的 per-row buffer ×4**。而且每个 `--lookup-sizes` 窗口各捕获一张 CUDA graph，
每张图都按最大行数预留。日志里逐张图捕获时 free 从 372→286 MiB（8 张图各 ~12 MiB 的图本身），
但 playwright 级别的 capture arena / staging 是按 `kVerifyMaxT` 算的，WIN64 下这块是主要增量。

### 3.2 窗口数量

BASE：窗口 `1,2,3,4,6,8`（6 张，spec 6 + lookup 8）。
NOW：窗口 `1,2,3,4,5,6,8,12`（8 张，spec 8 + lookup 12），多 2 张图。

### 3.3 累加结果

| | BASE / 512K | NOW |
|---|---:|---:|
| 专家槽 | ~3900（历史峰值 3936） | 2760 |
| 专家 VRAM | 3.83 GiB | 3.04 GiB |
| 启动后 free | 372–434 MiB | 296→266 MiB |
| super-chunk 门槛 | 够 | **560 MiB，不够** |

专家槽少掉的 ~1176 个（≈0.8 GiB）不是丢了，是被引擎按可用显存重新分配：
WIN64 窗口 buffer + 2 张新图吃掉的，从专家缓存里扣。

## 4. qwen27b 的 24-token 实战数据意味着什么

出处：`F:/qwen27b/bench/_adapter/server/profile-08b.json`（0.8B profile，与 27B 的 profile 同构）：

```json
"spec": "ngram-mod",
"ngram_n_match": 24, "ngram_n_min": 24, "ngram_n_max": 24,
"draft_n": 4, "lookup_n_max": 8
```

关键解读——**24 和 4 是两个独立维度**：

- `ngram_n_match/min/max = 24`：**固定用 24-gram 匹配**（即"匹配到 24 token 才算命中"），
  不是我们这种"min 3 / max 128 的滑动扩展"。它决定**匹配质量/命中率**。
- `draft_n = 4`：**一次验证 4 token**。它决定**验证窗口宽度**，也就是显存大头。
- `lookup_n_max = 8`：lookup 的上限。

playbook 的口径：24-gram 匹配 + 窄窗口，在文件编辑上 +24%，普通文本 0；
"the verify window decides the gain, not the acceptance alone"。

**结论：我们之前把 max_match 设 128 是错的方向。** 实战是"固定 24 匹配 + 窄验证窗口 4"，
匹配长度和验证窗口解耦——匹配可以很长（24），但窗口只需要 4～8，**根本不需要 WIN64**。

## 5. 按 24/4 实战重排显存：目标与预算

目标：300K 上下文内 prefill 能开 super-chunk（free ≥ 560 MiB），且尽量维持原配置。

当前缺口：`560 − 266 = 294 MiB` 需要挤出来。

### 可挤来源（按代价从低到高）

1. **回退 `WIN64 → WIN16`（最大头，几乎免费）**
   - per-row buffer ×4 缩回 1/4，capture arena 同步缩小
   - 预估省 600–800 MiB（≈专家槽从 2760 回到 ~3900 的水平）
   - 代价：验证窗口上限 16；但实战 draft_n 只要 4，够用
   - **这一项单独就够补上 294 MiB 缺口**

2. **回退 `spec 8 → 6`、`lookup 12 → 8`、`sizes 4,8,12 → 4,8`**
   - 少 2 张窗口图，每张 ~12 MiB + 按行 buffer
   - 预估省 60–100 MiB
   - 与实战 `draft_n 4 / lookup 8` 同向

3. **不动的（保住 copy 加速主力）**
   - `QWEN4_SUFFIX_WAYS=16`：消歧重复块，host 内存，不吃 VRAM
   - `QWEN4_SUFFIX_MAX_MATCH`：按实战设 **24**（匹配长度，host-only）
   - `QWEN4_SUFFIX_MIN_MATCH`：按实战设 **24**（固定 24-gram）
   - 这三项都在 `SuffixDrafter`（host 侧），**不占显存窗口 buffer**

### 推荐配置（待用户确认，未应用）

```
features.ini:  QWEN4_BUILD_WINDOW_MAX_T = 16     （从 64 回退，需重编）
llmserver.json: --spec 6  --lookup-max-t 8  --lookup-sizes 4,8
env:  QWEN4_SUFFIX_WAYS=16  QWEN4_SUFFIX_MIN_MATCH=24
      QWEN4_SUFFIX_MAX_MATCH=24  QWEN4_DRAFT_BUCKETS=0
```

预期：free VRAM 回到 ~390–430 MiB 区间（BASE 水平），但 super-chunk 要 560 MiB——
**注意：BASE 时代专家槽 ~3900 也只对应 ~400 MiB free，未必够 560 MiB**。
说明 512K 配置能跑，靠的是它自己的 prefill 分块策略或当时不同的 vram-reserve，
不能假定回退 WIN16 就一定开得上 super-chunk。需要实测确认。

若回退后仍不够，再按缺口逐级挤：
- `--vram-reserve-mib 900 → 700`（补 200 MiB，代价：Windows 可能搬显存）
- `--expert-cache 6000 → 5000`（补 ~100 MiB，代价：专家命中下降）
- `--max-context 307200 → 131072`（补 QSA 预留，代价：上下文减半）

## 6. 一句话总结

- 掉速是 **prefill super-chunk 显存不够**（需 560、只有 266），不是 decode/专家命中
- 吃掉显存的是 **WIN64 的 per-row buffer ×4 + 多 2 张窗口图**，不是上下文
- qwen27b 实战是 **24-gram 匹配 + draft_n 4 窄窗口**——匹配长度与窗口宽度解耦，我们 max128/WIN64 走错了方向
- 修复顺序：**先回 WIN16 + spec6/lookup8**（几乎免费，保住 host 侧的 WAYS16/24-gram），
  再看 free 是否过 560 MiB；不够再按 reserve → expert-cache → context 逐级挤
