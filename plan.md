# 设计文档：MoE 路由权重质量比校准（统一 token_alpha 与动态 tail-skip）

## 0. 一句话目标

**给 Qwen4 引擎加一套"路由权重质量比校准"：在任何"实际参与计算的专家数 r ≠ 训练专家数 k_train"的场景下（无论是固定降/升 r，还是按驻留动态跳专家），都用 token_alpha 的质量比把权重校准回训练时的残差流范数，从而不损失质量。**

这不是"移植 SGLang 的 3 行补丁"，而是把 token_alpha 的质量比公式推广成引擎自己的统一机制，让现有 tail-skip 的 renorm（加回原和）升级为更准的质量比缩放，并补上引擎缺失的"固定 r 覆盖"触发条件。

---

## 1. 背景：两条参考路线各给什么、缺什么

### 1.1 路线 A —— SGLang Issue #57122 的 token_alpha

- **来源**：sgl-project/sglang Issue #57122，引 Ebing & Glavaš "Watch Your Norms: On Test-time Expert Reduction in Multilingual MoEs"（EMNLP 2026，arXiv:2612.13386）。
- **做什么**：当部署时把 `num_experts_per_tok` 从 k_train（如 8）改成 r（如 4 或 16），标准 post-selection 重归一化（`sum(topk_weights)==1`）会把 MoE 输出到残差流的范数抬高（norm overshoot）。token_alpha 用：

  ```
  α_token = Σ_{i∈top-r} p_i / Σ_{j∈top-k_train} p_j ,  p = softmax(router_logits)
  ```

  把这个比值乘回 top-r 权重，零训练、零额外延迟。
- **好处**：双向增益（r=4：50.95%→64.29%；r=16：68.57%→74.76%）；思考 token 减 18%，墙钟反而快 12%；CUDA-graph 安全、就地缩放。
- **缺**：r 是**全局固定**的，不看专家在不在卡上；引擎没有 k 覆盖入口，它**没有触发条件**。

### 1.2 路线 B —— Qwen4 引擎现有的动态 tail-skip + renorm

- **来源**：`engine/src/core/expert_source.cpp`（STRATA_ROUTE_TAIL_SKIP）、`engine/src/kernels/cuda/verify_kernels.cu`（route_tail_renorm_kernel）、`engine/include/strata/core/device_hits_plan.hpp`（host 参考 `renormalize_tail_skipped_weights`）。
- **做什么**：verify 窗口里，某个专家**所有 token 都只把它路由到 rank ≥ tail_rank** 且**未驻留 VRAM**（`res_layer[e] < 0`）→ 既不从 VRAM 读也不让 CPU 算，直接跳过（省资源）。配套 `STRATA_ROUTE_TAIL_RENORM=1` 把剩余权重 `scale = orig_sum / kept_sum` 放大回原和（修副作用）。
- **好处**：省 VRAM 带宽 + 省 CPU 计算；renorm 保证塌范数不掉。
- **缺**：renorm 是"加回原和"（scale>1），不是"缩到训练质量比"；只修被跳掉的贡献，不修固定减专家抬高范数的问题；r 动态、不可控、无固定触发。

### 1.3 两者的公因子与差异

| 维度 | token_alpha（A） | tail-skip+renorm（B） |
|---|---|---|
| 触发 | 固定 r ≠ k_train | 动态：未驻留 + rank≥R |
| 补偿方向 | 缩（α<1 当 r<k_train） | 加（scale>1） |
| 补偿基准 | 训练时质量比 `mass_r/mass_train` | 当前 renorm 后的原和 |
| 目的 | 保质（修 norm overshoot） | 省资源 + 副作用保底 |

**公因子**：都是"算一个子集，按比例调权重，让残差流范数回到训练水平"。
**差异**：比例基准不同（质量比 vs 原和）、触发维度不同（固定 r vs 驻留）。

**统一方案就是把比例基准统一成质量比，触发条件扩展成"固定 r 或 动态驻留皆可"。**

---

## 2. 调查到的事实（代码现状，作为设计依据）

### 2.1 引擎的 k 是固定从 GGUF 读的，没有覆盖入口

- `engine/include/strata/core/family_layout.hpp:51-53`：`num("expert_used_count", top_k); g.n_expert_used = top_k;`
- `engine/include/strata/core/geometries/q4_lite.hpp:18-19`：`n_expert = 256, n_expert_used = 8`（k_train=8）。
- `engine/include/strata/core/geometry.hpp:54`：`n_expert_used = 10`（默认值，被几何覆盖）。
- `moe_route()` 的 k 一路来自 `g.n_expert_used`，**没有任何 `--top-k` / override 开关**。

→ **结论：要支持"固定 r ≠ k_train"，必须先加运行时 k 覆盖。**

### 2.2 路由内核已经算了全量 softmax 概率

- `engine/src/kernels/cuda/router_top10.cu`：`router_top10_kernel` 在内核里做 softmax（`s_ex`/`s_p`），选 top-k，最后 renorm（180-187 行：`s=Σweights; sc=max(s,2^-14); w/=sc`）。
- 三个内核变体：`router_top10_kernel`（通用）、`router_top10_fast_kernel`（HIP/RDNA4）、`router_top10_wave_kernel`（gfx906）。

→ **结论：质量比 `mass_r/mass_train` 所需的 softmax 概率已在内核里，可直接算，不需额外 kernel launch。**

### 2.3 现有 tail-skip renorm 的位置与语义

- `engine/src/kernels/cuda/verify_kernels.cu:3050-3097`：`route_tail_renorm_kernel`，按驻留跳专家后 `scale = orig_sum/kept_sum` 放大。
- `engine/src/core/verify.cpp:3546-3549`：调用点，仅 `tail_renorm_env && !ar_on() && !batch_rec_ && remote_opt_==nullptr && tail_skip_rank()>0` 时触发。
- host 参考：`engine/include/strata/core/device_hits_plan.hpp:86-117`。

→ **结论：tail-skip 的 renorm 是"加回原和"，升级成"质量比缩放"是替换它的 scale 公式，不是新增机制。**

### 2.4 引擎已有的相关路由开关（同风格，可复用门控）

- `STRATA_ROUTE_TAIL_SKIP=R`（`tail_skip_default.hpp`，默认 0=off，1..9 选 rank）
- `STRATA_ROUTE_TAIL_RENORM=1`（`device_hits_plan.hpp`）
- `STRATA_ROUTE_PRIOR=λ`（`route_prior.hpp`，驻留偏置路由）
- `STRATA_ROUTE_RESIDENT`（`native_router.hpp`，驻留交换）
- `STRATA_Q4_OPT` / `q4_arch_*`（`q4_opt.hpp`、`q4_arch_switch.hpp`，q4_lite 加速门控）

→ **结论：新机制用同风格环境变量门控（`STRATA_MOE_CAL`），与现有开关一致。**

---

## 3. 设计方案：统一质量比校准

### 3.1 核心思想

把 token_alpha 的质量比公式推广成引擎的统一机制：

> **在任何"实际参与计算的专家集合 S ⊂ top-k_train"的场景下（无论 S 由固定 r 决定，还是由驻留动态跳决定），把 S 内的权重乘 `α = Σ_{i∈S} p_i / Σ_{j∈top-k_train} p_j`，使 MoE 输出到残差流的范数回到训练水平。**

- 固定 r 场景：S = top-r，退化为 SGLang 的 token_alpha。
- 动态驻留场景：S = tail-skip 后剩下的专家，用质量比替代"加回原和"，比现有 renorm 更准（基准是训练质量比，不是 renorm 后的原和）。

### 3.2 触发条件（两个，任一即可）

1. **固定 r 覆盖**：新增运行时开关 `STRATA_MOE_K=r`（或 `--moe-k`），让 `moe_route()` 的 k 能 ≠ `g.n_expert_used`（k_train）。默认 r = k_train（不触发）。
2. **动态驻留跳**：现有 `STRATA_ROUTE_TAIL_SKIP>0` + `STRATA_MOE_CAL=token_alpha`，把 tail-skip 后的 renorm 换成质量比缩放。

### 3.3 校准公式（统一）

对每个 token t，设 `p = softmax(logits)`（全量，已在内核里），`S` = 实际参与计算的专家索引集：

```
mass_S     = Σ_{i∈S} p_i
mass_train = Σ_{j∈top-k_train} p_j
α_t        = mass_S / mass_train
w[i∈S]    ← w[i∈S] * α_t
```

- `mass_train` 用 `top-k_train` 的概率和（k_train 是训练时的专家数，如 8）。
- `α_t` 在 r<k_train 时 <1（缩），r>k_train 时 >1（加），动态跳时 <1（缩被跳的）。
- 数值安全：`mass_train.clamp_min(1e-8)` 防除零。

### 3.4 与现有机制的关系

- **替换** tail-skip 的 `scale = orig_sum/kept_sum` → `α = mass_S/mass_train`。原和是 renorm 后的（已含 1/k_train 归一），质量比是训练时的——后者更准。
- **新增** 固定 r 覆盖路径（SGLang 那侧），复用同一公式。
- **不动** 驻留判定逻辑（`res_layer`）、不动 router 选择逻辑（top-k by rank）、不动门控风格。

### 3.5 改动点清单（编码工作量）

| # | 文件 | 改动 | 量级 |
|---|---|---|---|
| 1 | `engine/include/strata/core/family_layout.hpp` 或新增 `moe_cal.hpp` | 加 k_train 读取 + `STRATA_MOE_K`/`STRATA_MOE_CAL` 门控 | 小 |
| 2 | `engine/src/core/layer.cpp` `moe_route()` | 传入 r（覆盖后 k）和 k_train；校准在 router 之后、combine 之前 | 小 |
| 3 | `engine/src/kernels/cuda/router_top10.cu` 三个内核 | 在 renorm 后加质量比缩放分支（softmax 概率已在 `s_ex`/`s_p`） | 中 |
| 4 | `engine/src/kernels/cuda/verify_kernels.cu` `route_tail_renorm_kernel` | scale 公式从 `orig_sum/kept_sum` 改为 `mass_S/mass_train`（需 logits 或概率） | 中 |
| 5 | `engine/src/core/verify.cpp:3546` | 调用点传 k_train + 校准开关 | 小 |
| 6 | parity 测试（`router_top10_parity.cpp`、`device_hits_plan_test.cpp`） | 加"校准模式"分支，逐位校验 α 缩放 | 中 |

**总计**：约 1-2 天编码 + 测试。核心是 #3、#4 两个内核。

### 3.6 关键设计决策

- **就地缩放，不新增 kernel launch**：质量比用内核里已有的 `s_ex`/`s_p` 算，零额外开销，CUDA-graph 安全（与 SGLang 同策略）。
- **门控 opt-in**：`STRATA_MOE_CAL` 默认 off，与 `STRATA_ROUTE_TAIL_*` 同风格，不破坏现有逐位 parity。
- **k_train 来源**：从 GGUF 的 `expert_used_count` 读（已是 `g.n_expert_used`），覆盖前捕获；不需要额外元数据。
- **数值**：fp32 softmax（内核已是 double 累加，质量比用 float 即可），`clamp_min(1e-8)`。

---

## 4. 预期收益

- **固定 r 场景**（若启用 k 覆盖）：拿到 SGLang Issue 的双向增益（r=4 提质、r=16 提质）。
- **动态驻留场景**（现有 tail-skip）：renorm 从"加回原和"升级为"质量比缩放"，范数补偿更准，预期质量微升或持平，省资源不变。
- **零额外延迟**：质量比用已有概率就地算，无新 kernel。

---

## 5. 引用与参考

### 论文
- Ebing, B. & Glavaš, G. (2026). *Watch Your Norms: On Test-time Expert Reduction in Multilingual MoEs*. EMNLP 2026. arXiv:2612.13386. https://arxiv.org/abs/2612.13386
  - Eq.4：token_alpha 质量比公式；Eq.3：global_alpha 标量缩放。

### Issue / 参考实现
- sgl-project/sglang Issue #57122: *[Feature][MoE] Support test-time TopK norm calibration ("Watch Your Norms", Eq. 4 token_alpha) for dynamic num_experts_per_tok*. https://github.com/sgl-project/sglang/issues/57122
- Apache-2.0 独立 hook 参考实现：`sglang_norm_topk_hook.py`（automagik-si/alexandria 仓库，dev 分支 `tools/worker-images/`），monkey-patch `TopK.forward_cuda/forward_native`，支持 `W1_NORM_MODE`、`W1_K_TRAIN`、`W1_GLOBAL_ALPHA`。

### 引擎现状代码（设计依据）
- `engine/include/strata/core/family_layout.hpp:51-53`（k_train 读取）
- `engine/include/strata/core/geometries/q4_lite.hpp:18-19`（n_expert=256, n_expert_used=8）
- `engine/src/kernels/cuda/router_top10.cu`（路由内核，softmax/renorm）
- `engine/src/kernels/cuda/verify_kernels.cu:3050-3097, 3613-3630`（route_tail_renorm_kernel + host 调用）
- `engine/include/strata/core/device_hits_plan.hpp:82-117`（renorm host 参考）
- `engine/src/core/verify.cpp:3546-3549`（tail_renorm 调用点）
- `engine/src/core/expert_source.cpp:5491-5605`（tail_skip 逻辑）
- `engine/include/strata/core/tail_skip_default.hpp`（tail_skip 默认值规则）
- `engine/include/strata/core/q4_opt.hpp` / `q4_arch_switch.hpp`（门控风格参考）

---

## 6. 不做的事（边界）

- **不移植 SGLang 的 Python hook**：引擎是 CUDA 内核，hook 在 Python 层拿不到 softmax 概率；直接改内核。
- **不改 router 选择逻辑**：top-k by rank、ties by index 不变；只改权重缩放。
- **不破坏逐位 parity**：校准 opt-in，默认 off；现有 parity 测试不动，新增校准模式分支。
- **不动驻留判定**：`res_layer`、VRAM 命中逻辑不变；校准只作用于权重。

---

## 7. ❌ 实测结论：已放弃（2026-12-13）

代码已实现并编进 exe，三个开关（`STRATA_MOE_CAL` / `STRATA_ROUTE_TAIL_RENORM` / `STRATA_ROUTE_TAIL_SKIP`）曾实际打开，实测后**全部移除、回到无校准路径**。

引擎 atexit dump 的铁证：
```
moe-cal: 480280 windows, 327019 entries skipped, 1280680 rows scaled, mean alpha=0.9780
```

**净负收益，三条原因**：

1. **定位错配**：token_alpha 补偿的是 tail-skip 造成的范数损失，目标是"不退化"，不是"提质量"。期待质量提升不成立。
2. **收益微小**：tail-skip 只跳 rank≥7 的低概率专家，其路由质量占比本就低 → `alpha=0.978`，权重平均只缩放 2.2%，肉眼不可辨。
3. **开销实打实**：每个校准窗口对**全部 256 专家**做一次 softmax + top-k 算质量比；48 万窗口 × 128 万行。省下的是几个低概率专家的计算，花掉的是全专家 softmax——省小钱花大钱。

**澄清**：期间出现的 28.2 t/s 速度崩溃**不是 moe-cal**——是 KV 溢出（`3845 MiB read from RAM - OVERFLOW`）+ 跨 checkpoint 导致 DFlash2 草稿接受率 90%→68%。专家命中当时 93.4%（高于正常 83%）。

**结论：本优化方向在 q4_lite + 8GB + 300K 场景下不成立，不要再做。** 代码与 feature 登记保留（可复现），但默认关闭。