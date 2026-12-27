# 专家供给提速报告 — 2026-12-26

> **一句话：把"GPU 等专家 + CPU 算 miss 专家"这两个占窗口 75% 的环节直接砍掉一半以上，
> 非思考模式实测均值 153.1 tok/s、3 秒峰值 217.7 tok/s —— 一台 8 GB 显存的笔记本。**

![非思考模式实测：均值 153.1 tok/s，3s 峰值 217.7 tok/s，专家命中 94.8%](copydrafter/nonthink-153toks-peak218.png)

硬件：RTX 4060 Laptop 8G（24 SM sm_89）+ Ryzen 7 8845H（8 核 Zen4，CPU 池 17.8~20 GB/s）+ 32G RAM。
模型：Qwen4-35B-A3B（GSQ-RCO IQ3_XXS，trunk-40），DFlash2 草稿器 + 16 宽 lookup chain。

---

## 一、正面清单（做完且实测有效，当前默认开启）

| # | 改动 | 实测收益 | 状态 |
|---|---|---|---|
| 1 | **`STRATA_EXP_MISS_PRUNE=1`**：窗口内只被 ≤1 个 token 路由的 miss 专家直接跳过——不算、不读 1.38 MiB 权重、不占 CPU 池 | 2048 tok 长生成 72.5 → **83.4 / 82.9 / 79.8**（均值 82.0，**+13%**）；ms/win 24.79 → 22.5；专家命中 90.7% → 96.9%；草稿接受率 50.2% → 53.5% | **默认开**（`llmserver-features.json`），设 `0` 退回精确路由 |
| 2 | 赢点组合（LOOKUP_SKIP=6 / spec+lookup 16 / conversation-cache 0 / kv-resident 16384 / presence_penalty 0 / parallel 1 + overlap 三 env） | 连续修改场景 118 → 182 → 262 tok/s（此前已定稿） | 默认开 |
| 3 | `--expert-cache 6144 --expert-cache-per-layer`（3200 槽 / 31.2% 覆盖）+ `--ram-experts-gb 12` + PLE direct | 砍缓存即崩（见黑名单），不可动 | 默认开 |
| 4 | `STRATA_SM89_PERF=1`（28 个 sm_89 速度开关自动生效）+ Q4_OPT（CUDA 自动） | 引擎自带 | 默认开 |

**真实会话佐证**（上图）：`done: 3305 tokens in 22 s (153.1 tok/s), expert cache 94.8% hit`，
3 秒峰值一路摸到 **195.0 / 190.3 / 217.7 tok/s**。

## 二、负面清单（写完、编完、测完，无收益 → 保持关闭，别再重试）

| Feature / 开关 | 实测 | 结论 |
|---|---|---|
| `STRATA_EXL3_ZERO_SMEM=1`（Ember T1+T2 复现：K≤3 warp-shuffle 取字替代 smem staging，bit-identical） | 72.1 vs 72.5 tok/s | trellis 解包不是瓶颈，默认关 |
| `STRATA_SPEC_DYN_WIDTH=1`（Ember F4：按接受率动态收窄验证宽度） | 68.4 vs 72.5，接受率反降 | 默认关 |
| `STRATA_EXP_GEN_CACHE=1`（代际 GC 式专家缓存：young/old 双代打分 + major GC，`gen_expert_policy.hpp` + 7 项单测） | 71.3 vs 72.5；与 MISS_PRUNE 叠加反而 79.2 | 与剪枝互相干扰，默认关 |
| `STRATA_ROUTE_TAIL_SKIP=7`（现成开关：全窗口 rank≥R 才跳过） | 72.6，判据太严几乎不触发 | 不开 |
| 锁页 PCIe 分担（`STRATA_PARTIAL_PIN`，黑名单） | 持平无收益 | 已回退，勿重试 |

**待试（现成开关，未开）**：`STRATA_ADAPT_FETCH=2`（本卡默认，被 `STRATA_ADAPT_OVERLAP=1`
屏蔽——日志原文 "STRATA_ADAPT_FETCH=2 is not used in this run (STRATA_ADAPT_OVERLAP=1)"）。
二者是互斥的两条换入路径，值得单独一轮 `OVERLAP=0 + FETCH=2` 对比；注意 FETCH 不保证逐位一致。

## 三、技术实现（为什么能快）

### 1. `STRATA_EXP_MISS_PRUNE` — 低扇出 miss 剪枝（本次主角）

**瓶颈事实**（`OPTIMIZATION-CHECKLIST.md` §一）：一个 decode 窗口 67.6ms 里，
**GPU 等专家 19.7ms（29%）+ CPU 算 miss 专家 31.1ms（46%）= 75%**。CPU 池 8 核
把每个 miss 专家的 1.38 MiB 权重从 DRAM 读出来现算；`STRATA_RESIDENT_PIN=0`
（pageable RAM 副本）使 `CpuMoeMissPool` 落到 `pcie_capable=false` 分支，
`pcie_frac=0.00 / calib=off`，100% miss 都压在 CPU 上。

**依据**（MoE 局部路由一致性研究 + Speculating Experts / BuddyMoE 的低贡献专家近似思路）：
单请求 16-token 窗口内 51% 的专家复用前窗口；每个窗口约 64~160 条路由 entry 落在
30~50 个专家上，其中大量 miss 只被 1~2 个 token 选中——**为一个 token 的一票，
从 DRAM 拖 1.38 MiB 权重，不划算**。

**实现**（`engine/src/core/expert_source.cpp`，`expert_pool_dispatch_multi`）：
- `miss_prune_rows()` / `miss_prune_rank_floor()` 读 env（`STRATA_EXP_MISS_PRUNE`、
  `STRATA_EXP_MISS_PRUNE_RANK`，缺省 0 行 / rank 1）。
- 在既有 `STRATA_ROUTE_TAIL_SKIP` 判据之后追加：对每个 miss 专家统计本窗口内
  被路由的 entry 数（rows）与最小 rank；`rows <= N && min_rank >= R` 即置
  `skip_d[q]=true` → `kind[i] = -2`，与 tail-skip 同一条路径：**输出贡献置零，
  不进 CPU 池、不进 PCIe、不进 adaptive 换入**。
- flag 关闭（缺省 0）时逐语句等价于上游；`--peer-device` / remote 场景自动不生效；
  reference placement 模式遇 prune 直接报错拒绝（保持确定性契约）。
- 参数扫描定档：`=1`（+13%，接受率不降反升）> `=2`（82.1）≈ `=2+rank1`（83.4，
  接受率略降）> `=3+rank1`（79.4，伤质量）→ **`N=1, R=0` 最优**。

### 2. `STRATA_EXP_GEN_CACHE` — 代际工作集打分（无收益，留档）

`engine/include/strata/core/gen_expert_policy.hpp`：年轻代 = 本轮路由计数（快速捕捉
当前请求工作集），老年代 = 慢衰减（0.98）累计分 + 每 32 轮 major GC 清冷代（像
Redis"用过就记住"+ 分代回收）；`score = 1.0×young + 0.6×old` 喂给现有 `adapt()`
的换入规则，不改编排机制。单测 `gen_expert_policy_test`（CMake 已注册）。
实测命中率 +1.4%、换入次数 -10%，但速度无收益——剪枝把 miss 砍掉后，代际打分
反而让热专家换入滞后。

### 3. Ember 引擎加速复现（`7b6d9ca77`，无收益留档）

- `STRATA_EXL3_ZERO_SMEM`：`exl3.cu` 新增 `slice_frags_zs`（K≤3 用 `__shfl_sync`
  取 tile word 替代 smem staging + 每 slice 两次 `__syncwarp`，位运算照抄 `frag8`
  保证 bit-identical），`BlockSmem<K,ZS>` / 5 个 launcher kernel 加默认 `bool ZS=false`，
  host 侧按 env 路由。
- `STRATA_SPEC_DYN_WIDTH`：`glimmer_suffix.hpp` 加接受率 EMA → 宽度上限 {2,4,8}，
  CUDA/HIP 各 4 处调用点改 `verified_width / width_allowed`。
- 两者默认关；证明这两处不是本机瓶颈（专家供给才是）。

## 四、当前开关全景（`runtime/llmserver-features.json`）

```jsonc
{
  "STRATA_DF2_LOOKUP_SKIP": "6",        // ≥6 token 精确匹配跳过草稿
  "STRATA_ADAPT_LAG": "1",              // adaptive 滞后一轮
  "STRATA_ADAPT_OVERLAP": "1",          // 换专家拷贝与下一窗口重叠
  "STRATA_ADAPT_OVERLAP_RESIDENT": "1",
  "STRATA_EXP_MISS_PRUNE": "1",         // ★ 本次新赢点：低扇出 miss 剪枝
  "STRATA_EXP_MISS_PRUNE_RANK": "0",    //   不做 rank 保护（实测更快且接受率更高）
  "STRATA_SM89_PERF": "1",              // 28 个 sm_89 开关
  "STRATA_EXP_GEN_CACHE": "0",          // 代际打分：无收益，留档
  "STRATA_EXL3_ZERO_SMEM": "0",         // Ember T1+T2：无收益，留档
  "STRATA_SPEC_DYN_WIDTH": "0"          // Ember F4：无收益，留档
}
```

`runtime/llmserver.json` 关键 args：`--draft-conf 0.35 --spec 16 --mtp-max-t 16
--lookup-max-t 16 --lookup-chain 6 --lookup-sizes 4,8,12,16 --kv k8v4
--kv-resident 16384 --expert-cache 6144 --expert-cache-per-layer --ram-experts-gb 12
--mmap-experts --ple-io direct --conversation-cache-mib 0 --prefill auto:2048
--adapt-min-gain 6.0`，
`parallel: 1`，`presence_penalty 0.0`，`reasoning_effort off`。

> 2026-12-27：`--adapt-min-gain 6.0` 换入准入收紧（P3.1）：同机 `_exp_bench` 三请求窗口耗时
> 26.04→21.77 / 34.56→28.66 / 32.76→26.99 ms（−16~18%），swap/win 14.4→3.4 / 28.0→15.3 /
> 24.3→8.6，decode 65.3→77.8 / 69.9→88.5 / 74.6→106.6 tok/s；扫描 3/4/6/8，8 在 3k 命中掉到
> 78.7% 过严，6.0 为当前点。另：`generate.cpp` 加 P1 搬运计数（`copy split` 行：gate/pool、
> join/landing、H2D/D2H 字节）。

## 五、复现

```bat
:: 编译（需要 MSVC + CUDA 工具链环境，见 docs/INSTALL.md；在仓库根的构建树里）
cmake --build build/qwen4-local --target strata -j 4
copy /Y build\qwen4-local\strata.exe bin\strata.exe

:: 起服务 + 冒烟测速（等 /v1/models loaded → 2048 tok 长生成 → ctx_bench 3k/5k）
runtime\llmserver.bat
python _exp_bench.py <label> 1
```

对照 `OPTIMIZATION-CHECKLIST.md`（正清单 / 死路黑名单 / 验证纪律）。
