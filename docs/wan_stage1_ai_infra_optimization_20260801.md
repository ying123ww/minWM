# Wan Stage 1 AI Infra 性能优化报告（2026-08-01）

> 2026-08-27 的 Nsight Systems packed 前后处理细分、flatten-cat 候选 A/B 与
> 质量回退见：`docs/wan_stage1_nsight_systems_packing_results_20260827.md`。

## 结论

在 `ai_hgx_01` 的 8×A100 80 GiB 上，5-step 稳态审计得到：

- Flex baseline：**46.882 s/step，0.3413 videos/s**；
- packed Flash：**38.397 s/step，0.4167 videos/s，+22.10%**；
- packed Flash + selective checkpoint：**34.066 s/step，0.4697 videos/s，+37.62%**；
- global batch 仍为 16，BF16、30 层、teacher forcing、camera PRoPE、数据、checkpoint 和 seed 均未改变；
- packed-only 对 Flex 的 loss 最大相对偏差 **0.0831%**、grad norm 偏差 **0.0091%**，通过预设 0.1% 门禁；
- selective 相对 packed-only 的 grad norm 偏差达到 **0.5969%**，没有通过门禁。

因此当前默认只启用通过质量代理门禁的 packed Flash，selective checkpoint 降级为实验开关。超过 30% 的性能候选已经得到，但没有通过既定质量门禁，不能作为默认路径。FlashAttention deterministic backward 也已实测否决：它使 full-shape microbenchmark backward 从约 128.8 ms 增至 215.0 ms。

## 1. 实验不变量

所有正式 A/B 均保持：

| 项目 | 固定值 |
|---|---|
| GPU | 8×A100 80 GiB，同一节点 |
| 软件 | PyTorch 2.6.0+cu124，FlashAttention 2.8.3.post1 |
| 精度 | BF16；未改 FP16，未量化 |
| 模型 | Wan 1.3B，30 blocks，camera PRoPE 开启 |
| 训练语义 | teacher forcing，flow-matching loss，gradient checkpointing |
| batch | local batch 1 × DP 8 × grad accumulation 2 = global batch 16 |
| checkpoint | `logs/bidirectional_camera/checkpoint_model_002000/model.pt` |
| 数据 | `dataset/Wan21/Action2V/data`，19,823 samples |
| seed | 20260801 |
| 计时 | 2 steps warmup + 5 active steps；跨 rank 取慢 rank |

吞吐测试使用 core 模式，关闭保存、可视化、W&B 与主动 GC；因此测到的是训练核心，不把日志或 checkpoint I/O 混入模型吞吐。

## 2. Baseline 与瓶颈证据

### 2.1 FlexAttention 可运行性

原代码使用 `torch.compile(..., mode="default")`。在 PyTorch 2.6、A100、head dim 128 和 `[1, 12, 62464, 128]` 上，首次 backward 报 `NoValidChoicesError`；候选 kernel 中还有 172,032/197,888-byte shared-memory 配置，超过 A100 的 166,912-byte 上限。

将 fallback FlexAttention 改为 `max-autotune-no-cudagraphs` 后，Inductor 能淘汰无效候选并选出约 49 ms 的可运行 backward kernel。这个现象与 PyTorch 的 [FlexAttention `NoValidChoicesError` issue](https://github.com/pytorch/pytorch/issues/163300) 及 [head dim 128 shared-memory issue](https://github.com/pytorch/pytorch/issues/133254) 一致。

注意：max-autotune 在每个新训练进程有约 33 秒 backward autotune 启动成本，但不会在同一进程每 step 重复。最终的 packed Flash 路径不触发这段 Flex 编译。

### 2.2 阶段计时

正式 baseline：

| 阶段 | 最慢 rank 时间 | step 占比 |
|---|---:|---:|
| backward | 37.321 s | 79.6% |
| generator forward | 9.342 s | 19.9% |
| text encoder | 0.589 s | 1.3% |
| data wait | 0.022 s | 0.05% |
| H2D | 0.011 s | 0.02% |
| grad clip + optimizer | 0.013 s | 0.03% |

这已经排除 LMDB、CPU、H2D、optimizer 和 barrier 是当前主瓶颈。

### 2.3 算子级 profiler

原版 trace 的 CUDA 总时间为 46.918 s，其中两个 compiled FlexAttention kernel 合计约 **33.004 s / 70.35%**。NCCL 参数通信约 0.561 s / 1.2%，因此先改 FSDP 或 dataloader 的 Amdahl 上限很低。

原始证据：

- `$OUTPUT_ROOT/stage1_profiler_r1_20260801_trace.json`
- `$OUTPUT_ROOT/stage1_profiler_r1_20260801_trace.json.txt`
- `$OUTPUT_ROOT/stage1_flex_baseline_r2_20260801_metrics.json`

## 3. 获胜优化

### 3.1 等价 packed FlashAttention

Stage 1 输入顺序为：

```text
[C0, C1, C2, C3, C4, N0, N1, N2, N3, N4]
```

每个逻辑 block 含 4 帧、6,240 tokens。原 mask 的精确定义是：

```text
clean query Ci -> clean keys C0..Ci
noisy query Ni -> clean keys C0..C(i-1) + noisy keys Ni
```

因此可构造 10 个非 causal、可变长 attention sequence：每个 query 长 6,240，key 长从 6,240 递增到 31,200。把它们 pack 后调用一次 `flash_attn_varlen_func`，再恢复 `[all clean, all noisy]` 顺序。这不是把 block-causal mask 偷换成 token-causal mask，也没有删除 PRoPE；RoPE 与 PRoPE 两条 self-attention 都走同一等价变换。

### 3.2 Kernel microbenchmark

同一 full-length shape：

| 实现 | forward | backward | total | peak allocated |
|---|---:|---:|---:|---:|
| compiled FlexAttention | 约 42.3 ms | 约 181.7 ms | 约 224.0 ms | 1.44 GiB |
| packed FlashAttention | 约 40.7 ms | 约 128.7 ms | 约 169.4 ms | 3.94 GiB |

attention forward+backward 约快 24%；增加的临时显存在完整训练中没有抬高已观测的 41.17 GiB allocated 峰值。

### 3.3 数值门禁

Full-length 随机输入上，Flex 与 packed Flash 的比较：

| Tensor | cosine | relative L2 | max abs |
|---|---:|---:|---:|
| output | 0.99999547 | 0.003049 | 4.88e-4 |
| q grad | 0.99999934 | 0.001239 | 7.28e-12 |
| k grad | 0.99999547 | 0.003077 | 1.46e-11 |
| v grad | 0.99999577 | 0.002983 | 1.46e-11 |

该 benchmark 默认把 `cosine >= 0.999` 且 `relative L2 <= 0.01` 作为自动门禁，任一输出或 q/k/v 梯度出现 NaN/Inf 或越界都会以非零状态退出。

端到端固定 seed、相同 7 个 optimizer steps（2 warmup + 5 active）的 signature：

- packed-only 对 Flex：loss 最大相对偏差 0.0831%，grad norm 偏差 0.0091%，通过 0.1% 门禁；
- packed + selective 对 packed-only：loss 最大相对偏差 0.0221%，但 grad norm 偏差 0.5969%，门禁失败；
- 三组均无 NaN/Inf，8 rank 内的 global grad norm 一致。

三组没有改变训练目标、mask 或精度，但 selective 的长窗口 grad drift 已超过预设代理门禁，不能仅凭“数学语义不变”宣称质量通过。deterministic backward 随后已测试，但 total attention 时间约 255.5 ms，较非 deterministic 的约 169.4 ms 慢约 51%，不能同时满足吞吐目标。

这里的门禁证明了 mask 语义、单步输出/梯度和短程训练轨迹一致，但不能代替完整训练后的下游质量评测。正式长跑仍应保留相同验证集，在相同 checkpoint steps 比较既有的生成质量、camera-control 指标；若任一既有指标越过项目容差，应立即用上述开关回退到 FlexAttention。

端到端 signature 门禁可直接复现，默认 loss 与 grad norm 相对偏差上限均为 0.1%：

```bash
python Wan21/scripts/benchmarks/compare_stage1_quality.py \
  $OUTPUT_ROOT/stage1_quality_flex_baseline_r3_5step_20260801.json \
  $OUTPUT_ROOT/stage1_quality_packed_only_r2_5step_20260801.json
```

### 3.4 Selective activation checkpoint

普通 activation checkpoint 会在 backward 前重跑整个 transformer block。packed Flash 路径已经不含 FlexAttention HOP，因此可以让 PyTorch selective checkpoint 保存 FlashAttention forward 输出，只重算其余算子；训练目标和算子本身均不变。

算子 trace 中，真实 `flash_fwd_kernel` 调用从 360 次降到 180 次，CUDA 时间从 8.542 s 降到 4.293 s；其余 360 次 dispatcher 调用命中 checkpoint 缓存而没有发射 CUDA kernel。该层优化在 packed Flash 基础上再带来约 **12.7% throughput**，且观测到的 peak allocated 仍为 41.169 GiB。由于 5-step grad 门禁失败，该优化当前不默认启用。

### 3.5 端到端结果

| 指标 | Flex baseline | packed Flash | packed + selective | 候选对 Flex |
|---|---:|---:|---:|---:|
| step time | 46.882 s | 38.397 s | 34.066 s | -27.34% |
| videos/s | 0.3413 | 0.4167 | 0.4697 | +37.62% |
| generator forward | 9.344 s | 8.579 s | 8.625 s | -7.69% |
| backward | 37.320 s | 29.598 s | 25.220 s | -32.42% |
| peak allocated | 41.169 GiB | 41.169 GiB | 41.169 GiB | 无增加 |
| peak reserved | 75.760 GiB | 75.760 GiB | 75.762 GiB | 约 +2 MiB |

最终 profiler 中 FlashAttention backward 占 CUDA 时间 34.94%，真实 forward kernel 占 12.67%，copy/cat 约 15.4%，GEMM 约 15.2%，通信仅 0.83%。若继续优化，应减少 packed K/V 复制或实现专用 block-sparse backward kernel；继续调 LMDB、H2D 或 NCCL 的 Amdahl 上限很低。

优化后证据：

- `$OUTPUT_ROOT/stage1_packed_flash_r1_20260801_metrics.json`
- `$OUTPUT_ROOT/stage1_quality_packed_flash_r1_20260801.json`
- `$OUTPUT_ROOT/stage1_packed_flash_profiler_r1_20260801_trace.json`
- `$OUTPUT_ROOT/stage1_packed_flash_profiler_r1_20260801_trace.json.txt`
- `$OUTPUT_ROOT/stage1_packed_selective_r1_20260801_metrics.json`
- `$OUTPUT_ROOT/stage1_quality_packed_selective_r1_20260801.json`
- `$OUTPUT_ROOT/stage1_packed_selective_profiler_r1_20260801_trace.json`
- `$OUTPUT_ROOT/stage1_packed_selective_profiler_r1_20260801_trace.json.txt`
- `$OUTPUT_ROOT/stage1_flex_baseline_r3_5step_20260801_metrics.json`
- `$OUTPUT_ROOT/stage1_packed_only_r2_5step_20260801_metrics.json`
- `$OUTPUT_ROOT/stage1_packed_selective_r2_5step_20260801_metrics.json`
- `$OUTPUT_ROOT/stage1_eager_control_fresh_20260809_metrics.json`
- `$OUTPUT_ROOT/stage1_compiled_candidate_fresh_20260809_metrics.json`
- `$OUTPUT_ROOT/stage1_quality_eager_control_fresh_20260809.json`
- `$OUTPUT_ROOT/stage1_quality_compiled_candidate_fresh_20260809.json`

## 4. 被否决并撤回的候选

| 候选 | 结果 | 决策 |
|---|---|---|
| `ROWS_GUARANTEED_SAFE=True` | microbenchmark 输出 NaN | 删除，不进训练 |
| 每 2 层做一次整层 checkpoint | 前向达到 73.39 GiB allocated，FFN 再申请 1.04 GiB 时 OOM | 撤回 |
| selective activation checkpoint Flex HOP | PyTorch 2.6 报没有为 `flex_attention` HOP 注册 checkpoint mode rule | 删除 |
| packed + selective（非 deterministic） | 吞吐 +37.62%，但 5-step grad norm drift 0.5969% | 保留实验开关，不默认启用 |
| FlashAttention deterministic backward | backward 约 215.0 ms，较 128.8 ms 慢约 67%；total 约 255.5 ms | 不接入生产配置 |
| cached-index gather/scatter packing | microbenchmark 约 163.0 ms；8-GPU 长窗仅比 packed 快 0.72% | 收益落入小幅波动区，撤回生产改动 |
| compile packed 前后处理 | microbenchmark 136.72 ms；紧邻 8-GPU A/B 为 38.570→33.897 s，候选相对 Flex 吞吐约 +38.31%；grad drift 0.1613% | 固定 0.1% 质量门禁失败，删除生产接线，仅保留 benchmark |
| 隔层 selective checkpoint | 36.359 s/step，相对 Flex 吞吐约 +28.94%；loss drift 0.1144%，grad drift 0.2993% | 质量门禁失败，撤回 |
| 预分配 Q/K/V packing buffer | 数值通过，但 microbenchmark 198.43 ms，慢于 packed 169.4 ms | 删除候选代码 |
| 合并 RoPE/PRoPE Flash 调用 | 40.853 s/step，慢于 packed 38.536 s；grad drift 0.2573% | 性能与质量门禁均失败，撤回 |
| 每 2 层 checkpoint + expandable allocator | 已分配 76.15 GiB 后仍需额外 550 MiB，OOM；未分配 reserve 仅 156 MiB | 硬容量瓶颈，不是碎片化，撤回 |
| 10 次 segmented Flash 调用 | 170.81 ms，略慢于 packed 约 169.2 ms | 不采用 |
| local batch 2 / grad accumulation 1 | global batch 仍为 16，但 generator forward+backward 约 41.70 s，慢于 38.27 s | 不采用 |
| 改 FP16、缩层、关 PRoPE、缩帧 | 会改变精度或质量目标 | 未尝试 |

## 5. 使用与回退

标准 Stage 1 launcher 已默认启用优化：

```bash
bash Wan21/scripts/training/run_stage1_ar_camera.sh
```

当前默认（通过 5-step 代理门禁）：

```bash
PACKED_TF_FLASH_ATTENTION=1 \
SELECTIVE_CHECKPOINT_FLASH_ATTENTION=0 \
  bash Wan21/scripts/training/run_stage1_ar_camera.sh
```

实验性的 >30% 候选（尚未通过 grad 门禁）：

```bash
PACKED_TF_FLASH_ATTENTION=1 \
SELECTIVE_CHECKPOINT_FLASH_ATTENTION=1 \
  bash Wan21/scripts/training/run_stage1_ar_camera.sh
```

完全回退到 FlexAttention：

```bash
PACKED_TF_FLASH_ATTENTION=0 \
SELECTIVE_CHECKPOINT_FLASH_ATTENTION=0 \
  bash Wan21/scripts/training/run_stage1_ar_camera.sh
```

复现实验：

```bash
# Flex baseline
PACKED_TF_FLASH_ATTENTION=0 \
SELECTIVE_CHECKPOINT_FLASH_ATTENTION=0 \
WARMUP_STEPS=1 ACTIVE_STEPS=2 PROFILE_PHASES=1 \
RUN_ID=stage1_flex_repro \
  bash Wan21/scripts/training/run_stage1_baseline.sh

# packed Flash
PACKED_TF_FLASH_ATTENTION=1 \
SELECTIVE_CHECKPOINT_FLASH_ATTENTION=0 \
WARMUP_STEPS=1 ACTIVE_STEPS=2 PROFILE_PHASES=1 \
RUN_ID=stage1_packed_flash_repro \
  bash Wan21/scripts/training/run_stage1_baseline.sh

# selective 性能候选
PACKED_TF_FLASH_ATTENTION=1 \
SELECTIVE_CHECKPOINT_FLASH_ATTENTION=1 \
WARMUP_STEPS=2 ACTIVE_STEPS=5 PROFILE_PHASES=1 \
RUN_ID=stage1_packed_selective_repro \
  bash Wan21/scripts/training/run_stage1_baseline.sh
```

## 6. 代码改动

- `Wan21/wan/modules/causal_model.py`
  - Flex fallback 改为可运行的 max-autotune；
  - 新增 teacher-forcing packed FlashAttention 等价实现；
  - Stage 1 gradient checkpoint 支持只缓存 FlashAttention forward；
  - RoPE 与 PRoPE 两条路径受同一开关控制。
- `Wan21/model/diffusion.py`
  - 把 block size 与 packed 开关下发到 causal self-attention，并把 selective checkpoint 策略下发到模型。
- `Wan21/configs/ar_camera_tf.yaml`
  - Stage 1 默认启用已通过门禁的 packed Flash；selective 候选默认关闭。
- `Wan21/wan_train.py`
  - packed、selective 均提供显式 enable/disable CLI。
- `Wan21/scripts/training/run_stage1_ar_camera.sh`
  - 默认启用，并提供环境变量回退。
- `Wan21/scripts/training/run_stage1_baseline.sh`
  - 固化 8 卡、固定 seed、warmup/active、phase/profile/quality A/B 入口。
- `Wan21/wan_trainer/camera_ar_diffusion.py`
  - 增加 Stage 1 phase timing、rank-max 汇总、profiler 与 quality signature。
- `Wan21/scripts/benchmarks/benchmark_stage1_flex_attention.py`
  - Flex 编译/兼容性探针。
- `Wan21/scripts/benchmarks/benchmark_stage1_packed_flash_attention.py`
  - full-length kernel 性能与输出/梯度门禁。
- `Wan21/scripts/benchmarks/compare_stage1_quality.py`
  - 自动比较 8-rank loss/grad signature，并在 NaN/Inf 或超阈值时失败。
