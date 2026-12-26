# Wan Action2V LMDB 预编码：瓶颈、改造与验证记录

> 日期：2026-07-30<br>
> 范围：`Wan21/scripts/data_preprocessing/build_worldplaygen_lmdb.py` 及其启动脚本<br>
> 目标：在不破坏已有数据语义的前提下，提高 WorldPlayGen → Wan latent → LMDB 的吞吐，并让长任务可恢复、可观测、可验证。

## 1. 先说结论

1. 正式任务仍使用 **FP32 VAE 计算**。代码中的 `.half()` 是仓库原本就存在的 LMDB 存储协议：VAE 先完成 FP32 计算，再把 latent 以 FP16 保存；训练数据集读取后会恢复为 FP32 tensor。
2. 不改计算精度的安全优化已经生效：CPU 解码预取、移除逐样本 `torch.cuda.empty_cache()`、LMDB 批量事务、断点续跑和可恢复合并。
3. 64 样本隔离测试中，预取/事务重构后的 FP32 eager 输出与原同步路径 **64/64 条逐元素完全一致**；输入等待暴露时间下降 80.6%。
4. PyTorch Profiler 证明 VAE encode 占 99.19% CUDA 时间后，才测试 `torch.compile`。8 卡稳态 GPU 时间由平均 3.326 秒/条降至 2.767 秒/条，吞吐再提高 20.2%；相对旧生产稳态 3.8–3.9 秒/条，整体吞吐提高约 37%–41%。计算 dtype 仍是 FP32。
5. compiled FP32 会因算子融合改变浮点运算顺序：64 条样本的 relative L2 为 0.000194、max abs 为 0.00391，重复 compiled 运行可逐元素复现。该差异通过了为 FP16 落盘数据设置的数值门禁，但文档和 LMDB 都记录 eager/compiled provenance。
6. BF16 计算档在隔离目录达到 37.8% 吞吐提升，但 latent 相对 L2 差异为 0.00694，未用于正式数据。
7. `batch_size=2` 在 A100-80GB 上反而比 `batch_size=1` 慢，并将峰值显存从 6.7 GiB 提高到 12.8 GiB，因此默认保持 1。

## 2. 数据精度：容易混淆但必须区分

这条流水线有两种不同的“精度”概念：

| 环节 | 正式设置 | 含义 |
|---|---:|---|
| VAE 计算 | FP32 + `torch.compile` | dtype 不变；Inductor 融合 eager 中分散的算子 |
| LMDB 存储 | FP16 | 计算完成后压缩存储，属于原始数据格式约定 |
| 训练读取 | FP32 tensor | `LatentLMDBDataset` 按 `np.float16` 读盘，再构造 FP32 tensor |

原始 encoder 已经在返回前执行 `z.half()`，因此本次改造没有把正式计算从 FP32 降成 FP16。`torch.compile` 不改变 tensor dtype，但算子融合会改变部分浮点加法/归一化的执行顺序，所以仍需数值 A/B；BF16 autocast 是另一个默认关闭的实验档，和 FP16 存储不是一回事。

## 3. 为什么原 encoder 慢

对旧任务进行在线观测后，看到的是典型的串行生产者—消费者流水线：

```text
CPU 解码一条视频
  -> 复制到 GPU
  -> FP32 VAE encode
  -> 同步复制 latent 回 CPU
  -> 开一个 LMDB 写事务
  -> torch.cuda.empty_cache()
  -> 下一条视频
```

主要证据：

- 8 张 A100 都呈现 100% 计算脉冲与空隙交替，而不是稳定连续利用。
- 每个 rank 只有一个 CPU 核心接近满载，整机仍有大量空闲 CPU；I/O wait 接近 0，说明不是磁盘带宽打满。
- NVDEC 利用率为 0，Decord 当前走 CPU 解码。
- 显存每条样本在约 1 GiB 与 9.3 GiB 之间反复波动，对应逐样本 `empty_cache()` 带来的 allocator 抖动和同步。
- 旧任务稳态约 3.8–3.9 秒/条/GPU。

完成 CPU/事务优化后，隔离测试中 GPU stage 占总时间约 94%，说明新的主瓶颈已经转移到 FP32 Wan VAE 的分块 3D 卷积。此时继续增加解码线程或盲目增大 batch 不会线性提速。

## 4. 实施的改造

### 4.1 有界 CPU 预取

- 使用固定大小线程池提前进行视频解码、resize、归一化和相机轨迹计算。
- 结果仍按输入顺序消费，保证样本顺序不变。
- `prefetch_depth` 有上限，避免每条约 350 MiB 的未压缩视频 tensor 无限堆积。
- 兼容 Decord 在工作线程中返回其原生 NDArray 的情况。

### 4.2 保持 `batch_size=1`

实现支持批处理是为了用测量验证，而不是默认假定 batch 越大越快。Wan VAE encoder 会沿时间维分成 `1,4,4,...` 的小块并维护 causal feature cache；在当前尺寸和实现下，batch=2 没有提高卷积吞吐，反而增加显存压力。

### 4.3 移除逐样本显存清理

删除热路径中的 `torch.cuda.empty_cache()`。PyTorch caching allocator 本来就会复用显存；每条样本强制清空只会增加重新分配和潜在同步成本。显存仍受单 batch 上界控制。

### 4.4 LMDB 批量原子提交

- rank 分片默认每 32 个源样本提交一次事务，而不是每条样本一次。
- 数据记录和断点元数据在同一个事务中提交，崩溃后不会出现“进度已前移但记录未落盘”。
- 最终 merge 也复用长事务，避免每条记录单独开启写事务。

### 4.5 断点续跑与精度兼容保护

每个 `.rank_<rank>` 分片记录：

- 已成功写入的记录数；
- 下一个源样本位置；
- 错误数；
- 计算精度、目标分辨率和 schema 版本。

旧分片没有这些元数据时，代码扫描连续完整记录恢复进度。旧实现固定为 FP32、480×832，因此只允许以相同设置续跑；尝试用 BF16 或不同分辨率续写会直接报错，防止一个 LMDB 混入两套数值语义。

最终 LMDB 完成并 `sync()` 成功前不会删除 rank 分片，所以 merge 失败仍可恢复。

### 4.6 可观测性

每个 rank 在结束时报告：

- 成功/失败样本数；
- 对外暴露的输入等待时间；
- GPU stage 时间；
- LMDB commit 时间；
- CUDA 峰值分配显存。

这些指标用于下一轮判断是 input-bound、compute-bound 还是 storage-bound。

### 4.7 Kernel profile 后再启用 `torch.compile`

新增默认关闭的 PyTorch Profiler，可在 rank 0 采集 Chrome trace、CUDA op 表、shape 和显存。首份 FP32 trace 的关键结论：

| 区域/算子 | CUDA 时间占比 |
|---|---:|
| `pipeline/vae_encode` | 99.19% |
| 主要 TF32 Conv3d kernel 族 | 38.18% |
| elementwise kernel 族 | 13.26% |
| NCHW → NHWC 转换 | 6.47% |
| `aten::cat` | 5.37% |
| H2D | 1.13% |

由此排除“继续堆 CPU worker”作为主优化，转而验证 GPU 算子路径。`torch.compile` 能融合部分 elementwise/padding/cache 操作；正式计算仍是 FP32。首次编译约 40–142 秒，但对每 rank 约 2,100 个剩余样本可摊销。

## 5. A100-80GB 隔离测试

测试固定为 8 卡、总计 64 条视频、每卡 8 条；时间取 rank 0，短测试包含首次 warm-up，因此主要用于同条件 A/B。

| 方案 | 时间 | 秒/条/GPU | 相对吞吐 | 暴露输入等待 | GPU stage | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| FP32，batch=1，同步输入，逐条提交 | 35.7 s | 4.46 | 基线 | 7.2 s | 28.0 s | 6.7 GiB |
| FP32，batch=1，预取，32 条提交 | 30.6 s | 3.83 | **+16.7%** | 1.4 s | 28.7 s | 6.7 GiB |
| FP32，batch=2，预取，32 条提交 | 31.5 s | 3.94 | +13.3% | 1.5 s | 29.7 s | 12.8 GiB |
| BF16，batch=1，预取，32 条提交 | 25.9 s | 3.24 | **+37.8%** | 1.4 s | 23.9 s | 6.4 GiB |
| BF16，batch=2，预取，32 条提交 | 26.8 s | 3.35 | +33.2% | 1.6 s | 24.8 s | 12.2 GiB |

Kernel profile 后的单变量实验：

| 候选 | 稳态 GPU 秒/条 | 峰值显存 | 数值差异 | 决策 |
|---|---:|---:|---:|---|
| FP32 eager | 3.026 | 6.7 GiB | 基线 | 保留回退档 |
| `cudnn.benchmark` | 2.913 | 56.8 GiB | relative L2 0.001052 | 拒绝：收益小、显存和差异过大 |
| channels-last-3d | 3.180 | 7.6 GiB | 未继续比较 | 拒绝：比基线慢 |
| compiled FP32 | **2.510** | 11.8 GiB | relative L2 0.000187 | 进入 8 卡门禁 |

8 卡、每卡 8 条的同机对照：eager FP32 的平均稳态 GPU 时间为 3.326 秒/条，compiled FP32 为 2.767 秒/条，即时间下降 16.8%、吞吐提高 20.2%。8 个 rank 均无错误、无 OOM，compiled 峰值显存为 11.8 GiB。

数值对比：

| 对比 | 完全一致 latent | max abs | mean abs | relative L2 | 元数据差异 |
|---|---:|---:|---:|---:|---:|
| FP32 同步 vs FP32 预取 | 64/64 | 0 | 0 | 0 | 0 |
| FP32 eager vs compiled FP32 | 0/64 | 0.003906 | 0.0000562 | 0.000194 | 0 |
| FP32 预取 vs BF16 预取 | 0/64 | 0.14673 | 0.004238 | 0.006940 | 0 |

compiled FP32 的验收门槛按 FP16 落盘分辨率设置为 relative L2 `< 5e-4`、max abs `< 5e-3`、元数据零差异；64 条测试均通过。同一 compiled 图的重复运行前 8 条逐元素一致。最终 merge 会为每条记录写入 `encoder_modes`（旧记录回填为 `eager_fp32`，新记录为 `compiled_fp32`），避免隐藏混合 provenance。

因此当前生产选择 compiled FP32 并复用已完成的 eager FP32 记录。BF16 的差异超过门槛，且从头重建相对断点续跑的净完工收益很小，因此不部署。

## 6. 当前正式运行参数与状态

正式任务参数：

```bash
VAE_BATCH_SIZE=1 \
DECODE_WORKERS=2 \
PREFETCH_DEPTH=4 \
LMDB_COMMIT_INTERVAL=32 \
VAE_PRECISION=fp32 \
COMPILE_VAE=1 \
bash Wan21/scripts/data_preprocessing/run_build_worldplaygen_lmdb.sh
```

2026-07-30 21:39 在 `ai_hgx_01` 以 compiled FP32 重启，恢复点为每个 rank 338–376 条，共 2,947 条。恢复后 8 卡无编码错误，GPU 利用率采样为 100%，显存约 15 GiB/卡；编译 warm-up 后 rank 0 滚动时间稳定到约 2.68 秒/条。日志：

```text
logs/stage0_bootstrap_profiled_20260730_213941.log
```

该后台链在 LMDB 成功生成后才会启动：

```bash
bash Wan21/scripts/training/run_stage0_bidirectional_camera.sh
```

因此现在运行的是 Stage 0 的数据准备，不是训练 step；LMDB 完成和合并成功是训练启动的前置门禁。

## 7. 如何复现验证

本地单元测试与语法检查：

```bash
PYTHONPATH=Wan21:shared \
python -m unittest -v \
  Wan21/tests/test_worldplaygen_lmdb_pipeline.py \
  Wan21/tests/test_camera_gradient_accumulation.py

python -m py_compile \
  Wan21/scripts/data_preprocessing/build_worldplaygen_lmdb.py

git diff --check
```

已通过 8 个测试，覆盖预取顺序、尾 batch、Decord 工作线程兼容、LMDB 原子元数据、旧分片恢复、混合精度拒绝，以及 Stage 0/1 梯度累积。

## 8. 下一轮仍保持 FP32 的优化方向

当前约 94% 时间已在 VAE GPU stage，后续应围绕算子本身做独立 profile：

1. 保存当前 trace 作为回归基线，升级 PyTorch/CUDA 后重新采样 top CUDA ops。
2. 将 Inductor cache 预热纳入启动流程，减少多 rank 首次编译等待；必须验证 cache key 与软件版本绑定。
3. H2D 仅占 1.13%，暂不实现 pinned-memory 双缓冲；只有未来 trace 显示占比上升才重启该方向。
4. `cudnn.benchmark` 和 channels-last 已由 A/B 否决，不进入组合实验。
5. 若继续改写 feature-cache/`cat`，必须独立做 64 条数值门禁和长稳态吞吐对照。

这些候选项不能和精度切换混在一次实验中。每次只改变一个变量，并继续使用“吞吐、GPU 时间、显存、逐元素输出”四项门禁。

## 9. 外部仓库的相关性

因此本次没有照搬其代码。可借鉴的只有通用思想：独立样本可以并行、优化必须用可重复实验和质量指标共同验证。
