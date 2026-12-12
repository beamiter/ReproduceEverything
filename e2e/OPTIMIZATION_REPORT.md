# E2E 代码分析与统一优化

## 结论

`e2e` 原有 12 个 Pluto notebook 共 18,744 行，其中约 11,300 行（60%）是每个文件内嵌的
Pluto Manifest，真正的实现只有约 7,400 行。这 7,400 行里同一批 struct 被反复复制：
`BEVQueryGenerator` 出现在 5 个文件，`KVGenerator`、`SpatialTransformer`、
`TemporalKVGenerator`、`MultiHeadCrossAttention` 各 4 份，25 个符号有重复定义。

复制本身不是最大的问题 —— 问题是这些副本已经**语义漂移**：一份里修好的东西在另一份里
还是坏的，而且是双向的。`kv_generator.jl` 有把位置编码搬到输入设备上的 `|> typeof(cam_feat)`，
三个聚合文件把这行弄丢了；反过来，三个聚合文件把 `TemporalTransformer` 的 `grid_size`
参数化了，独立文件里还写死着 `N = 640`。同一个 `generate_2d_pe` 在四个文件里有三种不同的
坐标约定。继续逐份复制修补只会让分叉继续扩大。

因此用 `e2e_final.jl`（module `JuliaFunE2E`，2,079 行）统一为一个可复用、可测试的模块，
配 `e2e_final_test.jl`（623 行，192 条断言）并删除旧 notebook；旧实现仍可从 Git 历史查阅。

统一实现只定义模型与损失内核，`include` 不产生任何副作用 —— 没有训练循环、没有打印、
没有未设种子的随机张量。需要随机性的函数一律接受 `rng` 参数。

### 审查方式与覆盖范围

12 个文件逐一盘点 + 11 个重复模块族交叉比对，共提出 252 条问题线索；按严重度排序取前 28 条
送对抗验证（默认立场是"该结论不成立"，需在源码上复现才判为真）。其中 11 条完成验证，
**全部确认为真**，多数附有数值复现；余下 17 条因为限额未跑完，属于**未验证**，
下表中已标注。设计与整合方案由本次会话直接完成。

## 主要问题与修正

| 范围 | 原实现问题 | 统一实现 |
| --- | --- | --- |
| **列优先下的 `reshape` 换轴**（3 处独立出现，均已数值复现） | `KVGenerator` 把 `[W,H,C,N,B]` 直接 `reshape` 成 `[C, N·H·W, B]`；`BEVHeatmapFusionModule` 把 `[W,H,C,B]` 直接 `reshape` 成 `[C, W·H, B]`；`FlowMHA` 把 `[head_dim, nhead, Seq, B]` 直接 `reshape` 成 `[head_dim, Seq, B·nhead]`。`reshape` 只是重解释缓冲区而不换轴，元素总数恰好相等所以一律静默通过 | 三处都补上 `permutedims`。KV 的每个 token 现在真的是一个像素的通道向量；heatmap 的 memory 不再是通道与栅格混在一起；多头拆分抽成共用的 `split_heads` / `merge_heads`，并有严格可逆与逐头切片的断言 |
| **BEV 序列布局自相矛盾** | Stage 2 的 `generate_2d_pe`/`BEVQueryGenerator` 按 h-fastest 展平且 `x` 走 `bev_w`；Stage 4 的 `TemporalKVGenerator` 与 Stage 6 的 heatmap reshape 按 w-fastest 且 `x` 走 `bev_h`。Stage 2 产出的序列到 Stage 4 被按另一种顺序重新解释 | 引入 `BEVGeometry` 作为唯一的约定来源：`x`↔`bev_h`、`y`↔`bev_w`、序列 w-fastest。`meter_per_pixel` 与时序边界由它派生，调用方**不能**再各自传入互相矛盾的分辨率 |
| **`generate_2d_pe` 用错边界** | `bev_query_generator.jl` 从下界开始却保留了递减偏移，20×20 栅格被编码到 `(-98.75, -51.25)` —— 完全落在声明的 `(-50, 50)` 之外，且次序反向。它是四份副本里唯一的异类 | 统一为上界向下数，与时序模块同向；`BEVGeometry` 顺带消除了「栅格覆盖范围与 bound 不符」这一类构造期错误 |
| **Stage 4 → Stage 5 交接** | `cat(tkv_ref, tkv_ld, tkv_od, dims=2)` 让 branch 成为最慢轴，而 `TemporalTransformer` 按「grid 最快、branch 次之、T 最慢」解释。默认 `T = 3` 恰好等于分支数，于是切出来的 plan/ld/od 实际是 OD 分支的第 1/2/3 帧；`T ≠ 3` 时更是跨分支截断 | 三路显式在每个时间步内部交错；`TemporalTransformer` 增加 `num_branches`，并有「三路输出必须互不相同」的回归断言 |
| **`TemporalTransformer` 长度校验** | 每帧 token 数写死 `N = 640`（独立文件）；所有版本都缺校验：`total_len ÷ N` 的整除截断会静默按错误的 `T` 切分，`T == 1` 则把零长度 Memory 喂进 cross-attention 而不报错 | `grid_size` / `num_branches` 为构造参数；补 `total_len % N == 0` 与 `T >= 2` 两条显式报错 |
| **多尺度时间编码被打散** | `cat(六个 [T,B] 矩阵..., dims=1)` 得到 `[6T, B]`，再 `reshape` 成 `(6,1,1,T,B)` —— 列优先下这是重解释而非堆叠。当前帧（`Δt = 0`）本该编码成全 0，实际拿到非零值，只有 `T == 1` 时才正确 | 改用 `stack(...; dims=1)` 显式新增通道轴。测试直接断言「当前帧编码为全 0」，这条不变量正好能捕获这类布局错误 |
| **构造张量时的 `setindex!`** | `normalize_xy` / `unnormalize_xy` / `sinusoidal_embedding` / 两个 `generate_*_pe` 都是 `zeros`+循环赋值。`normalize_xy` 确实在 `train_step` 的梯度路径上，反向传播会抛 "Mutating arrays is not supported" | 全部改写为广播/切片构造，数值等价且可安全出现在 Zygote 计算图中；测试对归一化直接求梯度 |
| **设备迁移静默失效** | `BEVQueryGenerator` 把字段标成具体的 `Matrix{Float32}`，`Flux.gpu` / `Flux.f64` 用 fmap 搬完后重建 struct 会被内构造函数 `convert` 回 host Float32；`KVGenerator` 在聚合文件里丢了 `|> typeof(cam_feat)`；`QueryGenerator` 用 host 上的 `1:N` 做 Embedding 索引 | 字段参数化（断言 `Flux.f64` 后确实是 `Float64`）；常量数组统一经 `_like(ref, x)` 搬到输入所在设备；索引改存 `Vector{Int}` 字段随模型迁移 |
| **`TrajectoryEncoder` 无法构造** | `MultiHeadAttention(d_model, nhead=nhead)` —— Flux 0.16 的关键字叫 `nheads`。notebook 里没有任何调用点，所以这个缺陷一直没暴露；仓库里其余 5 处都写对了，它是唯一的异类 | 修正关键字，各段维度与 `dt` 从写死改为参数，并补上构造 + 前向 + mask 不变性的测试 |
| **`mask` 收了不用** | `TransformerEncoderLayer` 签名接收 `mask` 却从不传给 MHA（注释写着"如果有 mask 可以传入"） | 通过 `key_padding_mask` 真正转成注意力掩码传下去；测试断言被 mask 掉的位置不影响输出 |
| **`SeqBatchNorm` 模式不传播** | `Flux.@layer` 不会把 `testmode!` 传进包在里面的 `BatchNorm`，推理时仍用当前 batch 的统计量 | 显式补 `Flux.testmode!(::SeqBatchNorm, mode)`，测试检查内层 `bn.active` |
| **参数建了不用 / 写死切分** | `SceneContextEncoder` 的三个 `Embedding(16 => 96)` 只出现在 struct 定义里，前向从未使用（96 维也与 256 维特征对不上）；`roll_out_impl` 把短/长程切分写死成 `x[:, 1:10, :]` 和 `x[:, 11:40, :]`，与 `traj_len`/`path_len` 配置脱钩 | 换成维度正确、且真正加到时序特征上的 `frame_emb`；切分改用 `m.traj_len` 并校验总长度 |
| **`MultiTaskLoss` 两项权重永不生效** | 直接从 forward 的输出 Dict 里取键，而其中两项对应的键根本不存在 | 改为纯加权内核 `l(flow_loss, planning_loss, bev_loss)`，三项由调用方按自己的监督信号算好传入；配 `planning_l2` / `bev_l2_regularizer` |
| **重复的可视化层** | v2 为了拿注意力权重克隆了一整个 `MultiHeadCrossAttentionWithVis` | 折叠成 `return_attn` 关键字参数，且返回的是 **dropout 之前**的权重（可视化要的是真实关注分布） |
| **每次前向重算位置编码** | `generate_2d_sincos_pos_embed` 在 `KVGenerator` 的前向里被调用 | 可选的 `feat_size` 在构造期预算并随模型迁移设备；不给则现算（同样正确，只是多一次分配） |
| **前向里写死的 256** | `E2EPipeline` 的 forward 用字面量 `256` 做 reshape，与构造参数 `out_channels` 脱钩，改通道数即失败 | 统一用 `m.embed_dim`，各层入口校验通道数 |
| **前向里的调试输出** | `kv_generator.jl` 的三处 `@show`、`bev_feature_pipeline.jl` 的两处 `@show` 留在前向里，每步训练都会打印 | 全部移除 |
| **命名冲突** | `flow_matching.jl` 在顶层重新定义 `MultiHeadAttention`，与 Flux 0.16 导出的同名类型冲突 | 更名为 `FlowMHA`（与 v1/v2 一致），并返回单个数组而非 `(out, scores)` 二元组 |
| **未验证项** | 余下 17 条送检线索因限额未跑完对抗验证，未据此改动代码 | 主要集中在 `e2e_pipeline_v1.jl`（已被 v2 完全覆盖）与几处数值细节；若要跟进，从 Git 历史取回对应文件即可 |

### 一项设计选择，不是缺陷

`generate_2d_sincos_pos_embed` 把坐标归一化到 `(0, 2π]`，频率按 `base^(-2⌊i/2⌋/half)` 从 1
递减到约 `1.2e-4`，因此 `dim = 256` 时约有三分之一的通道数值接近 0。这是原模型的设计选择，
本次**未改变默认行为**，只在文档里写明并把 `base` 暴露为参数。

## 已删除旧文件映射

| 原文件 | `e2e_final.jl` 对应实现 |
| --- | --- |
| `kv_generator.jl` | `KVGenerator`、`generate_2d_sincos_pos_embed` |
| `bev_query_generator.jl` | `BEVQueryGenerator`、`ContentDrivenQueryGenerator`、`generate_2d_pe`、`BEVGeometry` |
| `spatial_transformer.jl` | `MultiHeadCrossAttention`、`CrossAttentionLayer`、`SpatialTransformer`、`split_heads`/`merge_heads` |
| `temporal_kv_generator.jl` | `TemporalKVGenerator`、`temporal_position_encoding` |
| `temporal_transformer.jl` | `TemporalTransformer`、`SeqBatchNorm`、`FFN` |
| `trajectory_encoder.jl` | `TransformerEncoderLayer`、`TrajectoryEncoder`、`compute_temporal_positions`、`key_padding_mask` |
| `multimodel_traj.jl` | `QueryGenerator`、`CartesianFusion`、`MultimodalTrajectoryModel` |
| `heatmap.jl` | `FusionBlock`、`HeatmapTransformer`、`BEVHeatmapFusionModule`、`bev_to_tokens` |
| `flow_matching.jl` | `LearnableQuery`、`FlowMHA`、`SceneContextEncoder`、`FlowTransformerBlock`、`FlowConditionedGPT2`、`FlowTrajModel`、`sample_optimal_transport`、`flow_velocity`、`sample_posterior_euler`、`flow_matching_loss`、`grpo_advantages`、`fpo_loss` |
| `bev_feature_pipeline.jl` | Stage 1-5 的装配，并入 `E2EPipeline` / `plan_features` |
| `e2e_pipeline_v1.jl` | 被 v2 完全覆盖（v2 的每个 stage cell 与 v1 逐字节相同），无独有实现 |
| `e2e_pipeline_v2.jl` | `E2EPipeline`、`plan_features`、`scene_encoding`、`MultiTaskLoss` |

### 未纳入统一实现的部分

* **训练循环**（`train_one_epoch!` / `validate` / `train_model` / `MockDataLoader`，仅 v2 有）——
  这部分代码从未被执行过，且训练的模型当时还不可微。统一实现提供
  `flow_matching_loss`、`MultiTaskLoss`、`planning_l2`、`bev_l2_regularizer` 这些损失内核，
  训练策略与优化器由调用方决定。Round 46 起后验采样支持 Heun
  （`sample_posterior(; method=:heun)` / `sample_posterior_heun`），与 diffusion 对齐。
  Round 59：`trajectory_path_length` / `trajectory_metrics` 审计 `[2,T,B]` 路径；
  `E2EPipeline` 推理暴露 `method=:euler|:heun`。
  Round 63：`sample_posterior` / 流水线支持 `:midpoint`（与 diffusion/exp RK2 对齐）。
  Round 89：`:rk4` / `sample_posterior_rk4`（与 diffusion/exp 对齐）。
  Round 73：`average_displacement_error` / `final_displacement_error`（ADE/FDE）。
  Round 82：`grpo_advantages(; mode=:zscore)`。
  Round 87：`miss_rate`（FDE 阈值 miss）。
  Round 92：`miss_rate(; metric=:ade|:fde)`。
  Round 101：`along_track_error` / `cross_track_error`。
* **可视化与统计打印**（`visualize_2d_sincos_pe`、`visualize_2d_bev_pe`、
  `visualize_temporal_pe`、`visualize_attention_weights`、`compare_attention_heads`）——
  属于 notebook 交互产物。位置编码本身已是纯函数可直接绘制；注意力权重通过
  `return_attn=true` 获取。
* **Mock 数据与端到端演示 cell** —— 相应的形状与数值约定已固化成 `e2e_final_test.jl` 的断言。

## 使用方式

在 `e2e` 目录执行：

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. e2e_final_test.jl
```

在代码中加载：

```julia
include("e2e_final.jl")
using .JuliaFunE2E

geom = BEVGeometry(bev_h = 40, bev_w = 16)          # x↔bev_h, y↔bev_w, 序列 w-fastest
pipe = E2EPipeline(; geom = geom, embed_dim = 256)
Flux.testmode!(pipe)                                 # 含 BatchNorm，推理前必须切换

out = pipe(cam_feat, cam_content_weights, egopose, timestamp,
           sdmap_feat, agent_feats, static_feats, tfl_feats;
           rng = MersenneTwister(42))                # 采样可复现
out["trajectory"]                                    # [2, traj_len + path_len, B]
```

`e2e_final_test.jl` 的 192 条断言覆盖：几何约定与序列布局的往返一致性、位置编码的手算对照、
多头拆分的逐头切片校验、注意力权重在 key 轴上归一化、`KVGenerator` 的 token 映射回归
（改动单个像素只应影响它自己那一列）、当前帧时间编码为全 0、`Flux.f64` 后字段确实变成
`Float64`、`testmode!` 传播、masked pooling 对 padding 不敏感、`FlowMHA` 与逐头循环参照实现
逐元素相符、OT 路径的直线性质、采样在固定种子下可复现、Zygote 梯度有限，以及各层对
非法输入的报错路径。

## Batch H

| 范围 | 原状 | 现状 |
| --- | --- | --- |
| **静止段的 along/cross-track 分解** | GT 段长度为零（停车、起步前静止）时切线退回世界系 `+x`，同一场景旋转后 along/cross 会互换：沿 `+y` 行驶后停车、末点超出 1 m 时给出 along 0 / cross 0.25 | 静止点沿用最近一次非零行驶方向，起步前的前导静止点用第一段非零方向；只有全程静止才退回 `+x`。旋转任意角度结果不变（0.25 / 0） |
| **`miss_rate` 与 NaN** | `count(>(thr), err)`：NaN 与任何数比较都是 false，发散或缺坐标的样本被悄悄算成命中 | 以 `!(e <= thr)` 计 miss，NaN 与 Inf 一样只能算 miss |
| **GRPO `:zscore` 常数组** | 直接减 Float32 均值：常数组（无相对优劣）的均值舍入误差被 `sd` 同步放大，例如 `fill(1000.1f0, 1, 3, 1)` 得到 ±1 的伪优势 | 先减组内最小值再标准化（z-score 平移不变，数学等价）；常数组精确为 0，非常数组结果不变 |

## Batch Q 的轨迹评估与训练目标

### 可变有效长度与候选轨迹

[轨迹指标](trajectory_metrics.jl)使用 `[2, 时间, 批次]` 布局，单条输入可以省略
批次维。可选的 `valid` 为 `[时间, 批次]` 布尔或 0/1 矩阵，单条输入也可传向量。
显式掩码必须为每个样本保留至少一帧。路径长度跨过空帧连接相邻有效位置。
ADE 对有效帧平均，FDE 取最后一个有效位置。沿轨和横轨误差使用有效真值点之间
的切向，停车时沿用已有方向，起始静止时使用首个有效方向。

```julia
include("e2e/e2e_final.jl")
using .JuliaFunE2E
target = [0. 1. 2. NaN; 0. 0. 0. NaN]
pred = [0. 2. 2. NaN; 0. 0. 0. NaN]
mask = Bool[1,1,1,0]
errors = trajectory_errors(pred,target; valid=mask)
@assert only(errors.ade) ≈ 1/3
@assert only(errors.fde) == 0

# 两个完整候选中，第一条平均误差较小，第二条终点更准。
modes = cat([0. 0. 3.; 0. 0. 0.], [4. 4. 0.; 0. 0. 0.]; dims=3)
best = multimodal_trajectory_metrics(modes,zeros(2,3))
@assert best.ade_mode == [1] && best.fde_mode == [2]
@assert best.min_ade == [1.] && best.ade_at_min_fde == [8/3]
```

`multimodal_trajectory_metrics` 的预测张量为 `[2, 时间, 候选, 批次]`。
每个候选的 ADE、FDE 均按整条轨迹计算。两个最小值可来自不同候选，
`ade_at_min_fde` 给出终点最优那条的平均误差。平手优先选第一条。
有效帧有非有限误差的候选不能胜出。没有合格候选时索引为 0，误差为 Inf，
并计作 miss。默认按最小 FDE 与阈值 2 比较，可传 `metric=:ade`。
这些是已知真值后的最优候选统计，不能说明策略在推理时能选中该候选。

旧版在整数类型中先做减法，Int64 两个极值间的距离会绕回 1。现在用更宽的
有符号整数计算差值，保留大整数相邻点之间的单位距离。Float32 模型输出的
单轨指标仍返回 Float32 向量，累加至少使用 Float64。较宽输入保留相应精度。
极大有限值使中间和溢出时，均值改用高精度复算。`miss_rate` 在缩窄输出前
比较阈值，等于阈值时命中，非有限误差仍记为 miss。

### FPO 权重和 GRPO 优势

[流模型目标](flow_objectives.jl)将标量视为全局权重，长度 B 的向量、行向量和
列向量均沿批次维对齐。需要逐坐标或逐时刻权重时，请显式传三维张量，
单例维按目标形状扩展。权重在平方误差平均前应用，零权重位置不贡献损失和
速度场梯度，分母仍包含这些位置。两样本残差 `[1,9]` 配权重 `[1,0]` 的损失
应为 0.5，旧版交叉广播给出 20.5。新的数值梯度检查还覆盖逐时刻权重。

`grpo_advantages` 沿第二维分别计算各样本和各 Monte Carlo 组的相对奖励。
标准化前先平移，再按范围缩放，标准差使用总体定义。非零 `eps` 下限以原奖励
为单位。Float32 原始差值超出范围时，`:positive` 分支提升到 Float64。
不可表示的 Float64 原始差值会抛出 OverflowError。归一化分支仍可处理
正负接近浮点极值的输入。奖励、权重必须有限，`eps` 必须有限且为正。

### 离线环境与持续验证

2026-12-12 的提交 `c3363cd` 在远端 E2E 任务中用时 1,496 秒，原定时限
1,500 秒。当时将工作流时限设为 35 分钟，保留全部测试，按实际导入触发预编译。
在本地现有依赖源、空编译缓存、2 个预编译任务的两轮交换顺序测试中，完整
预编译及导入分别用 227.42 和 239.26 秒，按需路径为 177.78 和 96.87 秒。
编译缓存分别约为 256 和 104 MiB。时间受主机负载影响，未测网络下载。
单独把 Julia 优化级别改为 `-O1` 未见稳定收益，因此沿用默认级别。

旧实验入口的环境快照优先归档 `Manifest-v1.12.toml` 和 `Project.toml`，
只有旧检出没有版本化文件时才使用通用 `Manifest.toml`。两者缺一时明确报错。
当前版本化文件含历史 GPU 相关条目，Pkg 可能提示项目哈希不匹配。在独立副本里
运行 `Pkg.resolve()` 会删除 57 个条目，未改变仓库的原锁文件或既有实验数据。

## Batch AD 流匹配的可控抽样与速度场校验

`sample_optimal_transport` 沿最后一维为每个样本分配一个时间。
轨迹模型的 `flow_matching_loss` 和世界模型的 `world_matching_loss`
都可传入 `times` 和 `noise`，以相同的样本重放损失。噪声和时间沿用
Float32。对于轨迹模型，噪声与已归一化的轨迹同形。

`integrate_velocity` 逐阶段检查速度与状态的所有维度，避免把缺失的批次
维静默广播到多条轨迹。Heun 与 RK4 在下一次求值前保存仍需使用的斜率。
复用工作数组的 `v(t)=t` 从零到一单步积分已经从 1 修正为 0.5。
归档仍可从本目录完整记录 E2E 运行时源码。见
[批次和梯度交叉核验](../docs/FLOW_SAMPLING.md)。

## Batch AI 聚合测试的模型复用与编译成本

以往多个测试模块会各自包含整份模型定义，很多命令合约也通过
`run_carla.jl` 间接加载模型。类型随模块实例而不同，同一批方法需要
重复编译。现在 [all_tests.jl](all_tests.jl) 和 [full_tests.jl](full_tests.jl)
在加载子测试时提供一个作用域内的模型模块。离开测试组后恢复原来的任务
上下文。单独执行测试或命令仍会加载自己的模块。注入 `render_road` 的
视觉测试保留独立副本，以免污染其它测试。

在独立副本中先对相同的 36 个文件逐一计时。两组都通过 2,025 项检查。
原版合计 26 分 42.5 秒，复用版 21 分 28.9 秒。主模型文件分别为
966.6 和 1,025.7 秒。其余文件合计从 635.7 降为 263.0 秒。
这批测试中主模型自身的首次编译仍占大头。

正式入口新增 16 项作用域检查。以下三组本机运行的文件顺序和 2,041 项
通过数均一致，Julia 1.12.6 与 BLAS 各用单线程。机器负载不同，
不把单次耗时当作固定性能保证。

| 运行模式 | 主模型测试 | 全部检查 |
| --- | ---: | ---: |
| 独立加载，默认编译 | 1,337.7 秒 | 38 分 26.4 秒 |
| 复用模块，默认编译 | 1,338.8 秒 | 28 分 08.6 秒 |
| 复用模块，`-O0` | 507.3 秒 | 11 分 21.4 秒 |

默认编译下，复用前后 23 行非计时输出完全一致。关闭优化后有一行不同，
128 个样本的小型训练检查中，第 2 步右侧 MAE 从 0.03359386324882507
变为 0.033593859523534775，差一个 Float32 刻度。通过正式运行器的
快速模式再测，完整 E2E 用时 11 分 12.3 秒，得到相同的快速模式数值。
默认集成测试与普通训练保留原编译方式。旧入口一次干净副本回归耗时
33 分 12.8 秒，超过本地原先的 30 分钟时限。因此这次也为本地和 CI
增加了时间余量。命令和选项见[离线回归说明](../docs/OFFLINE_REGRESSION.md)。
