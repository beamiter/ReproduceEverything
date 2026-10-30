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
