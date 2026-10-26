"""
    JuliaFunE2E

BEV Transformer 端到端自动驾驶感知 + 规划栈的统一实现。

本模块合并了 `e2e/` 目录下原有的 12 个 Pluto notebook。原 notebook 中同一批
struct 最多被复制 5 份（`BEVQueryGenerator` 出现在 5 个文件里），彼此已经出现
语义漂移：一份修好的问题在另一份里仍然存在。此处保留每个模块唯一一份实现，
并修掉交叉比对中确认的缺陷。

## 数据流

```
相机特征或视频 token [C, N_patch, T, B]
  │ 共享 SpatialTransformer + 时序融合
  ▼ 一份 BEV
  ├─ 辅助查询：占用 / 车道 / 物体 / 灯
  └─ 快路径：运动学 + 路线 + 音频 + 轨迹 query → 动作 [δ, a]
       └─ 后轴自行车滚成 xy
  慢路径 Flow Matching 与动作条件世界模型仍走共用 ODE 积分器
```

## 约定

* 张量一律 Flux 风格 `[特征, 序列, 批次]`，元素类型 `Float32`。
* **BEV 几何**：`x`（纵向）对应 `bev_h` 轴，`y`（横向）对应 `bev_w` 轴；
  BEV 序列按 **w-fastest** 展平，即 `s = i_w + (i_h - 1) * bev_w`。
  全部位置编码、时序 KV、heatmap reshape 共用这一套约定，由 [`BEVGeometry`]
  统一派生，调用方不能再各自传入互相矛盾的 `meter_per_pixel`。
* 本模块**只定义**模型与损失内核，`include` 不产生任何副作用：没有训练循环、
  没有打印、没有模型实例化。采样接口接受 `rng`；Flux 内层初始化还使用任务
  RNG，因此命令行示例显式设置种子。
* 神经网络前向路径支持 Zygote；CPU 动力学滚动、场景生成和评估不属于可微路径。

## 用法

```julia
include("e2e_final.jl")
using .JuliaFunE2E

rng = Random.MersenneTwister(20260913)
pipe = local_driving_pipeline(; rng)
batch = synthetic_driving_batch(pipe; rng)
train_driving!(pipe, batch)
infer_driving(pipe, batch)
```

命令行入口是 `run_drive.jl`，图由 `viz.jl` 写成 `plots/follow_lanechange.png`。
"""
module JuliaFunE2E

using Flux
using Flux: glorot_uniform, Dense, Chain, Conv, Dropout, LayerNorm, BatchNorm, Embedding
using Flux.Losses: logitcrossentropy
using NNlib
using NNlib: softmax, batched_mul, batched_transpose, batched_adjoint
using LinearAlgebra: I
using Random
using Random: AbstractRNG
using Statistics: mean

export
    # 几何与位置编码
    BEVGeometry,
    ngrid,
    meter_per_pixel,
    xbound_temporal,
    ybound_temporal,
    bev_seq_to_spatial,
    bev_spatial_to_seq,
    bev_to_tokens,
    generate_2d_sincos_pos_embed,
    generate_2d_pe,
    sinusoidal_embedding,
    temporal_position_encoding,
    normalize_xy,
    unnormalize_xy,
    trajectory_path_length,
    trajectory_metrics,
    average_displacement_error,
    final_displacement_error,
    miss_rate,
    along_track_error,
    cross_track_error,
    TRAJ_MEAN,
    TRAJ_STD,
    # 注意力基元
    split_heads,
    merge_heads,
    MultiHeadCrossAttention,
    CrossAttentionLayer,
    self_attention,
    FFN,
    SeqBatchNorm,
    # Stage 1-5
    KVGenerator,
    BEVQueryGenerator,
    ContentDrivenQueryGenerator,
    SpatialTransformer,
    TemporalKVGenerator,
    TemporalTransformer,
    frame_tokens,
    # Stage 6-7
    FusionBlock,
    HeatmapTransformer,
    BEVHeatmapFusionModule,
    QueryGenerator,
    CartesianFusion,
    MultimodalTrajectoryModel,
    num_outputs,
    # 历史轨迹编码
    TransformerEncoderLayer,
    TrajectoryEncoder,
    key_padding_mask,
    compute_temporal_positions,
    # Stage 8 Flow Matching
    LearnableQuery,
    FlowMHA,
    SceneContextEncoder,
    FlowTransformerBlock,
    FlowConditionedGPT2,
    FlowTrajModel,
    horizon,
    sample_optimal_transport,
    flow_velocity,
    sample_posterior_euler,
    sample_posterior_heun,
    sample_posterior_midpoint,
    sample_posterior_rk4,
    sample_posterior,
    flow_matching_loss,
    grpo_advantages,
    fpo_loss,
    integrate_velocity,
    # 独立研究接口：动作、查询、感官 token、世界模型
    BicycleKinematics,
    rollout_actions,
    AUDIO_CUES,
    ROUTE_MANEUVERS,
    REASON_LABELS,
    AudioEncoder,
    RouteEncoder,
    VideoPatchEncoder,
    AuxQueryHead,
    ActionDecoder,
    teacher_forced_actions,
    action_chunk_loss,
    ReasonHead,
    class_ids,
    assemble_policy_context,
    occupancy_overlap,
    comfort_cost,
    progress_reward,
    arrival_match,
    driving_reward,
    advantages_from_rewards,
    ActionWorldModel,
    world_velocity,
    world_matching_loss,
    sample_next_latent,
    DrivingBatch,
    synthetic_driving_batch,
    imitate_step!,
    fit_scenarios!,
    predict_controls,
    local_driving_pipeline,
    train_driving!,
    infer_driving,
    fit_tracking!,
    latest_driving_state,
    SafetyLimits,
    OfflineScenario,
    synthetic_offline_scenarios,
    offline_observation,
    reference_offline_policy,
    baseline_policy,
    safe_action,
    run_closed_loop,
    summarize_closed_loop,
    evaluate_paired,
    OfflineDrivingPolicy,
    offline_context,
    offline_training_data,
    fit_offline_policy!,
    VisualObservation,
    visual_observation,
    write_rgb_ppm,
    VisualDrivingPolicy,
    visual_actions,
    fit_visual_policy!,
    CarlaFrame,
    CarlaSession,
    start_carla,
    reset_carla!,
    step_carla!,
    close_carla!,
    carla_observation,
    carla_policy_control,
    read_carla_frame,
    collect_carla!,
    load_carla_dataset,
    run_carla_episode!,
    # 顶层
    E2EPipeline,
    plan_features,
    scene_encoding,
    MultiTaskLoss,
    planning_l2,
    bev_l2_regularizer

# ═══════════════════════════════════════════════════════════════════════════
# 0. 内部工具
# ═══════════════════════════════════════════════════════════════════════════

"""
    _like(ref, x) -> AbstractArray

把常量数组 `x` 搬到与 `ref` 相同的设备上（CPU/GPU），元素类型保持 `x` 的。
用于把 host 上算好的位置编码喂给可能位于 GPU 的前向过程。

原 notebook 里 `kv_generator.jl` 用 `|> typeof(cam_feat)` 做这件事，而三个聚合
文件把这行弄丢了，导致 `gpu(model)` 之后前向会在 host/device 混算处报
"Scalar indexing is disallowed"。
"""
_like(ref::AbstractArray, x::AbstractArray) = copyto!(similar(ref, eltype(x), size(x)), x)
_like(::Array, x::Array) = x   # CPU 上无需拷贝

# ═══════════════════════════════════════════════════════════════════════════
# 1. BEV 几何：整个栈唯一的坐标约定来源
# ═══════════════════════════════════════════════════════════════════════════

"""
    BEVGeometry(; bev_h=40, bev_w=16, xbound=(-50f0, 50f0), ybound=(-32f0, 32f0))

BEV 栅格的物理几何。**`x`（纵向）沿 `bev_h` 轴，`y`（横向）沿 `bev_w` 轴**，
BEV 序列按 w-fastest 展平：`s = i_w + (i_h - 1) * bev_w`。

原实现里这套约定在三个地方互相矛盾：`generate_2d_pe`（v2 版）按 h-fastest 且
`x` 走 `bev_w`；`TemporalKVGenerator` 按 w-fastest 且 `x` 走 `bev_h`；
Stage 6 的 `reshape(plan_bev, C, bev_w, bev_h, B)` 又是 w-fastest。
于是 Stage 2 产出的序列到 Stage 4 被按另一种顺序重新解释。这里以多数派
（时序 KV + heatmap + `bev_feature_pipeline.jl`/`v1` 的 `generate_2d_pe`）为准，
也符合默认值的几何直觉：纵向 100 m 分 40 格、横向 64 m 分 16 格。
"""
struct BEVGeometry
    bev_h::Int
    bev_w::Int
    xbound::NTuple{2,Float32}
    ybound::NTuple{2,Float32}
end

function BEVGeometry(;
    bev_h::Int = 40,
    bev_w::Int = 16,
    xbound::NTuple{2,Real} = (-50.0f0, 50.0f0),
    ybound::NTuple{2,Real} = (-32.0f0, 32.0f0),
)
    bev_h > 0 && bev_w > 0 || throw(ArgumentError("bev_h/bev_w 必须为正，收到 ($bev_h, $bev_w)"))
    xb = (Float32(xbound[1]), Float32(xbound[2]))
    yb = (Float32(ybound[1]), Float32(ybound[2]))
    xb[2] > xb[1] || throw(ArgumentError("xbound 必须递增，收到 $xb"))
    yb[2] > yb[1] || throw(ArgumentError("ybound 必须递增，收到 $yb"))
    return BEVGeometry(bev_h, bev_w, xb, yb)
end

"BEV token 总数 `bev_h * bev_w`。"
ngrid(g::BEVGeometry) = g.bev_h * g.bev_w

"""
    meter_per_pixel(g) -> (x 方向每格米数, y 方向每格米数)

由边界和格数唯一确定，不再由调用方自行传入 —— 原来 v1/v2 传的是
`(x跨度/bev_w, y跨度/bev_h)`，与它们自己的 `TemporalKVGenerator` 相反。
"""
meter_per_pixel(g::BEVGeometry) =
    ((g.xbound[2] - g.xbound[1]) / g.bev_h, (g.ybound[2] - g.ybound[1]) / g.bev_w)

"`TemporalKVGenerator` 需要的 `(min, max, step)` 三元组。"
xbound_temporal(g::BEVGeometry) = (g.xbound[1], g.xbound[2], meter_per_pixel(g)[1])
ybound_temporal(g::BEVGeometry) = (g.ybound[1], g.ybound[2], meter_per_pixel(g)[2])

"""
    bev_seq_to_spatial(x, g) -> [C, bev_w, bev_h, B...]

把 BEV 序列 `[C, bev_h*bev_w, ...]` 摊回空间排布。因为约定是 w-fastest，
第二轴展开成 `bev_w`、第三轴才是 `bev_h`。
"""
function bev_seq_to_spatial(x::AbstractArray, g::BEVGeometry)
    size(x, 2) == ngrid(g) ||
        throw(DimensionMismatch("BEV 序列长度 $(size(x, 2)) ≠ bev_h*bev_w = $(ngrid(g))"))
    return reshape(x, size(x, 1), g.bev_w, g.bev_h, size(x)[3:end]...)
end

"`bev_seq_to_spatial` 的逆操作。"
bev_spatial_to_seq(x::AbstractArray, g::BEVGeometry) =
    reshape(x, size(x, 1), ngrid(g), size(x)[4:end]...)

# ═══════════════════════════════════════════════════════════════════════════
# 2. 位置编码
#    全部改写为广播构造：没有 setindex!，因此可以出现在 Zygote 计算图里。
#    原实现用 `zeros(...)` + 循环赋值，放进 `Flux.gradient` 会直接抛
#    "Mutating arrays is not supported"。
# ═══════════════════════════════════════════════════════════════════════════

"""
    generate_2d_sincos_pos_embed(W, H, dim; base=10000f0) -> Array{Float32,3}

图像平面的 2D Sin-Cos 位置编码，返回 `[W, H, dim]`。前 `dim÷2` 个通道编码
`y`、后 `dim÷2` 编码 `x`（与原实现的 `cat(pos_y, pos_x, dims=3)` 一致，
保证老 checkpoint 的语义不变）。

注意 `dim` 必须是偶数；原实现对奇数 `dim` 会静默少算一个通道。

频率设计说明：坐标先归一化到 `(0, 2π]`，频率按 `base^(-2⌊i/2⌋/half)` 从 1 递减
到约 `1.2e-4`。这意味着最低频的若干通道数值接近 0（`dim=256` 时约有 1/3 的通道
标准差 < 1e-3）。这是原模型的设计选择而非缺陷，若要压缩频段可调小 `base`。
"""
function generate_2d_sincos_pos_embed(W::Int, H::Int, dim::Int; base::Float32 = 10_000.0f0)
    iseven(dim) || throw(ArgumentError("dim 必须是偶数，收到 $dim"))
    half = dim ÷ 2
    idx = 0:(half-1)
    freq = reshape(base .^ (-2.0f0 .* Float32.(idx .÷ 2) ./ Float32(half)), 1, 1, half)
    # i 为偶数取 sin、奇数取 cos，用掩码代替分支以保持广播
    even = reshape(Float32.(iseven.(idx)), 1, 1, half)
    ang_x = reshape(Float32.((1:W) ./ W .* 2π), W, 1, 1) .* freq
    ang_y = reshape(Float32.((1:H) ./ H .* 2π), 1, H, 1) .* freq
    pos_x = repeat(even .* sin.(ang_x) .+ (1.0f0 .- even) .* cos.(ang_x), 1, H, 1)
    pos_y = repeat(even .* sin.(ang_y) .+ (1.0f0 .- even) .* cos.(ang_y), W, 1, 1)
    return cat(pos_y, pos_x, dims = 3)
end

"""
    generate_2d_pe(g::BEVGeometry, query_dim) -> Array{Float32,3}

BEV 栅格的度量型 Sin-Cos 位置编码，返回 `[query_dim, bev_h*bev_w, 1]`，
序列按 w-fastest 排列。通道分四段：`[sin x; cos x; sin y; cos y]`，
因此 `query_dim` 必须是 4 的倍数。

栅格中心取自上界向下数：`x_i = xmax - (i - 0.5)·mpp_x`，与
`TemporalKVGenerator` 的角点网格同向（都是自上而下）。
"""
function generate_2d_pe(g::BEVGeometry, query_dim::Int)
    query_dim % 4 == 0 || throw(ArgumentError("query_dim 必须是 4 的倍数，收到 $query_dim"))
    d_half = query_dim ÷ 2
    div_term = reshape(10_000.0f0 .^ (Float32.(0:2:(d_half-1)) ./ Float32(d_half)), :, 1)
    mpp = meter_per_pixel(g)
    xs = g.xbound[2] .- (Float32.(0:(g.bev_h-1)) .+ 0.5f0) .* mpp[1]   # 沿 bev_h
    ys = g.ybound[2] .- (Float32.(0:(g.bev_w-1)) .+ 0.5f0) .* mpp[2]   # 沿 bev_w
    # w-fastest 展平：先把 (bev_w, bev_h) 网格摊成一行
    xf = reshape(repeat(reshape(xs, 1, g.bev_h), g.bev_w, 1), 1, :)
    yf = reshape(repeat(reshape(ys, g.bev_w, 1), 1, g.bev_h), 1, :)
    pe =
        vcat(sin.(xf ./ div_term), cos.(xf ./ div_term), sin.(yf ./ div_term), cos.(yf ./ div_term))
    return reshape(pe, query_dim, ngrid(g), 1)
end

"""
    sinusoidal_embedding(t, dim; min_period=4f-3, max_period=4f0) -> [dim, B]

Flow Matching 的连续时间 `t ∈ [0,1]` 正弦嵌入。周期在 `[min_period, max_period]`
之间指数分布，奇偶通道分别取 sin / cos。
"""
function sinusoidal_embedding(
    time_steps::AbstractVector,
    dim::Int;
    min_period::Real = 4.0f-3,
    max_period::Real = 4.0f0,
)
    iseven(dim) || throw(ArgumentError("dim 必须是偶数，收到 $dim"))
    half = dim ÷ 2
    half > 1 || throw(ArgumentError("dim 至少为 4，收到 $dim"))
    frac = Float32.(0:(half-1)) ./ Float32(half - 1)
    period = Float32(min_period) .* (Float32(max_period) / Float32(min_period)) .^ frac
    freq = reshape(2.0f0 .* Float32(π) ./ period, half, 1)          # [half, 1]
    ang = freq .* reshape(Float32.(time_steps), 1, :)               # [half, B]
    # 交错成 [sin₁, cos₁, sin₂, cos₂, ...]，与原实现的 emb[2i-1] / emb[2i] 一致
    return reshape(
        permutedims(cat(sin.(ang), cos.(ang), dims = 3), (3, 1, 2)),
        dim,
        length(time_steps),
    )
end

"""
    temporal_position_encoding(delta_t, kernels) -> [2*length(kernels), T, B]

多尺度时间差编码。对每个感受野 `k`（默认 `-1, -2, -4` 秒）同时给出截断线性
`clamp(Δt/k, 0, 1)` 和有界指数编码。

过去帧相对当前帧的 `Δt` 为负，除以负的 `k` 之后比值 `r` 为正。原式 `1 - exp(r)`
在 `r = 0` 时是 0，但几秒之外就会到 `-10²` 量级，和已经截断到 `[0, 1]` 的线性通道
不在一个尺度上。这里改成 `sign(r) * expm1(-|r|)`：`r = 0` 仍是 0，在 0 附近的
一阶导与原式相同，值域落在 `[-1, 1]`。

原实现用 `cat(时间编码..., dims=1)` 把 6 个 `[T,B]` 矩阵摞成 `[6T, B]`，再
`reshape` 成 `(6,1,1,T,B)` —— 列优先下这是重解释而不是堆叠，当前帧
（`Δt = 0`）本该编码成全 0，实际拿到的是非零值，只有 `T == 1` 时才正确。
这里改用 `stack` 显式新增一个通道轴。
"""
function temporal_position_encoding(delta_t::AbstractMatrix, kernels::NTuple{K,Float32}) where {K}
    all(isfinite, delta_t) || throw(ArgumentError("delta_t 必须全部有限"))
    all(k -> k != 0 && isfinite(k), kernels) ||
        throw(ArgumentError("时间感受野必须是有限非零值"))
    parts = reduce(
        vcat,
        (
            begin
                ratio = delta_t ./ k
                [clamp.(ratio, 0.0f0, 1.0f0), sign.(ratio) .* expm1.(-abs.(ratio))]
            end for k in kernels
        ),
    )
    return stack(parts; dims = 1)                                   # [2K, T, B]
end

"轨迹归一化常数（x 纵向、y 横向），原实现在 4 个文件里各抄了一份。"
const TRAJ_MEAN = (21.7872f0, 0.0f0)
const TRAJ_STD = (25.926981f0, 2.0f0)

"""
    normalize_xy(traj) -> [2, Seq, B]

轨迹归一化。原实现 `similar` + `setindex!` 会让反向传播抛
"Mutating arrays is not supported"（它确实在 `train_step` 的梯度路径上），
这里改为按行切片再 `vcat`，数值完全一致且 AD 安全。
"""
normalize_xy(traj::AbstractArray) = vcat(
    (traj[1:1, :, :] .- TRAJ_MEAN[1]) ./ TRAJ_STD[1],
    (traj[2:2, :, :] .- TRAJ_MEAN[2]) ./ TRAJ_STD[2],
)

"`normalize_xy` 的逆变换。"
unnormalize_xy(traj_norm::AbstractArray) = vcat(
    traj_norm[1:1, :, :] .* TRAJ_STD[1] .+ TRAJ_MEAN[1],
    traj_norm[2:2, :, :] .* TRAJ_STD[2] .+ TRAJ_MEAN[2],
)

"""
    trajectory_path_length(traj) -> Vector

Arc length along an xy trajectory `[2, T, B]` (or `[2, T]` → length scalar as
length-1 vector).  Uses `hypot` segment sums so extreme deltas stay finite.
"""
function trajectory_path_length(traj::AbstractArray)
    ndims(traj) == 2 && size(traj, 1) == 2 &&
        return trajectory_path_length(reshape(traj, 2, size(traj, 2), 1))
    (ndims(traj) == 3 && size(traj, 1) == 2) ||
        throw(ArgumentError("traj 需为 [2, T] 或 [2, T, B]，收到 size=$(size(traj))"))
    T, B = size(traj, 2), size(traj, 3)
    out = zeros(Float32, B)
    T < 2 && return out
    @inbounds for b = 1:B
        s = 0.0f0
        for t = 1:(T-1)
            s += hypot(traj[1, t+1, b] - traj[1, t, b], traj[2, t+1, b] - traj[2, t, b])
        end
        out[b] = s
    end
    return out
end

"""
    trajectory_metrics(traj) -> NamedTuple

Public audit for sampled / GT trajectories `[2, T, B]`:
`n`, `path_length`, `displacement`, `peak_abs_x`, `peak_abs_y` (per-batch vectors
except `n`).
"""
function trajectory_metrics(traj::AbstractArray)
    ndims(traj) == 2 && size(traj, 1) == 2 &&
        return trajectory_metrics(reshape(traj, 2, size(traj, 2), 1))
    (ndims(traj) == 3 && size(traj, 1) == 2) ||
        throw(ArgumentError("traj 需为 [2, T] 或 [2, T, B]，收到 size=$(size(traj))"))
    T, B = size(traj, 2), size(traj, 3)
    path_length = trajectory_path_length(traj)
    displacement = zeros(Float32, B)
    peak_abs_x = zeros(Float32, B)
    peak_abs_y = zeros(Float32, B)
    @inbounds for b = 1:B
        px = py = 0.0f0
        for t = 1:T
            px = max(px, abs(traj[1, t, b]))
            py = max(py, abs(traj[2, t, b]))
        end
        peak_abs_x[b] = px
        peak_abs_y[b] = py
        if T >= 1
            displacement[b] =
                hypot(traj[1, T, b] - traj[1, 1, b], traj[2, T, b] - traj[2, 1, b])
        end
    end
    return (; n = T, path_length, displacement, peak_abs_x, peak_abs_y)
end

"""
    average_displacement_error(pred, target) -> Vector{Float32}

Per-batch ADE: mean Euclidean distance over time between predicted and GT
xy trajectories `[2, T, B]` (or `[2, T]`).
"""
function average_displacement_error(pred::AbstractArray, target::AbstractArray)
    pred, target = _traj_pair(pred, target)
    T, B = size(pred, 2), size(pred, 3)
    out = zeros(Float32, B)
    T < 1 && return out
    @inbounds for b = 1:B
        s = 0.0f0
        for t = 1:T
            s += hypot(pred[1, t, b] - target[1, t, b], pred[2, t, b] - target[2, t, b])
        end
        out[b] = s / Float32(T)
    end
    return out
end

"""
    final_displacement_error(pred, target) -> Vector{Float32}

Per-batch FDE: Euclidean distance at the last timestep.
"""
function final_displacement_error(pred::AbstractArray, target::AbstractArray)
    pred, target = _traj_pair(pred, target)
    T, B = size(pred, 2), size(pred, 3)
    out = zeros(Float32, B)
    T < 1 && return out
    @inbounds for b = 1:B
        out[b] = hypot(pred[1, T, b] - target[1, T, b], pred[2, T, b] - target[2, T, b])
    end
    return out
end

"""
    miss_rate(pred, target; threshold=2, metric=:fde) -> Float32

Fraction of batch samples whose displacement error is not within `threshold`.
`metric` is `:fde` (default — standard trajectory-prediction miss rate on
[`final_displacement_error`](@ref)) or `:ade` (on
[`average_displacement_error`](@ref)). A NaN error (diverged or missing
coordinates) counts as a miss, like `Inf`; it can never count as a hit.
"""
function miss_rate(
    pred::AbstractArray,
    target::AbstractArray;
    threshold::Real = 2,
    metric::Symbol = :fde,
)
    thr = Float32(threshold)
    thr >= 0 && isfinite(thr) || throw(ArgumentError("threshold must be finite and nonnegative"))
    metric in (:fde, :ade) ||
        throw(ArgumentError("metric must be :fde or :ade, got $metric"))
    err = metric === :fde ? final_displacement_error(pred, target) :
          average_displacement_error(pred, target)
    isempty(err) && return 0.0f0
    # `!(e <= thr)` rather than `e > thr`: every comparison with NaN is false.
    return Float32(count(e -> !(e <= thr), err) / length(err))
end

"""
    along_track_error(pred, target) -> Vector{Float32}

Mean absolute along-track error: projection of `pred − target` onto the GT
path tangent (from the previous GT point). A zero-length GT segment (e.g. the
vehicle has stopped) keeps the most recent nonzero tangent; leading stationary
points use the first nonzero one. Only an entirely stationary GT falls back to
`+x`.
"""
function along_track_error(pred::AbstractArray, target::AbstractArray)
    return _track_errors(pred, target).along
end

"""
    cross_track_error(pred, target) -> Vector{Float32}

Mean absolute cross-track error: projection of `pred − target` onto the left
normal of the GT tangent (same tangent rule as [`along_track_error`](@ref)).
"""
function cross_track_error(pred::AbstractArray, target::AbstractArray)
    return _track_errors(pred, target).cross
end

function _track_errors(pred::AbstractArray, target::AbstractArray)
    pred, target = _traj_pair(pred, target)
    Tlen, B = size(pred, 2), size(pred, 3)
    along = zeros(Float32, B)
    cross = zeros(Float32, B)
    Tlen < 1 && return (; along, cross)
    @inbounds for b = 1:B
        s_a = 0.0f0
        s_c = 0.0f0
        # A fixed world `+x` for a stopped segment would make the split depend on
        # the scene's rotation, so carry the GT direction across stationary points.
        ux, uy = 1.0f0, 0.0f0
        for t = 2:Tlen
            seg = _gt_unit_segment(target, t, b)
            if seg !== nothing
                ux, uy = seg
                break
            end
        end
        for t = 1:Tlen
            if t > 1
                seg = _gt_unit_segment(target, t, b)
                seg === nothing || ((ux, uy) = seg)
            end
            ex = pred[1, t, b] - target[1, t, b]
            ey = pred[2, t, b] - target[2, t, b]
            s_a += abs(ex * ux + ey * uy)
            s_c += abs(-ex * uy + ey * ux)
        end
        along[b] = s_a / Float32(Tlen)
        cross[b] = s_c / Float32(Tlen)
    end
    return (; along, cross)
end

"Unit GT direction of segment `t-1 → t`, or `nothing` for a (near) zero-length segment."
function _gt_unit_segment(target::AbstractArray, t::Int, b::Int)
    dx = target[1, t, b] - target[1, t-1, b]
    dy = target[2, t, b] - target[2, t-1, b]
    n = hypot(dx, dy)
    return n < 1.0f-8 ? nothing : (Float32(dx / n), Float32(dy / n))
end

function _traj_pair(pred::AbstractArray, target::AbstractArray)
    if ndims(pred) == 2 && size(pred, 1) == 2
        pred = reshape(pred, 2, size(pred, 2), 1)
    end
    if ndims(target) == 2 && size(target, 1) == 2
        target = reshape(target, 2, size(target, 2), 1)
    end
    (ndims(pred) == 3 && size(pred, 1) == 2) ||
        throw(ArgumentError("pred 需为 [2, T] 或 [2, T, B]，收到 size=$(size(pred))"))
    (ndims(target) == 3 && size(target, 1) == 2) ||
        throw(ArgumentError("target 需为 [2, T] 或 [2, T, B]，收到 size=$(size(target))"))
    size(pred) == size(target) ||
        throw(DimensionMismatch("pred $(size(pred)) 与 target $(size(target)) 形状不一致"))
    return pred, target
end

# ═══════════════════════════════════════════════════════════════════════════
# 3. 注意力基元
# ═══════════════════════════════════════════════════════════════════════════

"""
    split_heads(x, head_dim, nhead) -> [head_dim, N, nhead*B]

把 `[nhead*head_dim, N, B]` 拆成多头并折进 batch 轴。第三轴的排布是
**head 最快、batch 次之**，`merge_heads` 必须按同样顺序折回。

必须先 `permutedims` 再 `reshape`：Julia 是列优先，`reshape` 只是重解释缓冲区。
`flow_matching.jl` 的 `MultiHeadAttention` 少了这步 permute，把 head 轴同时
散进了 token 轴和 batch 轴（实测 4 头时 48 个元素里有 44 个落错位置，
只有 `nhead == 1` 时才恰好正确）。
"""
function split_heads(x::AbstractArray{T,3}, head_dim::Int, nhead::Int) where {T}
    _, N, B = size(x)
    return reshape(
        permutedims(reshape(x, head_dim, nhead, N, B), (1, 3, 2, 4)),
        head_dim,
        N,
        nhead * B,
    )
end

"`split_heads` 的逆操作：`[head_dim, N, nhead*B]` → `[nhead*head_dim, N, B]`。"
function merge_heads(y::AbstractArray{T,3}, head_dim::Int, nhead::Int, N::Int, B::Int) where {T}
    return reshape(
        permutedims(reshape(y, head_dim, N, nhead, B), (1, 3, 2, 4)),
        head_dim * nhead,
        N,
        B,
    )
end

"""
    MultiHeadCrossAttention(embed_dim, nhead; dropout_rate=0.1)

多头交叉注意力，位置编码加在 Q/K 投影**之前**（V 保持原始内容）。
`(mha)(tgt, src, tgt_pos, src_pos; return_attn=false)`：

* `tgt` `[D, N_q, B]`，`src` `[D, N_k, B]`，返回 `[D, N_q, B]`；
* `return_attn=true` 时额外返回 **dropout 之前**的注意力权重
  `[N_k, N_q, nhead, B]`（每个 query 列在第 1 轴上和为 1）。

原 v2 为了拿注意力权重专门克隆了一份 `MultiHeadCrossAttentionWithVis`，
这里折叠成一个关键字参数，不再维护两份同样的层。
"""
struct MultiHeadCrossAttention{Q,K,V,O}
    nhead::Int
    head_dim::Int
    scale::Float32
    q_proj::Q
    k_proj::K
    v_proj::V
    out_proj::O
    attn_drop::Dropout
    out_drop::Dropout
end
Flux.@layer MultiHeadCrossAttention

function MultiHeadCrossAttention(embed_dim::Int, nhead::Int; dropout_rate::Real = 0.1)
    embed_dim % nhead == 0 ||
        throw(ArgumentError("embed_dim=$embed_dim 必须能被 nhead=$nhead 整除"))
    head_dim = embed_dim ÷ nhead
    return MultiHeadCrossAttention(
        nhead,
        head_dim,
        Float32(1 / sqrt(head_dim)),
        Dense(embed_dim => embed_dim),
        Dense(embed_dim => embed_dim),
        Dense(embed_dim => embed_dim),
        Dense(embed_dim => embed_dim),
        Dropout(Float32(dropout_rate)),
        Dropout(Float32(dropout_rate)),
    )
end

"Binary token validity; false values are removed before any learned projection."
function _validated_token_mask(mask::AbstractArray, N::Int, B::Int)
    size(mask) == (1, N, B) ||
        throw(DimensionMismatch("token mask must have shape (1, $N, $B)"))
    N > 0 && B > 0 || throw(ArgumentError("token sequence and batch must be nonempty"))
    all(x -> x == 0 || x == 1, mask) ||
        throw(ArgumentError("validity masks must contain only 0/1 or Bool"))
    return mask .> 0
end

_masked_tokens(x, valid) = ifelse.(valid, x, zero(eltype(x)))

function _finite_valid_values(x, valid, name)
    clean = _masked_tokens(x, valid)
    all(isfinite, clean) || throw(ArgumentError("$name has non-finite valid values"))
    return clean
end

"Add one finite sentinel key only for batches with no real keys."
function _safe_key_visibility(valid)
    N = size(valid, 2)
    present = any(valid; dims = 2)
    first_key = Flux.ChainRulesCore.ignore_derivatives() do
        _like(valid, reshape(collect(1:N), 1, N, 1)) .== 1
    end
    return valid .| (first_key .& .!present), present
end

function (mha::MultiHeadCrossAttention)(
    tgt::AbstractArray,
    src::AbstractArray,
    tgt_pos = nothing,
    src_pos = nothing;
    return_attn::Bool = false,
    key_valid = nothing,
)
    D, N_q, B = size(tgt)
    N_k = size(src, 2)
    N_k > 0 || throw(ArgumentError("attention requires at least one source token"))
    valid = key_valid === nothing ? nothing : _validated_token_mask(key_valid, N_k, B)
    safe_src = valid === nothing ? src : _finite_valid_values(src, valid, "attention source")

    query_in = tgt_pos === nothing ? tgt : tgt .+ tgt_pos
    key_in = src_pos === nothing ? safe_src : safe_src .+ src_pos
    key_in = valid === nothing ? key_in : _finite_valid_values(key_in, valid, "attention key")

    Q = split_heads(mha.q_proj(query_in), mha.head_dim, mha.nhead)
    K = split_heads(mha.k_proj(key_in), mha.head_dim, mha.nhead)
    V = split_heads(mha.v_proj(safe_src), mha.head_dim, mha.nhead)

    # [N_k, N_q, nhead*B]，在 N_k 轴归一化 —— 每个 query 对所有 key 的权重和为 1
    scores = batched_mul(batched_adjoint(K), Q) .* mha.scale
    present = nothing
    if valid !== nothing
        visible, present = _safe_key_visibility(valid)
        scores = reshape(ifelse.(key_padding_mask(visible),
            reshape(scores, N_k, N_q, mha.nhead, B), typemin(eltype(scores))),
            N_k, N_q, mha.nhead * B)
    end
    attn = softmax(scores, dims = 1)

    out = merge_heads(batched_mul(V, mha.attn_drop(attn)), mha.head_dim, mha.nhead, N_q, B)
    final_out = mha.out_drop(mha.out_proj(out))
    if present !== nothing
        final_out = _masked_tokens(final_out, present)
        attn = reshape(_masked_tokens(reshape(attn, N_k, N_q, mha.nhead, B),
            reshape(present, 1, 1, 1, B)), N_k, N_q, mha.nhead * B)
    end

    return return_attn ? (final_out, reshape(attn, N_k, N_q, mha.nhead, B)) : final_out
end

"""
    CrossAttentionLayer(embed_dim, nhead, ffn_dim; dropout_rate=0.1)

Post-Norm 块：`CrossAttn → Add → LN → FFN(relu) → Add → LN`。
自注意力就是 `layer(x, x, pos, pos)`。
"""
struct CrossAttentionLayer{A,N1,L1,L2,N2}
    attn::A
    norm1::N1
    ffn_linear1::L1
    ffn_linear2::L2
    ffn_drop::Dropout
    norm2::N2
end
Flux.@layer CrossAttentionLayer

CrossAttentionLayer(embed_dim::Int, nhead::Int, ffn_dim::Int; dropout_rate::Real = 0.1) =
    CrossAttentionLayer(
        MultiHeadCrossAttention(embed_dim, nhead; dropout_rate = dropout_rate),
        LayerNorm(embed_dim),
        Dense(embed_dim => ffn_dim, relu),
        Dense(ffn_dim => embed_dim),
        Dropout(Float32(dropout_rate)),
        LayerNorm(embed_dim),
    )

function (l::CrossAttentionLayer)(
    tgt::AbstractArray,
    src::AbstractArray,
    tgt_pos = nothing,
    src_pos = nothing;
    key_valid = nothing,
)
    x = l.norm1(tgt .+ l.attn(tgt, src, tgt_pos, src_pos; key_valid = key_valid))
    ffn_out = l.ffn_drop(l.ffn_linear2(l.ffn_drop(l.ffn_linear1(x))))
    return l.norm2(x .+ ffn_out)
end

"`CrossAttentionLayer` 作自注意力使用。"
self_attention(l::CrossAttentionLayer, x::AbstractArray, pos = nothing) = l(x, x, pos, pos)

"""
    FFN(dim, hidden_dim=1024, dropout_rate=0.1)

`Dense(relu) → Dropout → Dense → Dropout`，用于 `TemporalTransformer`。
"""
struct FFN{C}
    net::C
end
Flux.@layer FFN

FFN(dim::Int, hidden_dim::Int = 1024, dropout_rate::Real = 0.1) = FFN(
    Chain(
        Dense(dim => hidden_dim, relu),
        Dropout(Float32(dropout_rate)),
        Dense(hidden_dim => dim),
        Dropout(Float32(dropout_rate)),
    ),
)

(m::FFN)(x::AbstractArray) = m.net(x)

"""
    SeqBatchNorm(channels)

`[C, L, B]` 上的 BatchNorm。Flux 的 `BatchNorm` 处理 3D 输入时把第 2 轴当通道，
所以这里内部做一次 `permutedims` 再转回来。

`Flux.@layer` 不会把 `testmode!` 传进包在里面的 `BatchNorm`，所以显式补一个方法
—— 否则推理时仍会用当前 batch 的统计量。
"""
struct SeqBatchNorm{B}
    bn::B
end
Flux.@layer SeqBatchNorm

SeqBatchNorm(channels::Int) = SeqBatchNorm(BatchNorm(channels))

(m::SeqBatchNorm)(x::AbstractArray{T,3}) where {T} =
    permutedims(m.bn(permutedims(x, (2, 1, 3))), (2, 1, 3))

Flux.testmode!(m::SeqBatchNorm, mode = true) = (Flux.testmode!(m.bn, mode); m)

# ═══════════════════════════════════════════════════════════════════════════
# 4. Stage 1: KVGenerator —— 多相机特征 → Camera KV
# ═══════════════════════════════════════════════════════════════════════════

"""
    KVGenerator(; in_channels=512, out_channels=256, num_cameras=8, feat_size=nothing)

把 `[W, H, in_channels, N_cam, B]` 的多相机特征降维并铺成 KV 序列
`[out_channels, W*H*N_cam, B]`，token 顺序为 **w 最快 → h → 相机**。

* 用 1×1 Conv 做投影，把 `N_cam` 折进 batch 轴一次算完（fold/unfold）；
* 叠加 2D Sin-Cos 空间编码与相机序号 Embedding。

`feat_size = (W, H)` 时在构造期预算位置编码并随模型一起迁移设备，省掉每次
前向的重复构造；不给则每次前向现算（同样正确，只是多一次分配）。

**修复**：原实现直接 `reshape(cam_feat_with_pe, out_channels, N*H*W, B)`。列优先
下这是重解释而非换轴，每个 token 变成了「同一通道的 out_channels 个连续空间
采样」而不是「一个像素的通道向量」，元素总数恰好相等所以不会报错。位置编码和
相机编码被同一个映射打散，下游注意力实际是在拿空间坐标当特征通道。
"""
struct KVGenerator{C,E,P}
    feat_mlp::C
    cam_embed::E
    in_channels::Int
    out_channels::Int
    num_cameras::Int
    pos_cache::P              # Nothing 或 [W, H, out_channels]；非训练参数
end
Flux.@layer KVGenerator
Flux.trainable(m::KVGenerator) = (; feat_mlp = m.feat_mlp, cam_embed = m.cam_embed)

function KVGenerator(;
    in_channels::Int = 512,
    out_channels::Int = 256,
    num_cameras::Int = 8,
    feat_size::Union{Nothing,Tuple{Int,Int}} = nothing,
)
    feat_mlp = Chain(
        Conv((1, 1), in_channels => out_channels, relu),
        Conv((1, 1), out_channels => out_channels),
    )
    cam_embed = Embedding(num_cameras => out_channels)
    pos_cache =
        feat_size === nothing ? nothing :
        generate_2d_sincos_pos_embed(feat_size[1], feat_size[2], out_channels)
    return KVGenerator(feat_mlp, cam_embed, in_channels, out_channels, num_cameras, pos_cache)
end

function (m::KVGenerator)(cam_feat::AbstractArray{T,5}) where {T}
    W, H, C, N, B = size(cam_feat)
    C == m.in_channels ||
        throw(DimensionMismatch("相机特征通道数 $C ≠ in_channels = $(m.in_channels)"))
    N == m.num_cameras || throw(DimensionMismatch("相机路数 $N ≠ num_cameras = $(m.num_cameras)"))

    # 1. 把相机轴折进 batch 轴，一次 Conv 处理全部视角
    feat_proj = m.feat_mlp(reshape(cam_feat, W, H, C, N * B))
    feat_proj = reshape(feat_proj, W, H, m.out_channels, N, B)

    # 2. 空间位置编码 [W, H, out_channels]
    pos_host =
        m.pos_cache === nothing ? generate_2d_sincos_pos_embed(W, H, m.out_channels) : m.pos_cache
    size(pos_host)[1:2] == (W, H) ||
        throw(DimensionMismatch("pos_cache 尺寸 $(size(pos_host)[1:2]) 与输入特征图 ($W, $H) 不符"))
    pos_2d = reshape(_like(cam_feat, pos_host), W, H, m.out_channels, 1, 1)

    # 3. 相机序号编码 [1, 1, out_channels, N, 1]
    cam_emb = reshape(m.cam_embed(1:N), 1, 1, m.out_channels, N, 1)

    # 4. 融合
    cam_feat_with_pe = feat_proj .+ (pos_2d .+ cam_emb)

    # 5. 先把通道轴换到最前，再铺平 —— reshape 单独用不能换轴
    return reshape(permutedims(cam_feat_with_pe, (3, 1, 2, 4, 5)), m.out_channels, W * H * N, B)
end

# ═══════════════════════════════════════════════════════════════════════════
# 5. Stage 2: BEV Query 生成
# ═══════════════════════════════════════════════════════════════════════════

"""
    BEVQueryGenerator(g::BEVGeometry, query_dim; rng=Random.default_rng(), scale=0.02f0)

纯可学习的 BEV Query：`grid_embed + [col_embed; row_embed]` 的笛卡尔拼接，
调用 `(m)(batch_size)` 得到 `[query_dim, bev_h*bev_w, B]`。

**修复**：
* 原实现按 h-fastest 展平（`[d, bev_h, bev_w]`），与下游 `TemporalKVGenerator`
  和 heatmap 的 w-fastest 解释相反。这里统一为 w-fastest。
* 原实现把字段标成具体的 `Matrix{Float32}`，`Flux.gpu` / `Flux.f64` 用 fmap 搬完
  之后重建 struct 时会被内构造函数 `convert` 回 host Float32 —— 迁移静默失效，
  前向会在 host/device 混算处炸掉。这里改成参数化字段。
* 构造期的 `randn` 接受 `rng`，可复现。
"""
struct BEVQueryGenerator{M<:AbstractMatrix}
    bev_h::Int
    bev_w::Int
    query_dim::Int
    grid_embed::M
    row_embed::M
    col_embed::M
end
Flux.@layer BEVQueryGenerator

function BEVQueryGenerator(
    bev_h::Int,
    bev_w::Int,
    query_dim::Int;
    rng::AbstractRNG = Random.default_rng(),
    scale::Real = 0.02f0,
)
    iseven(query_dim) || throw(ArgumentError("query_dim 必须是偶数，收到 $query_dim"))
    s = Float32(scale)
    return BEVQueryGenerator(
        bev_h,
        bev_w,
        query_dim,
        randn(rng, Float32, query_dim, bev_h * bev_w) .* s,
        randn(rng, Float32, query_dim ÷ 2, bev_h) .* s,
        randn(rng, Float32, query_dim ÷ 2, bev_w) .* s,
    )
end

BEVQueryGenerator(g::BEVGeometry, query_dim::Int; kwargs...) =
    BEVQueryGenerator(g.bev_h, g.bev_w, query_dim; kwargs...)

function (m::BEVQueryGenerator)(batch_size::Int)
    h, w, d = m.bev_h, m.bev_w, m.query_dim
    dh = d ÷ 2
    # w-fastest：网格按 [dh, bev_w, bev_h] 组织，展平后 s = i_w + (i_h-1)*bev_w
    row_grid = repeat(reshape(m.row_embed, dh, 1, h), 1, w, 1)
    col_grid = repeat(reshape(m.col_embed, dh, w, 1), 1, 1, h)
    cr_flat = reshape(vcat(col_grid, row_grid), d, w * h)
    return repeat(m.grid_embed .+ cr_flat, 1, 1, batch_size)
end

"""
    ContentDrivenQueryGenerator(in_channels, g::BEVGeometry; query_dim=256)

内容驱动的 BEV Query：用 `cam_content_query_weights` 把 Camera KV 聚合到每个
BEV 栅格，过 MLP 投影后叠加固定的度量位置编码 `generate_2d_pe`。

调用 `(m)(cam_feature, weights)`，其中 `cam_feature` 为 `[C_in, N_cam·H·W, B]`、
`weights` 为 `[N_cam·H·W, bev_h*bev_w, B]`，返回 `[query_dim, bev_h*bev_w, B]`。

MLP 里含 `BatchNorm`，所以推理前必须 `Flux.testmode!(model)`。
3D→2D 的展平是为了让 `Dense`/`BatchNorm` 把第 1 轴正确识别为通道轴。

**修复**：位置编码改由 `BEVGeometry` 派生，调用方不能再单独传 `meter_per_pixel`
—— 原来 v1/v2 传的分辨率与它们自己时序模块的轴向相反。
"""
struct ContentDrivenQueryGenerator{C,P}
    mlp::C
    geom::BEVGeometry
    query_dim::Int
    bev_2d_pe::P
end
Flux.@layer ContentDrivenQueryGenerator
Flux.trainable(m::ContentDrivenQueryGenerator) = (; mlp = m.mlp)

function ContentDrivenQueryGenerator(in_channels::Int, g::BEVGeometry; query_dim::Int = 256)
    mlp = Chain(
        Dense(in_channels => query_dim),
        BatchNorm(query_dim, relu),
        Dense(query_dim => query_dim),
        BatchNorm(query_dim, relu),
    )
    return ContentDrivenQueryGenerator(mlp, g, query_dim, generate_2d_pe(g, query_dim))
end

function (m::ContentDrivenQueryGenerator)(
    cam_feature::AbstractArray,
    cam_content_query_weights::AbstractArray,
)
    size(cam_content_query_weights, 2) == ngrid(m.geom) || throw(
        DimensionMismatch(
            "权重第 2 轴 $(size(cam_content_query_weights, 2)) ≠ bev_h*bev_w = $(ngrid(m.geom))",
        ),
    )

    query_content = batched_mul(cam_feature, cam_content_query_weights)
    C_in, seq_len, B = size(query_content)
    transformed = m.mlp(reshape(query_content, C_in, seq_len * B))
    return reshape(transformed, m.query_dim, seq_len, B) .+ _like(cam_feature, m.bev_2d_pe)
end

# ═══════════════════════════════════════════════════════════════════════════
# 6. Stage 3: SpatialTransformer (1-3-3)
# ═══════════════════════════════════════════════════════════════════════════

"""
    SpatialTransformer(; embed_dim=256, nhead=4, ffn_dim=1024,
                         num_layers_0=1, num_layers_1=3, num_layers_2=3)

视角转换主干：`self×1 → cross → self×3 → cross → self×3`。
Cross-Attention 让 BEV Query 从相机 KV 里取视觉证据，Self-Attention 在 BEV
平面上做全局空间推理，交替进行实现由局部线索到全局推理的逐级精化。

`(model)(bev_query, cam_kv, bev_pos=nothing, cam_pos=nothing)`。
Stage 1/2 已经把位置信息烘进 `cam_kv` 和 query，所以位置参数默认为空。
"""
struct SpatialTransformer{E0,D1,E1,D2,E2}
    encoder_0::E0
    decoder_1::D1
    encoder_1::E1
    decoder_2::D2
    encoder_2::E2
end
Flux.@layer SpatialTransformer

_self_attn_stack(n::Int, embed_dim::Int, nhead::Int, ffn_dim::Int) =
    Chain([CrossAttentionLayer(embed_dim, nhead, ffn_dim) for _ = 1:n]...)

function SpatialTransformer(;
    embed_dim::Int = 256,
    nhead::Int = 4,
    ffn_dim::Int = 1024,
    num_layers_0::Int = 1,
    num_layers_1::Int = 3,
    num_layers_2::Int = 3,
)
    return SpatialTransformer(
        _self_attn_stack(num_layers_0, embed_dim, nhead, ffn_dim),
        CrossAttentionLayer(embed_dim, nhead, ffn_dim),
        _self_attn_stack(num_layers_1, embed_dim, nhead, ffn_dim),
        CrossAttentionLayer(embed_dim, nhead, ffn_dim),
        _self_attn_stack(num_layers_2, embed_dim, nhead, ffn_dim),
    )
end

_run_self(chain, x, pos) = foldl((v, layer) -> layer(v, v, pos, pos), chain.layers; init = x)

function (m::SpatialTransformer)(
    bev_query::AbstractArray,
    cam_kv::AbstractArray,
    bev_pos = nothing,
    cam_pos = nothing,
)
    out = _run_self(m.encoder_0, bev_query, bev_pos)
    out = _run_self(m.encoder_1, m.decoder_1(out, cam_kv, bev_pos, cam_pos), bev_pos)
    return _run_self(m.encoder_2, m.decoder_2(out, cam_kv, bev_pos, cam_pos), bev_pos)
end

# ═══════════════════════════════════════════════════════════════════════════
# 7. Stage 4: TemporalKVGenerator —— 时空位置编码
# ═══════════════════════════════════════════════════════════════════════════

"""
    TemporalKVGenerator(g::BEVGeometry; embed_dim=256, timestamp_scale=1f-6,
                        kernels=(-1f0, -2f0, -4f0))

把多帧 BEV 特征 `[C, bev_h*bev_w, T, B]` 连同自车位姿 `[4, 4, T, B]` 和时间戳
`[T, B]` 编成时序 KV `[C, bev_h*bev_w*T, B]`（grid 最快、T 最慢）。

16 维时空编码 = 空间 10 维 + 时间 6 维：
* 空间：每个 BEV 栅格 4 个角点经各帧自车位姿变换后的 `(x, y)` 共 8 维，
  再加该帧自车位置 2 维；
* 时间：3 个感受野 `(-1, -2, -4)` 秒，每个给出截断线性与有界指数两种编码。

16 维经 `mlp_3blocks` 升到 `embed_dim` 与 BEV 特征残差相加，再过 `mlp_2blocks`。

**修复**：
* 时间编码的堆叠方式（见 [`temporal_position_encoding`]）—— 原实现下当前帧
  编码不出全 0，只有 `T == 1` 时才正确；
* `embed_dim` 由写死的 256 改为可配置，并在入口校验；
* 角点网格搬到输入所在设备，`gpu(model)` 后不再 host/device 混算；
* `xbound`/`ybound` 的步长由 [`BEVGeometry`] 派生，不再由调用方传入
  —— v1/v2 传的 `(x跨度/bev_w, y跨度/bev_h)` 与本层的轴向恰好相反。
"""
struct TemporalKVGenerator{M1,M2}
    mlp_3blocks::M1
    mlp_2blocks::M2
    embed_dim::Int
    geom::BEVGeometry
    timestamp_scale::Float32
    kernels::NTuple{3,Float32}
end
Flux.@layer TemporalKVGenerator
Flux.trainable(m::TemporalKVGenerator) =
    (; mlp_3blocks = m.mlp_3blocks, mlp_2blocks = m.mlp_2blocks)

function TemporalKVGenerator(
    g::BEVGeometry;
    embed_dim::Int = 256,
    timestamp_scale::Real = 1.0f-6,
    kernels::NTuple{3,Real} = (-1.0f0, -2.0f0, -4.0f0),
)
    all(k -> k != 0, kernels) || throw(ArgumentError("时间感受野不能为 0"))
    mlp_3blocks = Chain(
        Dense(16 => embed_dim, relu),
        Dense(embed_dim => embed_dim, relu),
        Dense(embed_dim => embed_dim, relu),
    )
    mlp_2blocks = Chain(Dense(embed_dim => embed_dim, relu), Dense(embed_dim => embed_dim, relu))
    return TemporalKVGenerator(
        mlp_3blocks,
        mlp_2blocks,
        embed_dim,
        g,
        Float32(timestamp_scale),
        Float32.(kernels),
    )
end

"BEV 栅格角点的齐次坐标 `[4, (bev_w+1)*(bev_h+1)]`，自上界向下数。"
function _corner_grid(g::BEVGeometry)
    H, W = g.bev_h, g.bev_w
    mpp = meter_per_pixel(g)
    xs = g.xbound[2] .- Float32.(0:H) .* mpp[1]          # 沿 bev_h，长度 H+1
    ys = g.ybound[2] .- Float32.(0:W) .* mpp[2]          # 沿 bev_w，长度 W+1
    gx = reshape(repeat(reshape(xs, 1, H + 1), W + 1, 1), 1, :)
    gy = reshape(repeat(reshape(ys, W + 1, 1), 1, H + 1), 1, :)
    n = (W + 1) * (H + 1)
    return vcat(gx, gy, zeros(Float32, 1, n), ones(Float32, 1, n))
end

"Validate frame availability; the final/current observation must be available."
function _validated_frame_mask(ref, frame_valid, T::Int, B::Int)
    T > 0 && B > 0 || throw(ArgumentError("frames and batch must be nonempty"))
    valid = if frame_valid === nothing
        Flux.ChainRulesCore.ignore_derivatives() do
            _like(ref, fill(true, T, B))
        end
    else
        frame_valid isa AbstractArray || throw(ArgumentError("frame_valid must be an array"))
        size(frame_valid) == (T, B) ||
            throw(DimensionMismatch("frame_valid must have shape ($T, $B)"))
        all(v -> v == 0 || v == 1, frame_valid) ||
            throw(ArgumentError("frame_valid must contain only 0/1 or Bool"))
        frame_valid .> 0
    end
    all(valid[T:T, :]) || throw(ArgumentError("the current/final frame must be valid"))
    return valid
end

function _validate_frame_times(timestamp, valid)
    size(timestamp) == size(valid) || throw(DimensionMismatch("timestamp and frame_valid shapes differ"))
    all(isfinite, ifelse.(valid, timestamp, zero(eltype(timestamp)))) ||
        throw(ArgumentError("valid frame timestamps must be finite"))
    T = size(valid, 1)
    # Only compare real observations. Missing padded timestamps may be NaN.
    for earlier in 1:(T-1), later in (earlier+1):T
        pair = valid[earlier:earlier, :] .& valid[later:later, :]
        any(pair .& (timestamp[earlier:earlier, :] .>= timestamp[later:later, :])) &&
            throw(ArgumentError("valid timestamps must increase strictly toward the current frame"))
    end
    return nothing
end

function (m::TemporalKVGenerator)(
    bev_feat::AbstractArray,
    egopose::AbstractArray,
    timestamp::AbstractArray;
    frame_valid = nothing,
)
    C, N, T, B = size(bev_feat)
    g = m.geom
    H, W = g.bev_h, g.bev_w
    C == m.embed_dim || throw(DimensionMismatch("BEV 特征通道数 $C ≠ embed_dim = $(m.embed_dim)"))
    N == W * H || throw(DimensionMismatch("BEV 序列长度 $N ≠ bev_h*bev_w = $(W * H)"))
    size(egopose)[1:2] == (4, 4) ||
        throw(DimensionMismatch("egopose 前两轴必须是 4×4，收到 $(size(egopose)[1:2])"))
    size(egopose, 3) == T && size(egopose, 4) == B ||
        throw(DimensionMismatch("egopose 的 (T, B) = $(size(egopose)[3:4]) 与 BEV 特征不符"))
    size(timestamp) == (T, B) ||
        throw(DimensionMismatch("timestamp 尺寸 $(size(timestamp)) ≠ ($T, $B)"))
    valid = _validated_frame_mask(bev_feat, frame_valid, T, B)
    _validate_frame_times(timestamp, valid)
    safe_bev = _finite_valid_values(bev_feat, reshape(valid, 1, 1, T, B), "BEV history")
    safe_pose = _finite_valid_values(egopose, reshape(valid, 1, 1, T, B), "ego pose")

    # ── 空间编码：角点经各帧位姿变换 ──
    grid = _like(bev_feat, _corner_grid(g))                       # [4, (W+1)(H+1)]
    pose = reshape(safe_pose, 4, 4, T * B)
    xyzw = batched_mul(pose, repeat(reshape(grid, 4, :, 1), 1, 1, T * B))
    xy = reshape(xyzw[1:2, :, :], 2, W + 1, H + 1, T, B)

    corners = cat(
        xy[:, 1:W, 1:H, :, :],          # top-left
        xy[:, 2:(W+1), 1:H, :, :],    # top-right
        xy[:, 1:W, 2:(H+1), :, :],    # bottom-left
        xy[:, 2:(W+1), 2:(H+1), :, :],  # bottom-right
        dims = 1,
    )                                                              # [8, W, H, T, B]
    ego_xy = repeat(reshape(safe_pose[1:2, 4, :, :], 2, 1, 1, T, B), 1, W, H, 1, 1)
    spatial_enc = cat(corners, ego_xy, dims = 1)                   # [10, W, H, T, B]

    # ── 时间编码：相对当前帧的时间差 ──
    safe_time = ifelse.(valid, timestamp, timestamp[T:T, :])
    time_sec = safe_time .* m.timestamp_scale
    delta_t = time_sec .- time_sec[T:T, :]
    time_enc = temporal_position_encoding(delta_t, m.kernels)      # [6, T, B]
    time_enc = repeat(reshape(time_enc, 6, 1, 1, T, B), 1, W, H, 1, 1)

    # ── 融合并做残差 ──
    pe = m.mlp_3blocks(reshape(cat(spatial_enc, time_enc, dims = 1), 16, :))
    feat = reshape(safe_bev, m.embed_dim, W, H, T, B) .+ reshape(pe, m.embed_dim, W, H, T, B)
    out = m.mlp_2blocks(reshape(feat, m.embed_dim, :))
    out = reshape(out, m.embed_dim, W * H, T, B)
    return reshape(_masked_tokens(out, reshape(valid, 1, 1, T, B)), m.embed_dim, W * H * T, B)
end

# ═══════════════════════════════════════════════════════════════════════════
# 8. Stage 5: TemporalTransformer (0-3-3)
# ═══════════════════════════════════════════════════════════════════════════

"""
    TemporalTransformer(dim=256, num_heads=4, num_self_layers=3;
                        grid_size=640, num_branches=1, ffn_hidden=1024, dropout=0.1)

两阶段「粗到精」时序融合：当前帧作 Query，历史帧展平成 Memory，做
`cross → FFN → self×n`，再用阶段 1 的输出对同一份 Memory 做第二轮查阅。

输入 `[C, grid_size*num_branches*T, B]`，布局要求 **grid 最快、branch 次之、
T 最慢**；输出 `[C, grid_size*num_branches, B]`（当前帧）。

**修复**：
* 原 `temporal_transformer.jl` 把每帧 token 数写死成 `N = 640`，改成
  构造参数（三个聚合文件已经这么做了，只有独立文件没跟上）；
* 所有版本都缺长度校验：`total_len ÷ N` 的整除截断会静默按错误的 `T` 切分，
  而 `T == 1` 会喂给 cross-attention 一个零长度 Memory。这里两者都显式报错；
* `num_branches` 让多路 BEV 在每个时间步内部交错，取代调用方把
  `grid_size` 乘 3 传进来的写法（那样会把 branch 当成时间）。
"""
struct TemporalTransformer{CA1,SA1,F1,N1,CA2,SA2,F2,N2}
    dim::Int
    num_heads::Int
    grid_size::Int
    num_branches::Int
    cross_attn_1::CA1
    self_attn_1::SA1
    ffn_1::F1
    norm_1::N1
    cross_attn_2::CA2
    self_attn_2::SA2
    ffn_2::F2
    norm_2::N2
end
Flux.@layer TemporalTransformer

function TemporalTransformer(
    dim::Int = 256,
    num_heads::Int = 4,
    num_self_layers::Int = 3;
    grid_size::Int = 640,
    num_branches::Int = 1,
    ffn_hidden::Int = 1024,
    dropout::Real = 0.1,
)
    grid_size > 0 || throw(ArgumentError("grid_size 必须为正，收到 $grid_size"))
    num_branches > 0 || throw(ArgumentError("num_branches 必须为正，收到 $num_branches"))
    mha() = Flux.MultiHeadAttention(dim; nheads = num_heads)
    return TemporalTransformer(
        dim,
        num_heads,
        grid_size,
        num_branches,
        mha(),
        [mha() for _ = 1:num_self_layers],
        [FFN(dim, ffn_hidden, dropout) for _ = 1:(num_self_layers+1)],
        [SeqBatchNorm(dim) for _ = 1:(num_self_layers*2+2)],
        mha(),
        [mha() for _ = 1:num_self_layers],
        [FFN(dim, ffn_hidden, dropout) for _ = 1:(num_self_layers+1)],
        [SeqBatchNorm(dim) for _ = 1:(num_self_layers*2+2)],
    )
end

"每帧的 token 数（全部分支合计）。"
frame_tokens(m::TemporalTransformer) = m.grid_size * m.num_branches

function _temporal_stage(query, memory, cross, selfs, ffns, norms; memory_mask = nothing)
    x = norms[1](query .+ first(cross(query, memory, memory; mask = memory_mask)))
    x = norms[2](x .+ ffns[1](x))
    idx = 3
    for i in eachindex(selfs)
        x = norms[idx](x .+ first(selfs[i](x, x, x)))
        idx += 1
        x = norms[idx](x .+ ffns[i+1](x))
        idx += 1
    end
    return x
end

function (m::TemporalTransformer)(key_value::AbstractArray; frame_valid = nothing)
    C, total_len, B = size(key_value)
    C == m.dim || throw(DimensionMismatch("输入通道数 $C ≠ dim = $(m.dim)"))
    N = frame_tokens(m)
    total_len % N == 0 || throw(
        DimensionMismatch(
            "序列长度 $total_len 不是每帧 token 数 $N (grid_size=$(m.grid_size) × " *
            "num_branches=$(m.num_branches)) 的整数倍",
        ),
    )
    T = total_len ÷ N
    T >= 2 || throw(DimensionMismatch("需要至少 2 帧才能构造历史 Memory，实际 T = $T"))

    valid = _validated_frame_mask(key_value, frame_valid, T, B)
    kv = _finite_valid_values(reshape(key_value, C, N, T, B),
        reshape(valid, 1, 1, T, B), "temporal tokens")
    query = kv[:, :, end, :]
    memory = reshape(kv[:, :, 1:(end-1), :], C, N * (T - 1), B)
    history_valid = repeat(reshape(valid[1:(T-1), :], 1, T - 1, B), N, 1, 1)
    history_valid = reshape(history_valid, 1, N * (T - 1), B)
    # Missing all history is an explicit current-only fallback, not softmax(-Inf).
    have_history = any(history_valid; dims = 2)
    if !all(have_history)
        memory = cat(memory, query; dims = 2)
        fallback_valid = repeat(.!have_history, 1, N, 1)
        history_valid = cat(history_valid, fallback_valid; dims = 2)
    end
    memory_mask = key_padding_mask(history_valid)

    out_1 = _temporal_stage(query, memory, m.cross_attn_1, m.self_attn_1, m.ffn_1, m.norm_1;
        memory_mask = memory_mask)
    return _temporal_stage(out_1, memory, m.cross_attn_2, m.self_attn_2, m.ffn_2, m.norm_2;
        memory_mask = memory_mask)
end

# ═══════════════════════════════════════════════════════════════════════════
# 9. Stage 6: Heatmap / SD Map 融合
# ═══════════════════════════════════════════════════════════════════════════

"""
    bev_to_tokens(x) -> [C, W*H, B]

把图像排布的 BEV 特征 `[W, H, C, B]` 转成 token 序列。已经是 `[C, N, B]` 的
三维输入原样返回。

**修复**：原实现直接 `reshape(bev_feat, C, W*H, B)`。列优先下第 1 轴会被 W/H
填满而不是通道轴，元素数恰好相等所以静默通过，下游 LayerNorm 与 K/V 投影
实际吃到的是通道与栅格混在一起的向量。
"""
bev_to_tokens(x::AbstractArray{T,4}) where {T} =
    reshape(permutedims(x, (3, 1, 2, 4)), size(x, 3), size(x, 1) * size(x, 2), size(x, 4))
bev_to_tokens(x::AbstractArray{T,3}) where {T} = x

"""
    FusionBlock(dim; heads=8, ffn_dim=1024)

Pre-Norm 融合块：`LN → CrossAttn → Add → LN → SelfAttn → Add → LN → FFN → Add`。
Pre-Norm 训练更稳、无需 warmup，代价是最终性能上限略低于 Post-Norm。
"""
struct FusionBlock{A1,N1,N2,A2,N3,F,N4}
    cross_attn::A1
    ln_q1::N1
    ln_kv1::N2
    self_attn::A2
    ln_q2::N3
    ffn::F
    ln_ffn::N4
end
Flux.@layer FusionBlock

FusionBlock(dim::Int; heads::Int = 8, ffn_dim::Int = 1024) = FusionBlock(
    Flux.MultiHeadAttention(dim; nheads = heads),
    LayerNorm(dim),
    LayerNorm(dim),
    Flux.MultiHeadAttention(dim; nheads = heads),
    LayerNorm(dim),
    Chain(Dense(dim => ffn_dim, relu), Dense(ffn_dim => dim)),
    LayerNorm(dim),
)

function (m::FusionBlock)(target::AbstractArray, memory::AbstractArray; mask = nothing)
    kv = m.ln_kv1(memory)
    target = target .+ first(m.cross_attn(m.ln_q1(target), kv, kv))
    q2 = m.ln_q2(target)
    target = target .+ first(m.self_attn(q2, q2, q2; mask = mask))
    return target .+ m.ffn(m.ln_ffn(target))
end

"`num_layers` 个 [`FusionBlock`] 串联。"
struct HeatmapTransformer{B}
    blocks::B
end
Flux.@layer HeatmapTransformer

HeatmapTransformer(dim::Int, num_layers::Int; kwargs...) =
    HeatmapTransformer([FusionBlock(dim; kwargs...) for _ = 1:num_layers])

function (m::HeatmapTransformer)(target::AbstractArray, memory::AbstractArray; mask = nothing)
    out = target
    for block in m.blocks
        out = block(out, memory; mask = mask)
    end
    return out
end

"""
    BEVHeatmapFusionModule(g::BEVGeometry; dim=256, transformer_layers=2)

把可学习 BEV Query 与 SD Map 特征在序列轴拼成统一的 target，一起对 BEV Memory
做交叉注意力；Self-Attention 阶段两者互相交互（导航信息 ↔ 感知信息），最后只取
前 `bev_h*bev_w` 个位置输出 —— SD Map 的信息此时已经传递给 BEV Query。

`(m)(bev_feat, sdmap_feat; mask=nothing)`，`bev_feat` 可以是 `[C, N, B]` 序列
或 `[W, H, C, B]` 图像排布，返回 `[dim, bev_h*bev_w, B]`。
"""
struct BEVHeatmapFusionModule{Q,T}
    query_generator::Q
    transformer::T
    num_queries::Int
end
Flux.@layer BEVHeatmapFusionModule

function BEVHeatmapFusionModule(
    g::BEVGeometry;
    dim::Int = 256,
    transformer_layers::Int = 2,
    heads::Int = 8,
    rng::AbstractRNG = Random.default_rng(),
)
    return BEVHeatmapFusionModule(
        BEVQueryGenerator(g, dim; rng = rng),
        HeatmapTransformer(dim, transformer_layers; heads = heads),
        ngrid(g),
    )
end

function (m::BEVHeatmapFusionModule)(
    bev_feat::AbstractArray,
    sdmap_feat::AbstractArray;
    mask = nothing,
)
    memory = bev_to_tokens(bev_feat)
    B = size(memory, 3)
    size(sdmap_feat, 3) == B ||
        throw(DimensionMismatch("sdmap 的 batch $(size(sdmap_feat, 3)) 与 BEV 的 batch $B 不符"))
    target = cat(m.query_generator(B), sdmap_feat, dims = 2)
    return m.transformer(target, memory; mask = mask)[:, 1:m.num_queries, :]
end

# ═══════════════════════════════════════════════════════════════════════════
# 10. Stage 7: 多模态轨迹 Query
# ═══════════════════════════════════════════════════════════════════════════

"""
    QueryGenerator(num_queries, hidden_dim)

可学习 query 库：`Embedding` 取出 `num_queries` 个向量再过 MLP。
`(m)()` 返回 `[hidden_dim, num_queries]`，`(m)(B)` 再复制出 batch 轴。

索引存成 `Vector{Int}` 字段，随 `gpu(model)` 一起迁移；原实现用 `1:num_queries`
这个 host 上的 `UnitRange`，在 GPU 上会触发标量索引。
"""
struct QueryGenerator{E,M,I}
    embed::E
    mlp::M
    num_queries::Int
    idx::I
end
Flux.@layer QueryGenerator
Flux.trainable(m::QueryGenerator) = (; embed = m.embed, mlp = m.mlp)

QueryGenerator(num_queries::Int, hidden_dim::Int) = QueryGenerator(
    Embedding(num_queries => hidden_dim),
    Chain(Dense(hidden_dim => hidden_dim, relu), Dense(hidden_dim => hidden_dim)),
    num_queries,
    collect(1:num_queries),
)

(m::QueryGenerator)() = m.mlp(m.embed(m.idx))
(m::QueryGenerator)(batch_size::Int) = repeat(m(), 1, 1, batch_size)

"""
    CartesianFusion(hidden_dim)

RefPath Query 与 DLP Query 的笛卡尔积融合。`(m)(ref_q, dlp_q)` 输入
`[D, n_ref, B]` 与 `[D, n_dlp, B]`，输出 `[D, n_ref*n_dlp, B]`；
第 `j` 列对应 `(i_ref, i_dlp)`，其中 `j = (i_ref - 1) * n_dlp + i_dlp`。

设计动机：每条参考路径 × 每种驾驶行为穷举所有驾驶模式组合，从源头保证多模态
预测的多样性，避免模式坍缩。
"""
struct CartesianFusion{D}
    reduce_dim::D
end
Flux.@layer CartesianFusion

CartesianFusion(hidden_dim::Int) = CartesianFusion(Dense(hidden_dim * 2 => hidden_dim))

function (m::CartesianFusion)(ref_q::AbstractArray, dlp_q::AbstractArray)
    dim, n_ref, B = size(ref_q)
    size(dlp_q, 1) == dim ||
        throw(DimensionMismatch("ref/dlp 特征维不一致：$(dim) vs $(size(dlp_q, 1))"))
    size(dlp_q, 3) == B || throw(DimensionMismatch("ref/dlp batch 不一致：$B vs $(size(dlp_q, 3))"))
    n_dlp = size(dlp_q, 2)

    ref_flat =
        reshape(repeat(reshape(ref_q, dim, 1, n_ref, B), 1, n_dlp, 1, 1), dim, n_ref * n_dlp, B)
    dlp_flat =
        reshape(repeat(reshape(dlp_q, dim, n_dlp, 1, B), 1, 1, n_ref, 1), dim, n_ref * n_dlp, B)
    return m.reduce_dim(vcat(ref_flat, dlp_flat))
end

"""
    MultimodalTrajectoryModel(; hidden_dim=256, num_ref=10, num_dlp=6, num_heads=8)

`(m)(feat)` 输入场景特征 `[hidden_dim, L, B]`，输出
`[hidden_dim, num_ref + num_ref*num_dlp, B]`：前 `num_ref` 列是纯参考路径特征
（用于预测路径置信度），其余是路径 × 行为组合特征（用于多模态轨迹解码）。
"""
struct MultimodalTrajectoryModel{G1,G2,A1,A2,F}
    ref_generator::G1
    dlp_generator::G2
    ref_attention::A1
    dlp_attention::A2
    fusion::F
    num_ref::Int
    num_dlp::Int
end
Flux.@layer MultimodalTrajectoryModel

MultimodalTrajectoryModel(;
    hidden_dim::Int = 256,
    num_ref::Int = 10,
    num_dlp::Int = 6,
    num_heads::Int = 8,
) = MultimodalTrajectoryModel(
    QueryGenerator(num_ref, hidden_dim),
    QueryGenerator(num_dlp, hidden_dim),
    Flux.MultiHeadAttention(hidden_dim; nheads = num_heads),
    Flux.MultiHeadAttention(hidden_dim; nheads = num_heads),
    CartesianFusion(hidden_dim),
    num_ref,
    num_dlp,
)

"模型输出的 query 总数：`num_ref + num_ref*num_dlp`。"
num_outputs(m::MultimodalTrajectoryModel) = m.num_ref + m.num_ref * m.num_dlp

function (m::MultimodalTrajectoryModel)(feat::AbstractArray)
    B = size(feat, 3)
    q_ref = first(m.ref_attention(m.ref_generator(B), feat, feat))
    q_fused = first(m.dlp_attention(m.fusion(q_ref, m.dlp_generator(B)), feat, feat))
    return cat(q_ref, q_fused, dims = 2)
end

# ═══════════════════════════════════════════════════════════════════════════
# 11. 历史轨迹编码
# ═══════════════════════════════════════════════════════════════════════════

"""
    TransformerEncoderLayer(d_model; nheads=8, dim_feedforward=4*d_model)

Post-Norm 自注意力编码层。`(m)(x; mask=nothing)`，`x` 为 `[d_model, N, B]`。

`mask` 是 key padding mask `[1, N, B]`（1 有效、0 padding），会被真正转成
注意力掩码传给 MHA —— 原实现接收了 `mask` 参数却从不使用。
"""
struct TransformerEncoderLayer{A,N1,N2,F}
    mha::A
    norm1::N1
    norm2::N2
    ffn::F
end
Flux.@layer TransformerEncoderLayer

TransformerEncoderLayer(d_model::Int; nheads::Int = 8, dim_feedforward::Int = 4 * d_model) =
    TransformerEncoderLayer(
        Flux.MultiHeadAttention(d_model; nheads = nheads),
        LayerNorm(d_model),
        LayerNorm(d_model),
        Chain(Dense(d_model => dim_feedforward, relu), Dense(dim_feedforward => d_model)),
    )

"""
    key_padding_mask(mask) -> Array{Bool,4}

`[1, N, B]` 的有效位掩码转成 NNlib 注意力掩码 `[N_k, 1, 1, B]`（true 表示可见）。
"""
function key_padding_mask(mask::AbstractArray)
    ndims(mask) == 3 || throw(DimensionMismatch("token mask must have three dimensions"))
    valid = _validated_token_mask(mask, size(mask, 2), size(mask, 3))
    return reshape(permutedims(valid, (2, 1, 3)), size(mask, 2), 1, 1, size(mask, 3))
end

function (m::TransformerEncoderLayer)(x::AbstractArray; mask = nothing)
    if mask === nothing
        x = m.norm1(x .+ first(m.mha(x, x, x)))
        return m.norm2(x .+ m.ffn(x))
    end
    valid = _validated_token_mask(mask, size(x, 2), size(x, 3))
    clean = _finite_valid_values(x, valid, "trajectory tokens")
    visible, _ = _safe_key_visibility(valid)
    attn_mask = key_padding_mask(visible)
    hidden = m.norm1(clean .+ first(m.mha(clean, clean, clean; mask = attn_mask)))
    output = m.norm2(hidden .+ m.ffn(hidden))
    return _masked_tokens(output, valid)
end

"""
    TrajectoryEncoder(; use_v=true, use_theta=true, feat_dim=64, out_dim=256,
                        nheads=8, dim_feedforward=256, dt=0.2f0)

历史轨迹编码，五个阶段：
1. 分别用 MLP 编码位置 `[2]`、速度 `[2]`、航向角 `[1]`，拼成 `d_model` 维；
2. 按最后一个有效下标对齐时间步（缺帧空洞保留真实时间格），并投影相加；
3. Transformer 自注意力捕捉时序依赖（mask 会一路传下去）；
4. Masked mean pooling —— 不同样本 padding 长度不同，直接 `mean` 会算错；
5. MLP 投到 `out_dim`。

`(m)(history, velocity, theta, mask)`，四者均为 `[·, N, B]`，返回 `[out_dim, 1, B]`。

**修复**：原构造函数写的是 `MultiHeadAttention(d_model, nhead=nhead)`，
Flux 0.16 的关键字叫 `nheads`，所以这个层根本无法构造（notebook 里没有任何
调用点，缺陷一直没被发现）。`dt` 与各段维度也从写死改为参数。
"""
struct TrajectoryEncoder{S,V,TH,TP,TR,F}
    spatial_encoder::S
    velocity_encoder::V
    theta_encoder::TH
    temporal_position_encoder::TP
    transformer::TR
    final_encoder::F
    use_v::Bool
    use_theta::Bool
    dt::Float32
    out_dim::Int
end
Flux.@layer TrajectoryEncoder

function TrajectoryEncoder(;
    use_v::Bool = true,
    use_theta::Bool = true,
    feat_dim::Int = 64,
    out_dim::Int = 256,
    nheads::Int = 8,
    dim_feedforward::Int = 256,
    dt::Real = 0.2f0,
)
    mlp(in) = Chain(Dense(in => feat_dim, relu), Dense(feat_dim => feat_dim))
    d_model = feat_dim * (1 + use_v + use_theta)
    return TrajectoryEncoder(
        mlp(2),
        use_v ? mlp(2) : nothing,
        use_theta ? mlp(1) : nothing,
        Dense(1 => d_model),
        TransformerEncoderLayer(d_model; nheads = nheads, dim_feedforward = dim_feedforward),
        Chain(Dense(d_model => out_dim, relu), Dense(out_dim => out_dim)),
        use_v,
        use_theta,
        Float32(dt),
        out_dim,
    )
end

"""
    compute_temporal_positions(mask, dt) -> [1, N, B]

按每个样本最后一个有效下标对齐的连续时间步：该点为 `t = 0`，序列下标每
向前一格减 `dt`（空洞仍占时间格）。无效位置置 0。

原实现用有效点个数从序列开头往回推，只在 padding 位于右侧时才让最后一个有效点
落在 0。历史轨迹通常右对齐、左侧补齐，那种情况下最新一帧会被编成正时间。
"""
function compute_temporal_positions(mask::AbstractArray, dt::Float32)
    _, N, _ = size(mask)
    valid = _validated_token_mask(mask, N, size(mask, 3))
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    indices = Flux.ChainRulesCore.ignore_derivatives() do
        _like(mask, reshape(Float32.(1:N), 1, N, 1))
    end
    last_valid = max.(maximum(indices .* valid; dims = 2), 1.0f0)
    return ifelse.(valid, -dt .* (last_valid .- indices), 0.0f0)
end

function (m::TrajectoryEncoder)(
    history::AbstractArray,
    velocity::AbstractArray,
    theta::AbstractArray,
    mask::AbstractArray,
)
    ndims(history) == 3 && size(history, 1) == 2 ||
        throw(DimensionMismatch("history must have shape [2, N, B]"))
    N, B = size(history, 2), size(history, 3)
    valid = _validated_token_mask(mask, N, B)
    safe_history = _finite_valid_values(history, valid, "history")
    if m.use_v
        size(velocity) == (2, N, B) || throw(DimensionMismatch("velocity must have shape [2, N, B]"))
    end
    if m.use_theta
        size(theta) == (1, N, B) || throw(DimensionMismatch("theta must have shape [1, N, B]"))
    end
    safe_velocity = m.use_v ? _finite_valid_values(velocity, valid, "velocity") : nothing
    safe_theta = m.use_theta ? _finite_valid_values(theta, valid, "theta") : nothing
    spatial_features = if m.use_v && m.use_theta
        cat(m.spatial_encoder(safe_history), m.velocity_encoder(safe_velocity), m.theta_encoder(safe_theta); dims = 1)
    elseif m.use_v
        cat(m.spatial_encoder(safe_history), m.velocity_encoder(safe_velocity); dims = 1)
    elseif m.use_theta
        cat(m.spatial_encoder(safe_history), m.theta_encoder(safe_theta); dims = 1)
    else
        m.spatial_encoder(safe_history)
    end

    t_emb = m.temporal_position_encoder(compute_temporal_positions(valid, m.dt))
    attn_out = m.transformer(spatial_features .+ t_emb; mask = valid)

    sum_features = sum(_masked_tokens(attn_out, valid); dims = 2)
    valid_count = max.(sum(valid; dims = 2), 1)
    output = m.final_encoder(sum_features ./ valid_count)
    # Explicit no-history representation: zero, including final MLP biases.
    return _masked_tokens(output, any(valid; dims = 2))
end

# ═══════════════════════════════════════════════════════════════════════════
# 12. Stage 8: Flow Matching 规划头
# ═══════════════════════════════════════════════════════════════════════════

"""
    LearnableQuery(dim, num_query; init=glorot_uniform, rng=Random.default_rng())

可学习查询向量表，`(lq)(B)` 返回 `[dim, num_query, B]`。
"""
struct LearnableQuery{W<:AbstractMatrix}
    weight::W
end
Flux.@layer LearnableQuery

LearnableQuery(
    dim::Int,
    num_query::Int;
    init = glorot_uniform,
    rng::AbstractRNG = Random.default_rng(),
) = LearnableQuery(init(rng, dim, num_query))

(lq::LearnableQuery)(batch_size::Int) = repeat(lq.weight, 1, 1, batch_size)

"""
    FlowMHA(embed_dim, num_heads)

无 bias、无 dropout 的多头注意力，返回单个数组（Flux 自带的 `MultiHeadAttention`
返回 `(out, scores)` 二元组）。`(mha)(q, k, v; mask=nothing)`。

命名上刻意避开 `MultiHeadAttention` —— Flux 0.16 已导出同名类型，原
`flow_matching.jl` 在顶层重新定义它会与 Flux 冲突。

**修复**：原实现把 `[head_dim, num_heads, Seq, B]` 直接 `reshape` 成
`[head_dim, Seq, B*num_heads]`。列优先下 head 轴在第 2 位，这个 reshape 会把
head 同时散进 token 轴和 batch 轴（新第 2 轴的下标是
`((h-1) + H*(s-1)) mod Seq + 1`，进位溢到 batch）；softmax 于是在
「head × 时间」的混合轴上归一化，出口的 reshape 用同样的错法也不能抵消。
实测 4 头时相对误差 1.1~1.5，只有 `num_heads == 1` 时误差为 0。
"""
struct FlowMHA{Q,K,V,O}
    num_heads::Int
    head_dim::Int
    scale::Float32
    q_proj::Q
    k_proj::K
    v_proj::V
    out_proj::O
end
Flux.@layer FlowMHA

function FlowMHA(embed_dim::Int, num_heads::Int)
    embed_dim % num_heads == 0 ||
        throw(ArgumentError("embed_dim=$embed_dim 必须能被 num_heads=$num_heads 整除"))
    head_dim = embed_dim ÷ num_heads
    dense() = Dense(embed_dim => embed_dim, bias = false)
    return FlowMHA(
        num_heads,
        head_dim,
        Float32(1 / sqrt(head_dim)),
        dense(),
        dense(),
        dense(),
        dense(),
    )
end

function (mha::FlowMHA)(
    query::AbstractArray,
    key::AbstractArray,
    value::AbstractArray;
    mask = nothing,
)
    _, SeqQ, B = size(query)
    SeqK = size(key, 2)

    Q = split_heads(mha.q_proj(query), mha.head_dim, mha.num_heads)
    K = split_heads(mha.k_proj(key), mha.head_dim, mha.num_heads)
    V = split_heads(mha.v_proj(value), mha.head_dim, mha.num_heads)

    scores = batched_mul(batched_adjoint(K), Q) .* mha.scale     # [SeqK, SeqQ, H*B]
    scores = mask === nothing ? scores : scores .+ mask
    attn = softmax(scores, dims = 1)                              # 在 SeqK 轴归一化

    context = merge_heads(batched_mul(V, attn), mha.head_dim, mha.num_heads, SeqQ, B)
    return mha.out_proj(context)
end

"""
    SceneContextEncoder(; hidden_dim=256, bev_queries=640, num_temporal_frames=16,
                          num_sdmap=19, num_heads=4)

多模态场景编码：对每一路输入用可学习 Latent Query 做交叉注意力时序压缩
（16 帧 → 1 个 latent token）。相比 mean pooling，模型可以自行学习哪些时间步更
重要。BEV 一路保留 `bev_queries` 个 token。

`(enc)(batch)` 的 `batch` 需含键 `"agents"`、`"statics"`、`"bev_all"`、
`"traffic_lights"`、`"sdmap"`，返回含 `"ego"`、`"social"`、`"map"`、`"bev"`、
`"tfl"`、`"sdmap"` 的 Dict。

**修复**：原实现建了三个 `Embedding(16 => 96)` 的帧位置编码却从未在前向里用过
（96 维也与 256 维的特征对不上，无法直接相加）。这里换成一个维度正确的
`frame_emb`，并真正加到时序特征上；`num_sdmap` 也从写死的 19 改为参数。
"""
struct SceneContextEncoder{FE,Q,A}
    frame_emb::FE
    ego_query::Q
    social_query::Q
    map_query::Q
    bev_query::Q
    tfl_query::Q
    sdmap_query::Q
    ego_temporal_attn::A
    social_temporal_attn::A
    map_temporal_attn::A
    bev_fusion_attn::A
    tfl_temporal_attn::A
    sdmap_temporal_attn::A
    num_temporal_frames::Int
end
Flux.@layer SceneContextEncoder

function SceneContextEncoder(;
    hidden_dim::Int = 256,
    bev_queries::Int = 640,
    num_temporal_frames::Int = 16,
    num_sdmap::Int = 19,
    num_heads::Int = 4,
    rng::AbstractRNG = Random.default_rng(),
)
    lq(n) = LearnableQuery(hidden_dim, n; rng = rng)
    attn() = FlowMHA(hidden_dim, num_heads)
    return SceneContextEncoder(
        Embedding(num_temporal_frames => hidden_dim),
        lq(1),
        lq(1),
        lq(1),
        lq(bev_queries),
        lq(1),
        lq(num_sdmap),
        attn(),
        attn(),
        attn(),
        attn(),
        attn(),
        attn(),
        num_temporal_frames,
    )
end

"给时序特征 `[C, T_hist, B]` 叠加帧序号编码；帧数不符时原样返回。"
function _add_frame_pe(enc::SceneContextEncoder, x::AbstractArray)
    size(x, 2) == enc.num_temporal_frames || return x
    return x .+ reshape(enc.frame_emb(1:enc.num_temporal_frames), size(x, 1), :, 1)
end

function (enc::SceneContextEncoder)(batch::AbstractDict)
    for k in ("agents", "statics", "bev_all", "traffic_lights", "sdmap")
        haskey(batch, k) || throw(ArgumentError("batch 缺少必需的键 \"$k\""))
    end
    agent_feats = _add_frame_pe(enc, batch["agents"])
    map_feats = _add_frame_pe(enc, batch["statics"])
    tfl_feats = _add_frame_pe(enc, batch["traffic_lights"])
    bev_feats = batch["bev_all"]
    sdmap_feats = batch["sdmap"]
    B = size(agent_feats, 3)

    return Dict(
        "ego" => enc.ego_temporal_attn(enc.ego_query(B), agent_feats, agent_feats),
        "social" => enc.social_temporal_attn(enc.social_query(B), agent_feats, agent_feats),
        "map" => enc.map_temporal_attn(enc.map_query(B), map_feats, map_feats),
        "bev" => enc.bev_fusion_attn(enc.bev_query(B), bev_feats, bev_feats),
        "tfl" => enc.tfl_temporal_attn(enc.tfl_query(B), tfl_feats, tfl_feats),
        "sdmap" => enc.sdmap_temporal_attn(enc.sdmap_query(B), sdmap_feats, sdmap_feats),
    )
end

"Pre-LayerNorm 的 GPT2 风格 Transformer 块。"
struct FlowTransformerBlock{A,N1,F,N2}
    attn::A
    ln1::N1
    ffn::F
    ln2::N2
end
Flux.@layer FlowTransformerBlock

FlowTransformerBlock(dim::Int, num_heads::Int) = FlowTransformerBlock(
    FlowMHA(dim, num_heads),
    LayerNorm(dim),
    Chain(Dense(dim => dim * 4, relu), Dense(dim * 4 => dim)),
    LayerNorm(dim),
)

function (b::FlowTransformerBlock)(x::AbstractArray; mask = nothing)
    xn = b.ln1(x)
    x = x .+ b.attn(xn, xn, xn; mask = mask)
    return x .+ b.ffn(b.ln2(x))
end

"""
    FlowConditionedGPT2(; hidden_dim=256, num_layers=6, max_seq=40, num_heads=4)

Flow Matching 条件化解码器。`(gpt)(traj, t, context)`：

* `traj` `[2, Seq, B]` 当前轨迹点，`t` `[B]` flow 时间 ∈ [0,1]，
  `context` `[hidden_dim, C, B]` 场景条件；
* 轨迹嵌入、时间嵌入（沿序列广播）、位置嵌入三者相加，与 context 在序列轴
  拼接后过 Transformer，最后只取轨迹段预测速度场 `[2, Seq, B]`。
"""
struct FlowConditionedGPT2{I,T,P,BL,L,O}
    in_proj::I
    time_proj::T
    pos_emb::P
    blocks::BL
    ln_f::L
    out_proj::O
    max_seq::Int
end
Flux.@layer FlowConditionedGPT2

FlowConditionedGPT2(;
    hidden_dim::Int = 256,
    num_layers::Int = 6,
    max_seq::Int = 40,
    num_heads::Int = 4,
    rng::AbstractRNG = Random.default_rng(),
) = FlowConditionedGPT2(
    Chain(Dense(2 => hidden_dim * 2, relu), Dense(hidden_dim * 2 => hidden_dim)),
    Dense(hidden_dim => hidden_dim),
    LearnableQuery(hidden_dim, max_seq; rng = rng),
    [FlowTransformerBlock(hidden_dim, num_heads) for _ = 1:num_layers],
    LayerNorm(hidden_dim),
    Chain(Dense(hidden_dim => hidden_dim * 2, relu), Dense(hidden_dim * 2 => 2)),
    max_seq,
)

function (gpt::FlowConditionedGPT2)(
    traj::AbstractArray,
    time_steps::AbstractVector,
    context_emb::AbstractArray,
)
    _, Seq, B = size(traj)
    hidden_dim, C, _ = size(context_emb)
    Seq <= gpt.max_seq || throw(DimensionMismatch("轨迹长度 $Seq 超过 max_seq = $(gpt.max_seq)"))
    length(time_steps) == B || throw(DimensionMismatch("时间步数 $(length(time_steps)) ≠ batch $B"))

    x_emb = gpt.in_proj(traj)
    t_emb = reshape(
        gpt.time_proj(_like(traj, sinusoidal_embedding(time_steps, hidden_dim))),
        hidden_dim,
        1,
        B,
    )
    p_emb = gpt.pos_emb(B)[:, 1:Seq, :]

    hidden = cat(context_emb, x_emb .+ t_emb .+ p_emb, dims = 2)
    for block in gpt.blocks
        hidden = block(hidden)
    end
    return gpt.out_proj(gpt.ln_f(hidden)[:, (C+1):(C+Seq), :])
end

"""
    FlowTrajModel(; hidden_dim=256, bev_queries=640, traj_len=10, path_len=30,
                    num_layers=6, num_sdmap=19, num_temporal_frames=16)

双解码器 Flow Matching 规划头：短期轨迹（`traj_len` 步，条件含交通灯 + BEV +
SD Map）与长期路径（`path_len` 步，条件只用 BEV + SD Map）分开解码，
让两个网络各自专注不同时间尺度，避免短期精度被长期平滑拖累。
"""
struct FlowTrajModel{E,S,L}
    encoder::E
    short_term_decoder::S
    long_term_decoder::L
    traj_len::Int
    path_len::Int
end
Flux.@layer FlowTrajModel

function FlowTrajModel(;
    hidden_dim::Int = 256,
    bev_queries::Int = 640,
    traj_len::Int = 10,
    path_len::Int = 30,
    num_layers::Int = 6,
    num_heads::Int = 4,
    num_sdmap::Int = 19,
    num_temporal_frames::Int = 16,
    rng::AbstractRNG = Random.default_rng(),
)
    decoder(max_seq) = FlowConditionedGPT2(;
        hidden_dim = hidden_dim,
        num_layers = num_layers,
        max_seq = max_seq,
        num_heads = num_heads,
        rng = rng,
    )
    return FlowTrajModel(
        SceneContextEncoder(;
            hidden_dim = hidden_dim,
            bev_queries = bev_queries,
            num_temporal_frames = num_temporal_frames,
            num_sdmap = num_sdmap,
            num_heads = num_heads,
            rng = rng,
        ),
        decoder(traj_len),
        decoder(path_len),
        traj_len,
        path_len,
    )
end

"完整规划序列长度 `traj_len + path_len`。"
horizon(m::FlowTrajModel) = m.traj_len + m.path_len

"""
    flow_velocity(model, x, t, encoding) -> [2, traj_len+path_len, B]

速度场 `v_θ(x, t, context)`，也就是 ODE 的右端项。短期段与长期段分别送进各自的
解码器再拼接。

条件里始终带上 `ego`、`social`、`map`（场景编码已经算了它们，先前速度场没用）。
短期段额外保留交通灯。有 `kinematics` 键时两段都拼上运动学 token。

**修复**：原实现把切分写死成 `x[:, 1:10, :]` 和 `x[:, 11:40, :]`，与
`traj_len`/`path_len` 的配置脱钩。
"""
function _cat_keys(encoding::AbstractDict, keys)
    acc = nothing
    for k in keys
        haskey(encoding, k) || continue
        acc = acc === nothing ? encoding[k] : cat(acc, encoding[k], dims = 2)
    end
    acc === nothing && throw(ArgumentError("encoding 缺少条件键 $(keys)"))
    return acc
end

const _TRAJ_CONTEXT_KEYS = ("kinematics", "ego", "social", "map", "tfl", "bev", "sdmap")
const _PATH_CONTEXT_KEYS = ("kinematics", "ego", "social", "map", "bev", "sdmap")

function flow_velocity(
    m::FlowTrajModel,
    x::AbstractArray,
    t::AbstractVector,
    encoding::AbstractDict,
)
    size(x, 2) == horizon(m) ||
        throw(DimensionMismatch("轨迹长度 $(size(x, 2)) ≠ traj_len + path_len = $(horizon(m))"))
    for k in ("ego", "social", "map", "bev", "sdmap")
        haskey(encoding, k) || throw(ArgumentError("encoding 缺少键 \"$k\""))
    end
    context_traj = _cat_keys(encoding, _TRAJ_CONTEXT_KEYS)
    context_path = _cat_keys(encoding, _PATH_CONTEXT_KEYS)
    v_traj = m.short_term_decoder(x[:, 1:m.traj_len, :], t, context_traj)
    v_path = m.long_term_decoder(x[:, (m.traj_len+1):end, :], t, context_path)
    return cat(v_traj, v_path, dims = 2)
end

"""
    sample_optimal_transport(x1; rng=Random.default_rng()) -> (x_t, v_t, t, x0)

Optimal Transport 路径采样。噪声到目标的直线插值 `x_t = (1-t)·x0 + t·x1`，
对应的速度场 `v_t = x1 - x0` 与 `t` 无关。相比 VP-SDE 等路径，OT 路径是直线、
速度场恒定，训练更稳，采样时少量 Euler 步即可。

`rng` 显式传入，保证可复现 —— 原实现直接用全局 RNG。
"""
function sample_optimal_transport(x1::AbstractArray; rng::AbstractRNG = Random.default_rng())
    B = size(x1, 3)
    t = rand(rng, Float32, B)
    x0 = _like(x1, randn(rng, Float32, size(x1)))
    t_b = reshape(_like(x1, t), 1, 1, B)
    return (1.0f0 .- t_b) .* x0 .+ t_b .* x1, x1 .- x0, t, x0
end

"""
    integrate_velocity(velocity, x, encoding; n_steps=10, method=:euler)

把 `dx/dt = velocity(x, t, encoding)` 从 `t=0` 积到 `t=1`。步法与 diffusion
`integrate_field` 相同：`:euler`、`:heun`、`:midpoint`、`:rk4`。世界模型和
轨迹后验共用这一套，不再各写一个 ODE。
"""
function integrate_velocity(
    velocity,
    x::AbstractArray,
    encoding;
    n_steps::Int = 10,
    method::Symbol = :euler,
)
    n_steps > 0 || throw(ArgumentError("n_steps 必须为正，收到 $n_steps"))
    method in (:euler, :heun, :midpoint, :rk4) ||
        throw(ArgumentError("method 必须是 :euler / :heun / :midpoint / :rk4，收到 $method"))
    B = size(x, ndims(x))
    dt = 1.0f0 / n_steps
    for i = 0:(n_steps-1)
        t0 = Float32(i) * dt
        t = fill(t0, B)
        k1 = velocity(x, t, encoding)
        if method === :euler
            x = x .+ k1 .* dt
        elseif method === :midpoint
            half = dt / 2.0f0
            mid = x .+ k1 .* half
            t_mid = fill(t0 + half, B)
            k2 = velocity(mid, t_mid, encoding)
            x = x .+ k2 .* dt
        elseif method === :heun
            predictor = x .+ k1 .* dt
            t1 = fill(t0 + dt, B)
            k2 = velocity(predictor, t1, encoding)
            x = x .+ (dt / 2.0f0) .* (k1 .+ k2)
        else  # :rk4
            half = dt / 2.0f0
            t_half = fill(t0 + half, B)
            t_end = fill(t0 + dt, B)
            k2 = velocity(x .+ k1 .* half, t_half, encoding)
            k3 = velocity(x .+ k2 .* half, t_half, encoding)
            k4 = velocity(x .+ k3 .* dt, t_end, encoding)
            x = x .+ (dt / 6.0f0) .* (k1 .+ 2.0f0 .* k2 .+ 2.0f0 .* k3 .+ k4)
        end
    end
    return x
end

"""
    sample_posterior(model, encoding, B; n_steps=10, method=:euler, rng=..., x0=nothing)

Integrate `dx/dt = v_θ(x, t)` from noise at `t=0` to data at `t=1`.

`method` is `:euler` (one field eval / step), `:heun` (trapezoidal
predictor–corrector), `:midpoint` (explicit RK2), or `:rk4` (classical
fourth-order Runge–Kutta) — aligned with diffusion `integrate_field` /
exp `integrate_flow`.  Returns a normalized-space trajectory `[2, horizon, B]`.
"""
function sample_posterior(
    m::FlowTrajModel,
    encoding::AbstractDict,
    B::Int;
    n_steps::Int = 10,
    method::Symbol = :euler,
    rng::AbstractRNG = Random.default_rng(),
    x0::Union{Nothing,AbstractArray} = nothing,
)
    ref = encoding["bev"]
    x = x0 === nothing ? _like(ref, randn(rng, Float32, 2, horizon(m), B)) : x0
    return integrate_velocity(
        (z, t, enc) -> flow_velocity(m, z, t, enc),
        x,
        encoding;
        n_steps = n_steps,
        method = method,
    )
end

sample_posterior_euler(m::FlowTrajModel, encoding::AbstractDict, B::Int; kwargs...) =
    sample_posterior(m, encoding, B; method = :euler, kwargs...)

sample_posterior_heun(m::FlowTrajModel, encoding::AbstractDict, B::Int; kwargs...) =
    sample_posterior(m, encoding, B; method = :heun, kwargs...)

sample_posterior_midpoint(m::FlowTrajModel, encoding::AbstractDict, B::Int; kwargs...) =
    sample_posterior(m, encoding, B; method = :midpoint, kwargs...)

sample_posterior_rk4(m::FlowTrajModel, encoding::AbstractDict, B::Int; kwargs...) =
    sample_posterior(m, encoding, B; method = :rk4, kwargs...)

"""
    flow_matching_loss(model, encoding, gt_traj; rng=...) -> (loss, v_pred, v_target)

Flow Matching 训练损失：对归一化后的真值轨迹做 OT 采样，回归目标速度场。
`gt_traj` 为**未归一化**的 `[2, horizon, B]`。
"""
function flow_matching_loss(
    m::FlowTrajModel,
    encoding::AbstractDict,
    gt_traj::AbstractArray;
    rng::AbstractRNG = Random.default_rng(),
)
    x_t, v_t, t, _ = sample_optimal_transport(normalize_xy(gt_traj); rng = rng)
    v_pred = flow_velocity(m, x_t, t, encoding)
    return mean((v_pred .- v_t) .^ 2), v_pred, v_t
end

"""
    grpo_advantages(rewards; mode=:positive, eps=1f-6) -> Array

组内相对优势。`rewards` 形如 `[n_mc, n_rollout, B]`，在 `n_rollout` 轴上归一化，
消除不同场景的奖励基线差异，降低梯度估计方差。

* `:positive` —— `r - r_min`，最差的 rollout 权重为 0；
* `:minmax` —— 归一化到 `[0, 1]`，消除奖励绝对尺度；
* `:positive_normal` —— 减最小值后除以标准差，兼顾尺度与分布；
* `:zscore` —— 在 rollout 轴上做标准 z-score（减均值除标准差）。
"""
function grpo_advantages(rewards::AbstractArray; mode::Symbol = :positive, eps::Real = 1.0f-6)
    ndims(rewards) == 3 ||
        throw(ArgumentError("rewards 需为 [n_mc, n_rollout, B]，收到 $(ndims(rewards)) 维"))
    e = Float32(eps)
    r_min = minimum(rewards, dims = 2)
    if mode === :positive
        return rewards .- r_min
    elseif mode === :minmax
        r_max = maximum(rewards, dims = 2)
        return (rewards .- r_min) ./ max.(r_max .- r_min, e)
    elseif mode === :positive_normal
        centered = rewards .- r_min
        sd = sqrt.(mean((centered .- mean(centered, dims = 2)) .^ 2, dims = 2))
        return centered ./ max.(sd, e)
    elseif mode === :zscore
        # 先减组内最小值再做 z-score（数学上等价）。直接减 `mean` 时，常数组的
        # Float32 均值舍入误差会被 `sd` 同步放大成 ±1 量级的伪优势；平移后常数组
        # 精确为 0，非常数组的抵消误差也更小。
        centered = rewards .- r_min
        μ = mean(centered, dims = 2)
        sd = sqrt.(mean((centered .- μ) .^ 2, dims = 2))
        return (centered .- μ) ./ max.(sd, e)
    end
    throw(ArgumentError(
        "未知的归一化方式 $(mode)，可选 :positive / :minmax / :positive_normal / :zscore",
    ))
end

"""
    fpo_loss(v_pred, v_target, advantages; hard_weights=nothing) -> Float32

Flow Policy Optimization：`E[A(τ)·‖v_θ - u_t‖²]`。高奖励轨迹的 advantage 大，
网络更努力地去匹配它们的速度场；低奖励轨迹权重小，可以被偏离。

`advantages` 需能广播到 `v_pred` 的形状（通常是 `[1, 1, B]`）。
`hard_weights` 同样可广播，用来放大车队难例（小动物、异物、复杂灯）的权重。
注意 rollout 阶段应当用 `Zygote.ignore` 包住 —— 它只提供奖励信号，梯度由这里的
重新采样路径给出，否则要存下 `n_steps × n_rollout` 次前向的中间状态。
"""
function fpo_loss(
    v_pred::AbstractArray,
    v_target::AbstractArray,
    advantages;
    hard_weights = nothing,
)
    size(v_pred) == size(v_target) ||
        throw(DimensionMismatch("v_pred $(size(v_pred)) 与 v_target $(size(v_target)) 形状不一致"))
    adv = hard_weights === nothing ? advantages : advantages .* hard_weights
    return mean(adv .* mean((v_pred .- v_target) .^ 2, dims = (1, 2)))
end

"""
    advantages_from_rewards(rewards; hard_weights=nothing, mode=:positive, eps=1f-6)

先乘难例权重，再走 [`grpo_advantages`](@ref)。`rewards` 为 `[n_mc, n_rollout, B]`。
"""
function advantages_from_rewards(
    rewards::AbstractArray;
    hard_weights = nothing,
    mode::Symbol = :positive,
    eps::Real = 1.0f-6,
)
    scaled = hard_weights === nothing ? rewards : rewards .* hard_weights
    return grpo_advantages(scaled; mode = mode, eps = eps)
end

# ═══════════════════════════════════════════════════════════════════════════
# 12b. v14 合同：动作、辅助查询、感官 token、世界模型
# ═══════════════════════════════════════════════════════════════════════════

"""
    BicycleKinematics(; wheelbase=2.7, dt=0.2)

后轴自行车的步长和轴距。FSD 的动作是这一步保持的转角 `δ` 和纵向加速度 `a`。
轨迹优化里的自行车控制量是它们的变化率 `(da, ϕ)`，这里不把动作当成那个控制向量。

后轴运动学与 `MyBicycleModel(; ref=:rear)` 一致：

```
ẋ = v cos θ
ẏ = v sin θ
θ̇ = v tan(δ) / L
v̇ = a
```
"""
struct BicycleKinematics
    wheelbase::Float32
    dt::Float32
end

function BicycleKinematics(; wheelbase::Real = 2.7f0, dt::Real = 0.2f0)
    L = Float32(wheelbase)
    h = Float32(dt)
    L > 0 && isfinite(L) || throw(ArgumentError("wheelbase 必须为有限正数，收到 $wheelbase"))
    h > 0 && isfinite(h) || throw(ArgumentError("dt 必须为有限正数，收到 $dt"))
    return BicycleKinematics(L, h)
end

"""
    rollout_actions(actions; kinematics=BicycleKinematics(), state0=nothing)

把动作块 `[2, H, B]`（通道 1 转角、通道 2 纵向加速度）积成平面轨迹。
`state0` 为 `[4, B]` 的 `(x, y, θ, v)`，缺省停在原点。返回 `(xy, heading, speed)`，
其中 `xy` 为 `[2, H, B]`。这一步是奖励和快路径的几何内核，不放进 Zygote 计算图。
"""
function rollout_actions(
    actions::AbstractArray;
    kinematics::BicycleKinematics = BicycleKinematics(),
    state0::Union{Nothing,AbstractArray} = nothing,
)
    (ndims(actions) == 3 && size(actions, 1) == 2) ||
        throw(ArgumentError("actions 需为 [2, H, B]，收到 size=$(size(actions))"))
    _, H, B = size(actions)
    H > 0 && B > 0 || throw(ArgumentError("actions must contain at least one step and sample"))
    all(isfinite, actions) || throw(ArgumentError("actions must be finite"))
    if state0 === nothing
        x0 = y0 = θ0 = v0 = zeros(Float32, B)
    else
        size(state0) == (4, B) ||
            throw(DimensionMismatch("state0 需为 [4, B] = (x, y, θ, v)，收到 $(size(state0))"))
        all(isfinite, state0) || throw(ArgumentError("state0 must be finite"))
        x0, y0, θ0, v0 = state0[1, :], state0[2, :], state0[3, :], state0[4, :]
    end
    dt, L = kinematics.dt, kinematics.wheelbase
    xy = zeros(Float32, 2, H, B)
    heading = zeros(Float32, 1, H, B)
    speed = zeros(Float32, 1, H, B)
    @inbounds for b = 1:B
        x, y, θ, v = x0[b], y0[b], θ0[b], v0[b]
        for t = 1:H
            δ = actions[1, t, b]
            a = actions[2, t, b]
            x = x + dt * v * cos(θ)
            y = y + dt * v * sin(θ)
            θ = θ + dt * v * tan(δ) / L
            v = v + dt * a
            xy[1, t, b] = x
            xy[2, t, b] = y
            heading[1, t, b] = θ
            speed[1, t, b] = v
        end
    end
    return (xy = xy, heading = heading, speed = speed)
end

"音频线索：无 / 警笛 / 施工。下标从 1 起，与 `AudioEncoder` 的表一致。"
const AUDIO_CUES = (:none, :siren, :construction)

"路线机动：直行、左右转、岔路，以及五种到达方式。"
const ROUTE_MANEUVERS = (
    :straight,
    :left,
    :right,
    :fork,
    :arrive_lot,
    :arrive_street,
    :arrive_driveway,
    :arrive_garage,
    :arrive_curb,
)

"反思 token：让行、绕行、停车、靠边。快路径默认不发射。"
const REASON_LABELS = (:yield, :detour, :park, :pull_over)

function _check_class_ids(ids, n::Int, name::AbstractString)
    all(i -> i isa Integer && !(i isa Bool) && 1 <= Int(i) <= n, ids) ||
        throw(ArgumentError("$name 类别必须是 1:$n 的整数"))
    return Int.(collect(vec(ids)))
end

"""
    AudioEncoder(embed_dim)

把长度为 batch 的音频类别编成 `[embed_dim, 1, B]`。
"""
struct AudioEncoder{E}
    embed::E
end
Flux.@layer AudioEncoder

AudioEncoder(embed_dim::Int) = AudioEncoder(Embedding(length(AUDIO_CUES) => embed_dim))

function (m::AudioEncoder)(ids::AbstractVector{<:Integer})
    idx = _check_class_ids(ids, length(AUDIO_CUES), "音频")
    return reshape(m.embed(idx), :, 1, length(idx))
end

"""
    RouteEncoder(embed_dim)

路线机动 id。向量 `[B]` 变成一个 token；矩阵 `[N, B]` 保留机动序列。
"""
struct RouteEncoder{E}
    embed::E
    n_maneuver::Int
end
Flux.@layer RouteEncoder

RouteEncoder(embed_dim::Int) =
    RouteEncoder(Embedding(length(ROUTE_MANEUVERS) => embed_dim), length(ROUTE_MANEUVERS))

function (m::RouteEncoder)(ids::AbstractVector{<:Integer})
    idx = _check_class_ids(ids, m.n_maneuver, "路线")
    return reshape(m.embed(idx), :, 1, length(idx))
end

function (m::RouteEncoder)(ids::AbstractMatrix{<:Integer})
    idx = _check_class_ids(ids, m.n_maneuver, "路线")
    N, B = size(ids)
    return reshape(m.embed(idx), :, N, B)
end

"""
    VideoPatchEncoder(in_channels, embed_dim, max_frames)

视频 patch token `[C, N_patch, T, B]` → `[embed_dim, N_patch, T, B]`，加上帧序号。
`T` 不能超过构造时的 `max_frames`。这是入口，不是 36 Hz 视觉骨干。
"""
struct VideoPatchEncoder{P,E,I}
    proj::P
    frame_emb::E
    frame_idx::I
    in_channels::Int
    embed_dim::Int
end
Flux.@layer VideoPatchEncoder
Flux.trainable(m::VideoPatchEncoder) = (; proj = m.proj, frame_emb = m.frame_emb)

function VideoPatchEncoder(in_channels::Int, embed_dim::Int, max_frames::Int)
    max_frames > 0 || throw(ArgumentError("max_frames 必须为正，收到 $max_frames"))
    return VideoPatchEncoder(
        Dense(in_channels => embed_dim),
        Embedding(max_frames => embed_dim),
        collect(1:max_frames),
        in_channels,
        embed_dim,
    )
end

function (m::VideoPatchEncoder)(tokens::AbstractArray{<:Any,4})
    C, N, T, B = size(tokens)
    C == m.in_channels ||
        throw(DimensionMismatch("视频通道 $C ≠ in_channels = $(m.in_channels)"))
    T <= length(m.frame_idx) ||
        throw(DimensionMismatch("视频帧数 $T 超过 max_frames = $(length(m.frame_idx))"))
    h = reshape(m.proj(reshape(tokens, C, N * T * B)), m.embed_dim, N, T, B)
    pe = reshape(m.frame_emb(m.frame_idx[1:T]), m.embed_dim, 1, T, 1)
    return h .+ pe
end

"""
    AuxQueryHead(dim, nquery, nhead; out_dim=dim, rng=...)

共享 BEV 上的辅助查询。占用头 `out_dim=3`（占用 logit、vx、vy），
车道 / 物体 / 灯保持 `embed_dim`。
"""
struct AuxQueryHead{Q,A,P}
    query::Q
    attn::A
    proj::P
end
Flux.@layer AuxQueryHead

function AuxQueryHead(
    dim::Int,
    nquery::Int,
    nhead::Int;
    out_dim::Int = dim,
    rng::AbstractRNG = Random.default_rng(),
)
    nquery > 0 || throw(ArgumentError("nquery 必须为正，收到 $nquery"))
    return AuxQueryHead(
        LearnableQuery(dim, nquery; rng = rng),
        FlowMHA(dim, nhead),
        Dense(dim => out_dim),
    )
end

function (h::AuxQueryHead)(memory::AbstractArray)
    B = size(memory, 3)
    return h.proj(h.attn(h.query(B), memory, memory))
end

"因果注意力掩码 `[H, H, 1]`，key 在第 1 轴。未来 key 加 `-1e9`。"
function causal_attn_mask(H::Int, ref::AbstractArray)
    key_i = reshape(Float32.(1:H), H, 1, 1)
    query_i = reshape(Float32.(1:H), 1, H, 1)
    return _like(ref, ifelse.(key_i .<= query_i, 0.0f0, -1.0f9))
end

"""
    ActionDecoder(dim, action_len, nhead; rng=...)

快路径动作头。`(dec)(context; reason_ids=nothing)` 用可学习查询对场景做一次
交叉注意力，输出 `[2, action_len, B]`。不跑 ODE。

教师强制走 [`teacher_forced_actions`](@ref)：右移真值动作，因果自注意力后再看场景。
"""
struct ActionDecoder{Q,S,I,C,X,O,K,R}
    query::Q
    start::S
    in_proj::I
    cross::C
    self_attn::X
    out_proj::O
    context_skip::K
    reason_embed::R
    action_len::Int
end
Flux.@layer ActionDecoder

function ActionDecoder(
    dim::Int,
    action_len::Int,
    nhead::Int;
    rng::AbstractRNG = Random.default_rng(),
)
    action_len > 0 || throw(ArgumentError("action_len 必须为正，收到 $action_len"))
    return ActionDecoder(
        LearnableQuery(dim, action_len; rng = rng),
        LearnableQuery(dim, 1; rng = rng),
        Dense(2 => dim),
        FlowMHA(dim, nhead),
        FlowMHA(dim, nhead),
        Dense(dim => 2),
        # ego、social、路线三个 token 到整段动作的线性残差，初值是 0。
        # 全 token 平均会把路线差稀释掉，左右变道就学不出相反的转角。
        Dense(zeros(Float32, 2 * action_len, 3 * dim), zeros(Float32, 2 * action_len)),
        Embedding(length(REASON_LABELS) => dim),
        action_len,
    )
end

"ego、旁车、路线。这三格在跟车间隙和左右变道上是分开的。"
function _tracking_features(context::AbstractArray)
    T = size(context, 2)
    cols = T >= 3 ? (2, 3, T - 1) : (1, 1, 1)
    return vcat(context[:, cols[1], :], context[:, cols[2], :], context[:, cols[3], :])
end

function _with_context_skip(dec::ActionDecoder, hidden::AbstractArray, context::AbstractArray)
    residual = reshape(
        dec.context_skip(_tracking_features(context)),
        2,
        dec.action_len,
        size(context, 3),
    )
    return dec.out_proj(hidden) .+ residual
end

function _reason_bias(dec::ActionDecoder, reason_ids, B::Int, ref)
    reason_ids === nothing && return nothing
    idx = _check_class_ids(reason_ids, length(REASON_LABELS), "推理")
    length(idx) == B || throw(DimensionMismatch("reason_ids 长度 $(length(idx)) ≠ batch $B"))
    return reshape(dec.reason_embed(idx), size(dec.query.weight, 1), 1, B)
end

function (dec::ActionDecoder)(context::AbstractArray; reason_ids = nothing)
    B = size(context, 3)
    q = dec.query(B)
    bias = _reason_bias(dec, reason_ids, B, q)
    bias === nothing || (q = q .+ bias)
    return _with_context_skip(dec, dec.cross(q, context, context), context)
end

"""
    teacher_forced_actions(decoder, context, gt_actions; reason_ids=nothing)

并行教师强制。前缀是起始 token 加上真值的前 `H-1` 步，预测整段动作。
"""
function teacher_forced_actions(
    dec::ActionDecoder,
    context::AbstractArray,
    gt_actions::AbstractArray;
    reason_ids = nothing,
)
    (ndims(gt_actions) == 3 && size(gt_actions, 1) == 2) ||
        throw(ArgumentError("gt_actions 需为 [2, H, B]，收到 size=$(size(gt_actions))"))
    size(gt_actions, 2) == dec.action_len || throw(
        DimensionMismatch("动作长度 $(size(gt_actions, 2)) ≠ action_len = $(dec.action_len)"),
    )
    B = size(context, 3)
    size(gt_actions, 3) == B ||
        throw(DimensionMismatch("gt_actions batch $(size(gt_actions, 3)) ≠ context batch $B"))
    emb = dec.in_proj(gt_actions)
    prefix = cat(dec.start(B), emb[:, 1:(end-1), :], dims = 2)
    bias = _reason_bias(dec, reason_ids, B, prefix)
    bias === nothing || (prefix = prefix .+ bias)
    hidden = dec.self_attn(prefix, prefix, prefix; mask = causal_attn_mask(dec.action_len, prefix))
    return _with_context_skip(dec, dec.cross(hidden, context, context), context)
end

"类别 id → one-hot `[K, B]`。"
function class_one_hot(ids::AbstractVector{<:Integer}, K::Int, ref::AbstractArray)
    idx = Int.(collect(ids))
    length(idx) == size(ref, ndims(ref)) ||
        throw(DimensionMismatch("类别数 $(length(idx)) 与 batch 不符"))
    oh = Float32.(reshape(idx, 1, :) .== reshape(1:K, K, 1))
    return _like(ref, oh)
end

"""
    action_chunk_loss(decoder, context, gt_actions; reason_ids=nothing,
                      reason_logits=nothing, reason_target=nothing)

教师强制的动作均方误差。给了 `reason_logits` 时再加上推理类别的交叉熵。
"""
function action_chunk_loss(
    dec::ActionDecoder,
    context::AbstractArray,
    gt_actions::AbstractArray;
    reason_ids = nothing,
    reason_logits = nothing,
    reason_target = nothing,
)
    pred = teacher_forced_actions(dec, context, gt_actions; reason_ids = reason_ids)
    loss = mean((pred .- gt_actions) .^ 2)
    if reason_logits !== nothing
        reason_target === nothing &&
            throw(ArgumentError("有 reason_logits 时必须提供 reason_target"))
        oh = class_one_hot(reason_target, size(reason_logits, 1), reason_logits)
        loss = loss + logitcrossentropy(reason_logits, oh; dims = 1)
    end
    return loss
end

"""
    ReasonHead(dim, nhead; n_reason=4, rng=...)

从场景上下文里读一个反思 token，输出 `[n_reason, B]` 的 logits。
"""
struct ReasonHead{Q,A,L}
    query::Q
    attn::A
    logits::L
    n_reason::Int
end
Flux.@layer ReasonHead

function ReasonHead(
    dim::Int,
    nhead::Int;
    n_reason::Int = length(REASON_LABELS),
    rng::AbstractRNG = Random.default_rng(),
)
    return ReasonHead(
        LearnableQuery(dim, 1; rng = rng),
        FlowMHA(dim, nhead),
        Dense(dim => n_reason),
        n_reason,
    )
end

function (h::ReasonHead)(context::AbstractArray)
    hid = h.attn(h.query(size(context, 3)), context, context)
    return h.logits(reshape(hid, size(hid, 1), size(hid, 3)))
end

"每列取最大 logit 的类别（并列时取最小下标）。只用于快路径推理。"
function class_ids(logits::AbstractMatrix)
    K, B = size(logits)
    hits = logits .== maximum(logits; dims = 1)
    ids = Vector{Int}(undef, B)
    @inbounds for b = 1:B
        id = 1
        for k = 1:K
            if hits[k, b]
                id = k
                break
            end
        end
        ids[b] = id
    end
    return ids
end

"""
    assemble_policy_context(encoding, traj_queries, route_feat, audio_feat)

快路径的条件序列：运动学（若有）、ego / social / map / 灯 / BEV / SD Map，
再拼上轨迹 query、路线和音频。
"""
function assemble_policy_context(encoding, traj_queries, route_feat, audio_feat)
    base = _cat_keys(encoding, _TRAJ_CONTEXT_KEYS)
    traj_queries === nothing || (base = cat(base, traj_queries, dims = 2))
    route_feat === nothing || (base = cat(base, route_feat, dims = 2))
    audio_feat === nothing || (base = cat(base, audio_feat, dims = 2))
    return base
end

"把米制 `(x, y)` 映到 BEV 序列下标（w-fastest，越界夹到边缘格）。"
function _bev_index(x::Real, y::Real, g::BEVGeometry, mpp)
    i_h = clamp(round(Int, (g.xbound[2] - x) / mpp[1] + 0.5), 1, g.bev_h)
    i_w = clamp(round(Int, (g.ybound[2] - y) / mpp[2] + 0.5), 1, g.bev_w)
    return i_w + (i_h - 1) * g.bev_w
end

"""
    occupancy_overlap(xy, occupancy, geom) -> Vector

路径点落在的格子上，占用概率（第 1 通道 logit 过 sigmoid）的时间平均。
`occupancy` 为 `[C, grid, B]`，`xy` 为 `[2, H, B]`。
"""
function occupancy_overlap(xy::AbstractArray, occupancy::AbstractArray, geom::BEVGeometry)
    (ndims(xy) == 3 && size(xy, 1) == 2) ||
        throw(ArgumentError("xy 需为 [2, H, B]，收到 size=$(size(xy))"))
    ndims(occupancy) == 3 ||
        throw(ArgumentError("occupancy 需为 [C, grid, B]，收到 $(ndims(occupancy)) 维"))
    G, B = size(occupancy, 2), size(occupancy, 3)
    G == ngrid(geom) || throw(DimensionMismatch("占用栅格 $G ≠ $(ngrid(geom))"))
    size(xy, 3) == B || throw(DimensionMismatch("xy batch $(size(xy, 3)) ≠ occupancy batch $B"))
    prob = NNlib.sigmoid.(occupancy[1, :, :])
    H = size(xy, 2)
    out = zeros(Float32, B)
    mpp = meter_per_pixel(geom)
    @inbounds for b = 1:B
        s = 0.0f0
        for t = 1:H
            s += prob[_bev_index(xy[1, t, b], xy[2, t, b], geom, mpp), b]
        end
        out[b] = s / Float32(H)
    end
    return out
end

"""
    comfort_cost(actions, speed; dt, wheelbase) -> Vector

后轴侧向加速度 `|v² tan(δ) / L|` 与纵向加加速度的时间平均之和。
`speed` 为 `[1, H, B]`，与 [`rollout_actions`](@ref) 的 `speed` 同形。
"""
function comfort_cost(
    actions::AbstractArray,
    speed::AbstractArray;
    dt::Real = 0.2f0,
    wheelbase::Real = 2.7f0,
)
    (ndims(actions) == 3 && size(actions, 1) == 2) ||
        throw(ArgumentError("actions 需为 [2, H, B]，收到 size=$(size(actions))"))
    dt32 = Float32(dt)
    L = Float32(wheelbase)
    dt32 > 0 && L > 0 || throw(ArgumentError("dt 与 wheelbase 必须为正"))
    δ = actions[1:1, :, :]
    a = actions[2:2, :, :]
    ay = abs.(speed .^ 2 .* tan.(δ) ./ L)
    H = size(a, 2)
    jerk = H == 1 ? zero(a) : abs.((a[:, 2:end, :] .- a[:, 1:(end-1), :]) ./ dt32)
    ay_m = dropdims(mean(ay; dims = 2); dims = 2)
    jerk_m = dropdims(mean(jerk; dims = 2); dims = 2)
    return vec(ay_m .+ jerk_m)
end

"沿纵向的位移：末点 `x` 减首点 `x`，返回 `[B]`。"
function progress_reward(xy::AbstractArray)
    (ndims(xy) == 3 && size(xy, 1) == 2 && size(xy, 2) >= 1) ||
        throw(ArgumentError("xy 需为 [2, H, B]，收到 size=$(size(xy))"))
    return vec(xy[1, end, :] .- xy[1, 1, :])
end

"到达类别是否命中，返回 `[B]` 的 0/1。"
function arrival_match(pred, target)
    length(pred) == length(target) ||
        throw(DimensionMismatch("到达预测长度 $(length(pred)) ≠ 目标 $(length(target))"))
    return Float32.(pred .== target)
end

"""
    driving_reward(xy, actions, occupancy, geom; arrival, speed, dt, wheelbase,
                   progress_weight=1, collision_weight=1, comfort_weight=0.1,
                   arrival_weight=1, hard_weights=nothing) -> Vector

`进度 - 占用重叠 - 舒适代价 + 到达命中`，再乘难例权重。`speed` 缺省时由加速度
从 0 积出来；快路径应传入 [`rollout_actions`](@ref) 的速度。
"""
function driving_reward(
    xy::AbstractArray,
    actions::AbstractArray,
    occupancy::AbstractArray,
    geom::BEVGeometry;
    arrival = nothing,
    speed = nothing,
    dt::Real = 0.2f0,
    wheelbase::Real = 2.7f0,
    progress_weight::Real = 1.0f0,
    collision_weight::Real = 1.0f0,
    comfort_weight::Real = 0.1f0,
    arrival_weight::Real = 1.0f0,
    hard_weights = nothing,
)
    B = size(xy, 3)
    prog = progress_reward(xy)
    coll = occupancy_overlap(xy, occupancy, geom)
    spd = speed === nothing ?
          reshape(Float32(dt) .* cumsum(actions[2, :, :]; dims = 1), 1, size(actions, 2), B) : speed
    comf = comfort_cost(actions, spd; dt = dt, wheelbase = wheelbase)
    arr = arrival === nothing ? zeros(Float32, B) : Float32.(arrival)
    r =
        Float32(progress_weight) .* prog .- Float32(collision_weight) .* coll .-
        Float32(comfort_weight) .* comf .+ Float32(arrival_weight) .* arr
    return hard_weights === nothing ? r : r .* Float32.(vec(hard_weights))
end

"""
    ActionWorldModel(; dim=256, num_heads=4)

动作条件下一潜变量的速度场。`(wm)` 不直接调用，用 [`world_velocity`](@ref)。
采样走 [`integrate_velocity`](@ref)，与轨迹后验同一套步法。
"""
struct ActionWorldModel{A,T,B,O}
    action_proj::A
    time_proj::T
    block::B
    out_proj::O
    dim::Int
end
Flux.@layer ActionWorldModel

function ActionWorldModel(; dim::Int = 256, num_heads::Int = 4)
    return ActionWorldModel(
        Dense(2 => dim),
        Dense(dim => dim),
        FlowTransformerBlock(dim, num_heads),
        Dense(dim => dim),
        dim,
    )
end

function _action_matrix(action::AbstractArray)
    if ndims(action) == 2
        size(action, 1) == 2 ||
            throw(ArgumentError("action 需为 [2, B]，收到 size=$(size(action))"))
        return action
    elseif ndims(action) == 3
        size(action, 1) == 2 && size(action, 2) == 1 ||
            throw(ArgumentError("action 需为 [2, B] 或 [2, 1, B]，收到 size=$(size(action))"))
        return reshape(action, 2, size(action, 3))
    end
    throw(ArgumentError("action 需为 2 维或 3 维，收到 $(ndims(action)) 维"))
end

"""
    world_velocity(model, x_t, latent_now, action, time_steps)

噪声潜变量 `x_t`、当前潜变量和这一步动作共同决定指向下一潜变量的速度。
`x_t` 与 `latent_now` 同为 `[D, N, B]`，`action` 为 `[2, B]`。
"""
function world_velocity(
    wm::ActionWorldModel,
    x_t::AbstractArray,
    latent_now::AbstractArray,
    action::AbstractArray,
    time_steps::AbstractVector,
)
    size(x_t) == size(latent_now) ||
        throw(DimensionMismatch("x_t $(size(x_t)) 与 latent_now $(size(latent_now)) 形状不一致"))
    D, N, B = size(x_t)
    D == wm.dim || throw(DimensionMismatch("潜变量通道 $D ≠ dim = $(wm.dim)"))
    length(time_steps) == B || throw(DimensionMismatch("时间步数 $(length(time_steps)) ≠ batch $B"))
    act = _action_matrix(action)
    size(act, 2) == B || throw(DimensionMismatch("action batch $(size(act, 2)) ≠ $B"))
    a = repeat(reshape(wm.action_proj(act), D, 1, B), 1, N, 1)
    t_emb = reshape(
        wm.time_proj(_like(x_t, sinusoidal_embedding(time_steps, D))),
        D,
        1,
        B,
    )
    hidden = wm.block(x_t .+ latent_now .+ a .+ t_emb)
    return wm.out_proj(hidden)
end

"""
    world_matching_loss(model, latent_now, latent_next, action; rng=...)

对下一潜变量做 OT 流匹配，条件是当前潜变量和动作。
"""
function world_matching_loss(
    wm::ActionWorldModel,
    latent_now::AbstractArray,
    latent_next::AbstractArray,
    action::AbstractArray;
    rng::AbstractRNG = Random.default_rng(),
)
    x_t, v_t, t, _ = sample_optimal_transport(latent_next; rng = rng)
    v = world_velocity(wm, x_t, latent_now, action, t)
    return mean((v .- v_t) .^ 2)
end

"""
    sample_next_latent(model, latent_now, action; n_steps=4, method=:euler, rng=..., x0=nothing)

用共用积分器从噪声积到动作条件下的下一潜变量。
"""
function sample_next_latent(
    wm::ActionWorldModel,
    latent_now::AbstractArray,
    action::AbstractArray;
    n_steps::Int = 4,
    method::Symbol = :euler,
    rng::AbstractRNG = Random.default_rng(),
    x0::Union{Nothing,AbstractArray} = nothing,
)
    x = x0 === nothing ? _like(latent_now, randn(rng, Float32, size(latent_now))) : x0
    enc = Dict{String,Any}("now" => latent_now, "action" => action)
    return integrate_velocity(
        (z, t, e) -> world_velocity(wm, z, e["now"], e["action"], t),
        x,
        enc;
        n_steps = n_steps,
        method = method,
    )
end

# ═══════════════════════════════════════════════════════════════════════════
# 13. 顶层流水线
# ═══════════════════════════════════════════════════════════════════════════

"占用、车道、物体、交通灯四路辅助查询。它们不替代控制头。"
struct AuxHeads{O,L,J,F}
    occupancy::O
    lane::L
    object::J
    light::F
end
Flux.@layer AuxHeads

"视频、路线、音频、运动学、动作、反思和世界模型。"
struct DrivingInputs{V,R,A,K,D,H,W}
    video::V
    route::R
    audio::A
    kinematics::K
    actions::D
    reason::H
    world::W
end
Flux.@layer DrivingInputs

"""
    E2EPipeline(; geom=BEVGeometry(), in_channels=512, embed_dim=256, num_cameras=8,
                  heatmap_geom=BEVGeometry(bev_h=20, bev_w=8), num_ref=10, num_dlp=6,
                  traj_len=10, path_len=30, flow_layers=6, nhead=4, feat_size=nothing)

一条共享 BEV 主干，加上辅助查询和动作快路径。Flow Matching 留在 `mode=:flow`，
默认 `mode=:inference` 只做一次动作解码，再用后轴自行车滚成 xy。
"""
struct E2EPipeline{K,Q,VQ,S,TK,TT,HM,HS,MT,FM,AUX,FAST}
    kv_generator::K
    shared_query::Q
    video_query::VQ
    spatial::S
    temporal_kv::TK
    temporal_transformer::TT
    heatmap_module::HM
    heatmap_spatial::HS
    multimodal_traj::MT
    flow_model::FM
    aux::AUX
    fast::FAST
    geom::BEVGeometry
    embed_dim::Int
    dt::Float32
    wheelbase::Float32
end
Flux.@layer E2EPipeline

function E2EPipeline(;
    geom::BEVGeometry = BEVGeometry(),
    in_channels::Int = 512,
    embed_dim::Int = 256,
    num_cameras::Int = 8,
    heatmap_geom::BEVGeometry = BEVGeometry(bev_h = 20, bev_w = 8),
    num_ref::Int = 10,
    num_dlp::Int = 6,
    traj_len::Int = 10,
    path_len::Int = 30,
    flow_layers::Int = 6,
    nhead::Int = 4,
    ffn_dim::Int = 1024,
    num_sdmap::Int = 19,
    num_temporal_frames::Int = 16,
    n_lane::Int = 8,
    n_object::Int = 8,
    n_light::Int = 4,
    video_channels::Union{Nothing,Int} = nothing,
    max_video_frames::Union{Nothing,Int} = nothing,
    spatial_layers::NTuple{3,Int} = (1, 3, 3),
    temporal_layers::Int = 3,
    kin_feat_dim::Int = 64,
    dt::Real = 0.2f0,
    wheelbase::Real = 2.7f0,
    feat_size::Union{Nothing,Tuple{Int,Int}} = nothing,
    rng::AbstractRNG = Random.default_rng(),
)
    grid = ngrid(geom)
    kin = BicycleKinematics(; dt = dt, wheelbase = wheelbase)
    all(l -> l >= 0, spatial_layers) ||
        throw(ArgumentError("spatial_layers 必须是三个非负整数，收到 $spatial_layers"))
    temporal_layers >= 0 ||
        throw(ArgumentError("temporal_layers 必须非负，收到 $temporal_layers"))
    kin_feat_dim > 0 || throw(ArgumentError("kin_feat_dim 必须为正，收到 $kin_feat_dim"))
    d_kin = kin_feat_dim * 3
    d_kin % nhead == 0 || throw(
        ArgumentError("kin_feat_dim*3 = $d_kin 必须能被 nhead = $nhead 整除"),
    )
    l0, l1, l2 = spatial_layers
    spatial() = SpatialTransformer(;
        embed_dim = embed_dim,
        nhead = nhead,
        ffn_dim = ffn_dim,
        num_layers_0 = l0,
        num_layers_1 = l1,
        num_layers_2 = l2,
    )
    vch = video_channels === nothing ? embed_dim : video_channels
    vmax = max_video_frames === nothing ? max(num_temporal_frames, 16) : max_video_frames
    return E2EPipeline(
        KVGenerator(;
            in_channels = in_channels,
            out_channels = embed_dim,
            num_cameras = num_cameras,
            feat_size = feat_size,
        ),
        ContentDrivenQueryGenerator(embed_dim, geom; query_dim = embed_dim),
        BEVQueryGenerator(geom, embed_dim; rng = rng),
        spatial(),
        TemporalKVGenerator(geom; embed_dim = embed_dim),
        TemporalTransformer(embed_dim, nhead, temporal_layers; grid_size = grid, num_branches = 1),
        BEVHeatmapFusionModule(heatmap_geom; dim = embed_dim, heads = nhead, rng = rng),
        spatial(),
        MultimodalTrajectoryModel(;
            hidden_dim = embed_dim,
            num_ref = num_ref,
            num_dlp = num_dlp,
            num_heads = nhead,
        ),
        FlowTrajModel(;
            hidden_dim = embed_dim,
            bev_queries = grid,
            traj_len = traj_len,
            path_len = path_len,
            num_layers = flow_layers,
            num_heads = nhead,
            num_sdmap = num_sdmap,
            num_temporal_frames = num_temporal_frames,
            rng = rng,
        ),
        AuxHeads(
            AuxQueryHead(embed_dim, grid, nhead; out_dim = 3, rng = rng),
            AuxQueryHead(embed_dim, n_lane, nhead; rng = rng),
            AuxQueryHead(embed_dim, n_object, nhead; rng = rng),
            AuxQueryHead(embed_dim, n_light, nhead; rng = rng),
        ),
        DrivingInputs(
            VideoPatchEncoder(vch, embed_dim, vmax),
            RouteEncoder(embed_dim),
            AudioEncoder(embed_dim),
            TrajectoryEncoder(;
                feat_dim = kin_feat_dim,
                out_dim = embed_dim,
                nheads = nhead,
            ),
            ActionDecoder(embed_dim, traj_len + path_len, nhead; rng = rng),
            ReasonHead(embed_dim, nhead; rng = rng),
            ActionWorldModel(; dim = embed_dim, num_heads = nhead),
        ),
        geom,
        embed_dim,
        kin.dt,
        kin.wheelbase,
    )
end

"""
    plan_features(m, cam_feat, cam_content_weights, egopose, timestamp, sdmap_feat;
                  video_tokens=nothing, with_queries=true, frame_valid=nothing)

共享主干：相机或视频 token → 一份 BEV → 占用 / 车道 / 物体 / 灯。
`with_queries=true` 时才算轨迹 query（动作快路径的条件）。Flow 训练用不到它。

* `cam_feat` `[W, H, in_channels, N_cam, B]` 或 `[..., T, B]`
* `video_tokens` `[C, N_patch, T, B]` 给出时，按帧做 BEV，不再把单帧复制到时间轴
* `frame_valid` 为 `[T,B]` Bool/0-1，默认全有效；当前帧必须有效，有效时间戳须
  严格递增。缺失历史内容在投影前清除，历史全缺时只用当前帧进行融合。
* 返回 `plan_bev`、`occupancy` `[3, grid, B]`、`lane_tokens`、`object_tokens`、
  `light_tokens`、`bev_all`（就是 `plan_bev`）、以及可选的 `traj_queries`

5 维相机特征没有时间轴时只算当前帧再沿时间复制。6 维输入每一帧各自走主干。
"""
function _shared_frame_bev(m::E2EPipeline, cam_feat, cam_content_weights, B::Int)
    cam_kv = m.kv_generator(cam_feat)
    return m.spatial(m.shared_query(cam_kv, cam_content_weights), cam_kv)
end

function _stack_time(frames, B::Int)
    C, grid, _ = size(frames[1])
    shaped = map(frame -> reshape(frame, C, grid, 1, B), frames)
    return cat(shaped...; dims = 3)
end

function _aux_from_bev(m::E2EPipeline, plan_bev, sdmap_feat, with_queries::Bool)
    traj_queries = if with_queries
        heatmap_feat = m.heatmap_module(plan_bev, sdmap_feat)
        m.multimodal_traj(m.heatmap_spatial(heatmap_feat, plan_bev))
    else
        nothing
    end
    return (
        plan_bev = plan_bev,
        occupancy = m.aux.occupancy(plan_bev),
        lane_tokens = m.aux.lane(plan_bev),
        object_tokens = m.aux.object(plan_bev),
        light_tokens = m.aux.light(plan_bev),
        traj_queries = traj_queries,
        bev_all = plan_bev,
    )
end

function plan_features(
    m::E2EPipeline,
    cam_feat::AbstractArray,
    cam_content_weights::AbstractArray,
    egopose::AbstractArray,
    timestamp::AbstractArray,
    sdmap_feat::AbstractArray;
    video_tokens::Union{Nothing,AbstractArray} = nothing,
    with_queries::Bool = true,
    frame_valid = nothing,
)
    ndims(egopose) == 4 && size(egopose)[1:2] == (4, 4) ||
        throw(DimensionMismatch("egopose must have shape 4×4×T×B"))
    T = size(egopose, 3)
    B = size(egopose, 4)
    T >= 2 || throw(DimensionMismatch("时序融合需要至少 2 帧，收到 T = $T"))
    valid = _validated_frame_mask(egopose, frame_valid, T, B)
    _validate_frame_times(timestamp, valid)
    bev_stack = if video_tokens === nothing
        ndims(cam_feat) in (5, 6) || throw(
            DimensionMismatch(
                "cam_feat 必须是 [W,H,C,N,B] 或 [W,H,C,N,T,B]，收到 $(ndims(cam_feat)) 维",
            ),
        )
        size(cam_feat, ndims(cam_feat)) == B ||
            throw(DimensionMismatch("camera and ego pose batch sizes differ"))
        C = m.embed_dim
        grid = ngrid(m.geom)
        if ndims(cam_feat) == 5
            all(isfinite, cam_feat) && all(isfinite, cam_content_weights) ||
                throw(ArgumentError("current camera features and weights must be finite"))
            bev = _shared_frame_bev(m, cam_feat, cam_content_weights, B)
            repeat(reshape(bev, C, grid, 1, B), 1, 1, T, 1)
        else
            size(cam_feat, 5) == T || throw(
                DimensionMismatch("相机时间长度 $(size(cam_feat, 5)) 与 egopose 的 T = $T 不符"),
            )
            ndims(cam_content_weights) == 4 ||
                throw(DimensionMismatch("temporal camera weights must have shape [N_kv, grid, T, B]"))
            size(cam_content_weights)[3:4] == (T, B) || throw(
                DimensionMismatch(
                    "cam_content_weights 后两轴应为 (T, B) = ($T, $B)，收到 $(size(cam_content_weights)[3:4])",
                ),
            )
            frames = [
                _shared_frame_bev(
                    m,
                    _finite_valid_values(cam_feat[:, :, :, :, t, :],
                        reshape(valid[t:t, :], 1, 1, 1, 1, B), "camera frame"),
                    _finite_valid_values(cam_content_weights[:, :, t, :],
                        reshape(valid[t:t, :], 1, 1, B), "camera content weights"),
                    B,
                ) for t = 1:T
            ]
            _stack_time(frames, B)
        end
    else
        ndims(video_tokens) == 4 || throw(
            DimensionMismatch("video_tokens 必须是 [C, N_patch, T, B]，收到 $(ndims(video_tokens)) 维"),
        )
        size(video_tokens, 4) == B ||
            throw(DimensionMismatch("video and ego pose batch sizes differ"))
        size(video_tokens, 3) == T || throw(
            DimensionMismatch("视频帧数 $(size(video_tokens, 3)) 与 egopose 的 T = $T 不符"),
        )
        size(egopose, 4) == B ||
            throw(DimensionMismatch("egopose batch $(size(egopose, 4)) ≠ 视频 batch $B"))
        safe_video = _finite_valid_values(video_tokens, reshape(valid, 1, 1, T, B), "video tokens")
        encoded = m.fast.video(safe_video)
        frames = [m.spatial(m.video_query(B), encoded[:, :, t, :]) for t = 1:T]
        _stack_time(frames, B)
    end

    plan_bev = m.temporal_transformer(
        m.temporal_kv(bev_stack, egopose, timestamp; frame_valid = valid);
        frame_valid = valid,
    )
    return _aux_from_bev(m, plan_bev, sdmap_feat, with_queries)
end

"""
    scene_encoding(m, feats, agent_feats, static_feats, tfl_feats, sdmap_feat;
                   kinematics=nothing)

场景条件。`kinematics` 为 `[embed_dim, 1, B]` 时写入 `encoding["kinematics"]`，
速度场和动作头都会读到它。
"""
function scene_encoding(
    m::E2EPipeline,
    feats,
    agent_feats,
    static_feats,
    tfl_feats,
    sdmap_feat;
    kinematics = nothing,
)
    enc = m.flow_model.encoder(
        Dict(
            "agents" => agent_feats,
            "statics" => static_feats,
            "bev_all" => feats.bev_all,
            "traffic_lights" => tfl_feats,
            "sdmap" => sdmap_feat,
        ),
    )
    kinematics === nothing || (enc["kinematics"] = kinematics)
    return enc
end

"""
    latest_driving_state(history, velocity, theta, mask)

Extract CPU inference initial states `[x,y,heading,speed]` from the latest valid
history entry in each sample. Padded entries, including NaNs, are never read.
Velocity is a world-frame XY vector; its magnitude is the forward-only speed.
An unknown (entirely masked) state is rejected rather than invented as zero.
"""
function latest_driving_state(history, velocity, theta, mask)
    ndims(history) == 3 && size(history, 1) == 2 ||
        throw(DimensionMismatch("history must have shape 2×N×B"))
    _, N, B = size(history)
    N > 0 && B > 0 || throw(ArgumentError("history must be nonempty"))
    size(velocity) == size(history) || throw(DimensionMismatch("velocity must match history"))
    size(theta) == (1, N, B) || throw(DimensionMismatch("theta must have shape 1×N×B"))
    size(mask) == (1, N, B) || throw(DimensionMismatch("mask must have shape 1×N×B"))
    all(v -> v == 0 || v == 1, mask) || throw(ArgumentError("mask must be binary"))
    states = map(1:B) do b
        valid = findall(>(0), vec(mask[1, :, b]))
        isempty(valid) && throw(ArgumentError("sample $b has no observed initial state; supply state0 explicitly"))
        i = last(valid)
        x, y, heading = history[1, i, b], history[2, i, b], theta[1, i, b]
        vx, vy = velocity[1, i, b], velocity[2, i, b]
        all(isfinite, (x, y, heading, vx, vy)) || throw(ArgumentError("latest valid state must be finite"))
        Float32[x, y, heading, hypot(vx, vy)]
    end
    return reduce(hcat, states)
end

function _kinematics_token(m::E2EPipeline, history, velocity, theta, mask, B, ref)
    if history === nothing
        return _like(ref, zeros(Float32, m.embed_dim, 1, B))
    end
    (velocity === nothing || theta === nothing || mask === nothing) && throw(
        ArgumentError("给出 history 时必须同时给出 velocity、theta、hist_mask"),
    )
    return m.fast.kinematics(history, velocity, theta, mask)
end

"""
    (m::E2EPipeline)(cam_feat, cam_content_weights, egopose, timestamp, sdmap_feat,
                     agent_feats, static_feats, tfl_feats;
                     mode=:inference, ...)

* `:inference` / `:control` —— 一次动作解码，自行车滚成 `trajectory`。不调用 ODE。
  `reason=true` 时先出 `reason_logits`，再用该类的嵌入条件化动作。
* `:flow` —— 原来的 Flow Matching 采样，`method` 走共用积分器。
* `:train` —— 流匹配损失，需要 `gt_traj`。不算轨迹 query。
* `:imitate` —— 需要 `gt_actions`。默认是教师强制；`closed_loop=true` 时损失打在
  与 `:control` 相同的动作头上，不滚动轨迹。此兼容参数表示自由运行模仿，
  没有环境反馈；真正的模拟闭环见 `run_closed_loop`。

`audio_ids`、`route_ids` 缺省是「无警笛」和「直行」。`video_tokens` 给出时替换相机时间维。
`frame_valid[T,B]` 标记有效观测帧，最后一帧必须有效。控制轨迹优先采用显式
`state0[4,B]`，否则取运动历史最后有效位置/航向/速度；无历史时保留零状态默认值。
"""
function (m::E2EPipeline)(
    cam_feat::AbstractArray,
    cam_content_weights::AbstractArray,
    egopose::AbstractArray,
    timestamp::AbstractArray,
    sdmap_feat::AbstractArray,
    agent_feats::AbstractArray,
    static_feats::AbstractArray,
    tfl_feats::AbstractArray;
    gt_traj::Union{Nothing,AbstractArray} = nothing,
    gt_actions::Union{Nothing,AbstractArray} = nothing,
    mode::Symbol = :inference,
    n_steps::Int = 10,
    method::Symbol = :euler,
    rng::AbstractRNG = Random.default_rng(),
    video_tokens::Union{Nothing,AbstractArray} = nothing,
    history::Union{Nothing,AbstractArray} = nothing,
    velocity::Union{Nothing,AbstractArray} = nothing,
    theta::Union{Nothing,AbstractArray} = nothing,
    hist_mask::Union{Nothing,AbstractArray} = nothing,
    frame_valid::Union{Nothing,AbstractArray} = nothing,
    state0::Union{Nothing,AbstractArray} = nothing,
    audio_ids::Union{Nothing,AbstractVector{<:Integer}} = nothing,
    route_ids::Union{Nothing,AbstractVector{<:Integer},AbstractMatrix{<:Integer}} = nothing,
    reason::Bool = false,
    reason_target::Union{Nothing,AbstractVector{<:Integer}} = nothing,
    closed_loop::Bool = false,
)
    mode in (:train, :inference, :control, :flow, :imitate) || throw(
        ArgumentError("mode 只能是 :inference / :control / :flow / :train / :imitate，收到 $mode"),
    )
    fast = mode === :inference || mode === :control || mode === :imitate
    feats = plan_features(
        m,
        cam_feat,
        cam_content_weights,
        egopose,
        timestamp,
        sdmap_feat;
        video_tokens = video_tokens,
        frame_valid = frame_valid,
        with_queries = fast,
    )
    B = size(agent_feats, 3)
    kinematics = _kinematics_token(m, history, velocity, theta, hist_mask, B, agent_feats)
    encoding = scene_encoding(
        m,
        feats,
        agent_feats,
        static_feats,
        tfl_feats,
        sdmap_feat;
        kinematics = kinematics,
    )
    base = Dict{String,Any}(
        "plan_bev" => feats.plan_bev,
        "occupancy" => feats.occupancy,
        "lane_tokens" => feats.lane_tokens,
        "object_tokens" => feats.object_tokens,
        "light_tokens" => feats.light_tokens,
    )
    feats.traj_queries === nothing || (base["traj_queries"] = feats.traj_queries)

    if mode === :train
        gt_traj === nothing && throw(ArgumentError("mode = :train 时必须提供 gt_traj"))
        loss, v_pred, v_target = flow_matching_loss(m.flow_model, encoding, gt_traj; rng = rng)
        base["flow_loss"] = loss
        base["v_pred"] = v_pred
        base["v_target"] = v_target
        return base
    elseif mode === :flow
        traj = unnormalize_xy(
            sample_posterior(
                m.flow_model,
                encoding,
                B;
                n_steps = n_steps,
                method = method,
                rng = rng,
            ),
        )
        base["trajectory"] = traj
        base["traj_short"] = traj[:, 1:m.flow_model.traj_len, :]
        base["traj_long"] = traj[:, (m.flow_model.traj_len+1):end, :]
        return base
    end

    aids = audio_ids === nothing ? fill(1, B) : audio_ids
    rids = route_ids === nothing ? fill(1, B) : route_ids
    ctx = assemble_policy_context(
        encoding,
        feats.traj_queries,
        m.fast.route(rids),
        m.fast.audio(aids),
    )
    reason_logits = nothing
    reason_ids = nothing
    if reason
        reason_logits = m.fast.reason(ctx)
        reason_ids = mode === :imitate ? reason_target : class_ids(reason_logits)
        reason_ids === nothing &&
            throw(ArgumentError("reason=true 的 :imitate 必须提供 reason_target"))
    end
    if mode === :imitate
        gt_actions === nothing && throw(ArgumentError("mode = :imitate 时必须提供 gt_actions"))
        if closed_loop
            pred = m.fast.actions(ctx; reason_ids = reason_ids)
            size(pred) == size(gt_actions) || throw(
                DimensionMismatch(
                    "gt_actions $(size(gt_actions)) ≠ 动作头 $(size(pred))",
                ),
            )
            base["actions"] = pred
            base["action_loss"] = mean((pred .- gt_actions) .^ 2)
        else
            base["action_loss"] = action_chunk_loss(
                m.fast.actions,
                ctx,
                gt_actions;
                reason_ids = reason_ids,
                reason_logits = reason_logits,
                reason_target = reason_target,
            )
        end
        reason && (base["reason_logits"] = reason_logits)
        return base
    end

    actions = m.fast.actions(ctx; reason_ids = reason_ids)
    initial = state0 === nothing && history !== nothing ?
              latest_driving_state(history, velocity, theta, hist_mask) : state0
    rolled = rollout_actions(
        actions;
        kinematics = BicycleKinematics(; dt = m.dt, wheelbase = m.wheelbase),
        state0 = initial,
    )
    base["actions"] = actions
    base["initial_state"] = initial === nothing ? zeros(Float32, 4, B) : initial
    base["heading"] = rolled.heading
    base["speed"] = rolled.speed
    base["trajectory"] = rolled.xy
    base["traj_short"] = rolled.xy[:, 1:m.flow_model.traj_len, :]
    base["traj_long"] = rolled.xy[:, (m.flow_model.traj_len+1):end, :]
    reason && (base["reason_logits"] = reason_logits)
    return base
end

"""
    DrivingBatch

四条合成驾驶样本叠成的一次前向输入：两条跟车、一次左变道、一次右变道。
`gt_actions` 是 `[2, H, B]`，`gt_xy` 由同一套后轴运动学生成。
"""
struct DrivingBatch
    cam_feat
    cam_content_weights
    egopose
    timestamp
    sdmap_feat
    agent_feats
    static_feats
    tfl_feats
    history
    velocity
    theta
    hist_mask
    route_ids::Vector{Int}
    gt_actions
    gt_xy
    kinds::Vector{Symbol}
end

"跟车：转角为 0，加速度把间隙拉向 15 m 并对齐前车速度。"
function _follow_accel(gap::Real, v_ego::Real, v_lead::Real)
    a = 0.15f0 * (Float32(gap) - 15.0f0) + 0.2f0 * (Float32(v_lead) - Float32(v_ego))
    return clamp(a, -1.5f0, 1.5f0)
end

"变道：前半程保持 `δ`，后半程回正，纵向加速度为 0。左正右负。"
function _lane_change_actions(δ::Real, horizon::Int)
    half = horizon ÷ 2
    half >= 1 || throw(ArgumentError("动作地平线至少为 2，收到 $horizon"))
    steer = vcat(fill(Float32(δ), half), zeros(Float32, horizon - half))
    return vcat(reshape(steer, 1, horizon), zeros(Float32, 1, horizon))
end

function _follow_actions(accel::Real, horizon::Int)
    return vcat(zeros(Float32, 1, horizon), fill(Float32(accel), 1, horizon))
end

"""
    synthetic_driving_batch(pipe; rng=Random.default_rng()) -> DrivingBatch

按 `pipe` 的相机数、栅格、嵌入维和动作长度造 4 条确定性场景。
`rng` 不参与采样，相机和交通参与者是场景常数，避免模型去记噪声。
"""
function synthetic_driving_batch(pipe::E2EPipeline; rng::AbstractRNG = Random.default_rng())
    rng isa AbstractRNG || throw(ArgumentError("rng 必须是 AbstractRNG"))
    C = pipe.embed_dim
    C >= 3 || throw(ArgumentError("合成场景需要 embed_dim ≥ 3，收到 $C"))
    N_cam = pipe.kv_generator.num_cameras
    Cin = pipe.kv_generator.in_channels
    W, H = pipe.kv_generator.pos_cache === nothing ? (2, 2) : size(pipe.kv_generator.pos_cache)[1:2]
    grid = ngrid(pipe.geom)
    T_hist = pipe.flow_model.encoder.num_temporal_frames
    N_sd = size(pipe.flow_model.encoder.sdmap_query.weight, 2)
    horizon = pipe.fast.actions.action_len
    T = 2
    B = 4
    # 间隙、自车速度、前车速度、横向偏移、路线、种类
    gaps = Float32[25, 8, 20, 20]
    v_egos = Float32[10, 12, 10, 10]
    v_leads = Float32[10, 10, 10, 10]
    lats = Float32[0, 0, 3.5, -3.5]
    routes = [1, 1, 2, 3]
    kinds = [:follow, :follow, :lane_left, :lane_right]
    accels = ntuple(b -> _follow_accel(gaps[b], v_egos[b], v_leads[b]), B)
    actions = map(1:B) do b
        kinds[b] === :follow ? _follow_actions(accels[b], horizon) :
        _lane_change_actions(lats[b] > 0 ? 0.15f0 : -0.15f0, horizon)
    end
    gt_actions = cat((reshape(a, 2, horizon, 1) for a in actions)...; dims = 3)
    state0 = vcat(
        zeros(Float32, 1, B),
        zeros(Float32, 1, B),
        zeros(Float32, 1, B),
        reshape(v_egos, 1, B),
    )
    gt_xy = rollout_actions(
        gt_actions;
        kinematics = BicycleKinematics(; dt = pipe.dt, wheelbase = pipe.wheelbase),
        state0 = state0,
    ).xy

    cam = zeros(Float32, W, H, Cin, N_cam, B)
    codes = (gaps[1] / 50.0f0, gaps[2] / 50.0f0, 0.5f0, -0.5f0)
    for b = 1:B
        cam[:, :, 1, :, b] .= codes[b]
    end
    nkv = W * H * N_cam
    weights = fill(1.0f0 / Float32(nkv), nkv, grid, B)
    eye = reshape(Matrix{Float32}(I, 4, 4), 4, 4, 1, 1)
    egopose = repeat(eye, 1, 1, T, B)
    timestamp = repeat(reshape(Float32.(1:T) .* 1.0f5, T, 1), 1, B)
    sdmap = zeros(Float32, C, N_sd, B)
    sdmap[1, 1, :] .= Float32.(routes)
    agents = zeros(Float32, C, T_hist, B)
    for b = 1:B
        agents[1, :, b] .= gaps[b] / 50.0f0
        agents[2, :, b] .= lats[b] / 10.0f0
        agents[3, :, b] .= v_leads[b] / 20.0f0
    end
    statics = zeros(Float32, C, T_hist, B)
    tfl = zeros(Float32, C, T_hist, B)
    N_h = 4
    steps = reshape(Float32.(0:(N_h-1)), 1, N_h, 1)
    hist_x = .-reshape(v_egos, 1, 1, B) .* (Float32(N_h - 1) .- steps) .* pipe.dt
    history = vcat(hist_x, zeros(Float32, 1, N_h, B))
    velocity = vcat(repeat(reshape(v_egos, 1, 1, B), 1, N_h, 1), zeros(Float32, 1, N_h, B))
    theta = zeros(Float32, 1, N_h, B)
    hist_mask = ones(Float32, 1, N_h, B)
    return DrivingBatch(
        cam,
        weights,
        egopose,
        timestamp,
        sdmap,
        agents,
        statics,
        tfl,
        history,
        velocity,
        theta,
        hist_mask,
        routes,
        gt_actions,
        gt_xy,
        kinds,
    )
end

function _call_batch(model::E2EPipeline, batch::DrivingBatch; mode::Symbol = :control, kwargs...)
    return model(
        batch.cam_feat,
        batch.cam_content_weights,
        batch.egopose,
        batch.timestamp,
        batch.sdmap_feat,
        batch.agent_feats,
        batch.static_feats,
        batch.tfl_feats;
        history = batch.history,
        velocity = batch.velocity,
        theta = batch.theta,
        hist_mask = batch.hist_mask,
        route_ids = batch.route_ids,
        # Supervision never crosses the inference boundary.
        gt_actions = mode === :imitate ? batch.gt_actions : nothing,
        mode = mode,
        kwargs...,
    )
end

"""
    predict_controls(model, batch) -> Dict

`mode=:control` 的开环推理。调用方在比较前应 `Flux.testmode!`。
"""
predict_controls(model::E2EPipeline, batch::DrivingBatch) =
    _call_batch(model, batch; mode = :control)

"""
    imitate_step!(model, batch, opt_state) -> loss

自由运行模仿一步：梯度走与推理相同的动作头，再用 `opt_state` 更新。
这里没有环境反馈；真正的模拟闭环由 `run_closed_loop` 每步重新观测。
"""
function imitate_step!(model::E2EPipeline, batch::DrivingBatch, opt_state)
    Flux.trainmode!(model)
    loss, grads = Flux.withgradient(model) do current
        _call_batch(current, batch; mode = :imitate, closed_loop = true)["action_loss"]
    end
    value = loss isa Number ? loss : only(loss)
    isfinite(value) || throw(ErrorException("training produced a non-finite loss"))
    Flux.update!(opt_state, model, grads[1])
    return Float32(value)
end

"""
    fit_scenarios!(model, batch; steps=8, lr=1e-2) -> Vector

用 Adam 在这一个 batch 上过拟合。返回每步损失。`include` 本身不会调用它。
"""
function fit_scenarios!(model::E2EPipeline, batch::DrivingBatch; steps::Int = 8, lr::Real = 1.0f-2)
    steps > 0 || throw(ArgumentError("steps 必须为正，收到 $steps"))
    isfinite(lr) && lr > 0 || throw(ArgumentError("lr 必须为有限正数，收到 $lr"))
    opt_state = Flux.setup(Flux.Adam(Float32(lr)), model)
    losses = Vector{Float32}(undef, steps)
    for step = 1:steps
        losses[step] = imitate_step!(model, batch, opt_state)
    end
    return losses
end

"固定场景过拟合时关掉 Dropout，否则同一条样本每次前向都不一样。"
function _silence_dropout(model)
    # `fmap` 只碰到叶子。Dropout 本身要当成叶子换掉，否则 p 还是 0.1。
    return Flux.fmap(model; exclude = layer -> layer isa Dropout) do layer
        layer isa Dropout ? Dropout(0.0f0) : layer
    end
end

"""
    local_driving_pipeline(; rng=Random.default_rng()) -> E2EPipeline

跟车和变道过拟合用的浅层网络：`embed_dim=16`，栅格 `4×2`，1 路相机，
空间层 `(1,1,1)`，时序自注意力 1 层，动作地平线 8。Dropout 已关掉。
"""
function local_driving_pipeline(; rng::AbstractRNG = Random.default_rng())
    geom = BEVGeometry(
        bev_h = 4,
        bev_w = 2,
        xbound = (-4.0f0, 4.0f0),
        ybound = (-2.0f0, 2.0f0),
    )
    pipe = E2EPipeline(;
        geom = geom,
        heatmap_geom = BEVGeometry(bev_h = 2, bev_w = 2),
        in_channels = 4,
        embed_dim = 16,
        num_cameras = 1,
        num_ref = 2,
        num_dlp = 2,
        traj_len = 4,
        path_len = 4,
        flow_layers = 1,
        nhead = 2,
        ffn_dim = 32,
        num_sdmap = 2,
        num_temporal_frames = 4,
        n_lane = 2,
        n_object = 2,
        n_light = 1,
        spatial_layers = (1, 1, 1),
        temporal_layers = 1,
        kin_feat_dim = 8,
        feat_size = (2, 2),
        dt = 0.2f0,
        wheelbase = 2.7f0,
        rng = rng,
    )
    return _silence_dropout(pipe)
end

"""
    train_driving!(model, batch; steps=8, lr=5e-4) -> NamedTuple
    train_driving!(; steps=8, lr=5e-4, rng) -> NamedTuple

本地训练入口。给定模型和 batch 时只跑 [`fit_scenarios!`](@ref)；
缺省时建 [`local_driving_pipeline`](@ref) 和 [`synthetic_driving_batch`](@ref)。
返回 `(; model, batch, losses)`。`include` 不会调用它。

浅层网上 `1e-2` 会把动作打飞，这里默认 `5e-4`。
"""
function train_driving!(
    model::E2EPipeline,
    batch::DrivingBatch;
    steps::Int = 8,
    lr::Real = 5.0f-4,
)
    losses = fit_scenarios!(model, batch; steps = steps, lr = lr)
    return (; model, batch, losses)
end

function train_driving!(;
    steps::Int = 8,
    lr::Real = 5.0f-4,
    rng::AbstractRNG = Random.default_rng(),
)
    model = local_driving_pipeline(; rng = rng)
    batch = synthetic_driving_batch(model; rng = rng)
    return train_driving!(model, batch; steps = steps, lr = lr)
end

"""
    infer_driving(model, batch) -> Dict

推理入口。先切到 `testmode`，再走 `mode=:control`。
结果里有 `actions` 和自行车滚出的 `trajectory`。
"""
function infer_driving(model::E2EPipeline, batch::DrivingBatch)
    Flux.testmode!(model)
    return predict_controls(model, batch)
end

"与 `:control` 相同的条件序列。在 `testmode` 下调用，结果对这一个 batch 是固定的。"
function _policy_context(m::E2EPipeline, batch::DrivingBatch)
    feats = plan_features(
        m,
        batch.cam_feat,
        batch.cam_content_weights,
        batch.egopose,
        batch.timestamp,
        batch.sdmap_feat,
    )
    B = size(batch.agent_feats, 3)
    kinematics = _kinematics_token(
        m,
        batch.history,
        batch.velocity,
        batch.theta,
        batch.hist_mask,
        B,
        batch.agent_feats,
    )
    encoding = scene_encoding(
        m,
        feats,
        batch.agent_feats,
        batch.static_feats,
        batch.tfl_feats,
        batch.sdmap_feat;
        kinematics = kinematics,
    )
    return assemble_policy_context(
        encoding,
        feats.traj_queries,
        m.fast.route(batch.route_ids),
        m.fast.audio(fill(1, B)),
    )
end

"""
    fit_tracking!(model, batch; steps=250, lr=1e-2, steer_weight=1) -> Vector

只更新动作头里的场景残差，让开环轨迹贴上真值。残差读的是 ego、旁车和路线，
这三格把两条跟车和左右变道分开。场景编码在 `testmode` 下算一次，不再更新。
"""
function fit_tracking!(
    model::E2EPipeline,
    batch::DrivingBatch;
    steps::Int = 250,
    lr::Real = 1.0f-2,
    steer_weight::Real = 1,
)
    steps > 0 || throw(ArgumentError("steps 必须为正，收到 $steps"))
    isfinite(lr) && lr > 0 || throw(ArgumentError("lr 必须为有限正数，收到 $lr"))
    isfinite(steer_weight) && steer_weight > 0 ||
        throw(ArgumentError("steer_weight 必须为有限正数，收到 $steer_weight"))
    Flux.testmode!(model)
    ctx = _policy_context(model, batch)
    weight = reshape(Float32[steer_weight, 1], 2, 1, 1)
    # 只动这条残差。注意力输出当固定偏置，残差去补每条场景自己的转角和加速度。
    opt_state = Flux.setup(Flux.Adam(Float32(lr)), model.fast.actions.context_skip)
    losses = Vector{Float32}(undef, steps)
    for step = 1:steps
        loss, grads = Flux.withgradient(model.fast.actions) do dec
            mean((weight .* (dec(ctx) .- batch.gt_actions)) .^ 2)
        end
        value = loss isa Number ? loss : only(loss)
        isfinite(value) || throw(ErrorException("training produced a non-finite loss"))
        Flux.update!(opt_state, model.fast.actions.context_skip, grads[1].context_skip)
        losses[step] = Float32(value)
    end
    return losses
end

"""
    MultiTaskLoss(; flow_weight=1f0, planning_weight=1f0, bev_weight=0.1f0)

多任务损失的加权内核：`l(flow_loss, planning_loss, bev_loss)`。三项都由调用方
按自己的监督信号算好后传入，损失结构与模型输出之间不再有隐式耦合 ——
原实现直接从 forward 的输出 Dict 里取键，而其中两项对应的键根本不存在，
那两个权重永远不会生效。

配套的两个常用项：[`planning_l2`]、[`bev_l2_regularizer`]。
"""
struct MultiTaskLoss
    flow_weight::Float32
    planning_weight::Float32
    bev_weight::Float32
end

MultiTaskLoss(;
    flow_weight::Real = 1.0f0,
    planning_weight::Real = 1.0f0,
    bev_weight::Real = 0.1f0,
) = MultiTaskLoss(Float32(flow_weight), Float32(planning_weight), Float32(bev_weight))

(l::MultiTaskLoss)(flow_loss, planning_loss = 0.0f0, bev_loss = 0.0f0) =
    l.flow_weight * flow_loss + l.planning_weight * planning_loss + l.bev_weight * bev_loss

"轨迹回归的均方误差，`pred` 与 `target` 同为 `[2, Seq, B]`。"
function planning_l2(pred::AbstractArray, target::AbstractArray)
    size(pred) == size(target) ||
        throw(DimensionMismatch("pred $(size(pred)) 与 target $(size(target)) 形状不一致"))
    return mean((pred .- target) .^ 2)
end

"BEV 特征的 L2 正则项，抑制特征爆炸。"
bev_l2_regularizer(bev::AbstractArray) = mean(bev .^ 2)

include("offline_driving.jl")
include("offline_policy.jl")
include("visual_interface.jl")
include("visual_policy.jl")
include("carla_bridge.jl")
include("carla_tools.jl")
include("carla_route.jl")
include("carla_recovery.jl")
include("carla_control_contract.jl")
include("spatial_policy.jl")
include("carla_right_audit.jl")
export audit_curve_episode!
include("camera_normalization.jl")
export normalize_camera_contrast,ContrastNormalizedPolicy,policy_network_image
include("carla_feedback.jl")
export feedback_driver,feedback_episode!
export RoadFeatureGate,spatial_gate_policy,load_curve_data
export static_contract_control,limited_contract_control,teacher_information,collect_control_contract!,load_control_dataset
export RecoveryFrame,start_recovery,reset_recovery!,step_recovery!,recovery_teacher,rollout_recovery!,run_recovery!,collect_recovery!,balanced_recovery_data
export RouteObservation, route_observation, start_route_carla, reset_route!, step_route!,
       run_route_episode!, collect_route!, load_route_dataset, intervene_image, route_policy_control

end # module JuliaFunE2E
