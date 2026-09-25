"""
    JuliaFunE2E

BEV Transformer 端到端自动驾驶感知 + 规划栈的统一实现。

本模块合并了 `e2e/` 目录下原有的 12 个 Pluto notebook。原 notebook 中同一批
struct 最多被复制 5 份（`BEVQueryGenerator` 出现在 5 个文件里），彼此已经出现
语义漂移：一份修好的问题在另一份里仍然存在。此处保留每个模块唯一一份实现，
并修掉交叉比对中确认的缺陷。

## 数据流

```
相机 8 路特征 [W,H,512,N_cam,B]
  │ Stage 1  KVGenerator (512→256)
  ▼ Camera KV [256, W·H·N_cam, B]
  │ Stage 2  BEV Query 生成 (内容驱动 / 可学习)
  ▼ RefPath | LD | OD Query  各 [256, bev_h·bev_w, B]
  │ Stage 3  SpatialTransformer (1-3-3, cross-attn 查询 Camera KV)
  ▼ 三路 BEV 特征
  │ Stage 4  TemporalKVGenerator (角点几何 PE + 多尺度时间 PE)
  ▼ Temporal KV [256, 3·grid·T, B]
  │ Stage 5  TemporalTransformer (0-3-3, 两阶段时序融合)
  ▼ Plan BEV | LD BEV | OD BEV
  │ Stage 6  BEVHeatmapFusionModule (BEV × SD Map)
  │ Stage 7  MultimodalTrajectoryModel (RefPath × DLP 笛卡尔积)
  │ Stage 8  FlowTrajModel (Flow Matching 规划头)
  ▼ 轨迹 [2, traj_len+path_len, B]
```

## 约定

* 张量一律 Flux 风格 `[特征, 序列, 批次]`，元素类型 `Float32`。
* **BEV 几何**：`x`（纵向）对应 `bev_h` 轴，`y`（横向）对应 `bev_w` 轴；
  BEV 序列按 **w-fastest** 展平，即 `s = i_w + (i_h - 1) * bev_w`。
  全部位置编码、时序 KV、heatmap reshape 共用这一套约定，由 [`BEVGeometry`]
  统一派生，调用方不能再各自传入互相矛盾的 `meter_per_pixel`。
* 本模块**只定义**模型与损失内核，`include` 不产生任何副作用：没有训练循环、
  没有打印、没有未设种子的随机张量。需要随机性的函数一律接受 `rng` 参数。
* 所有构造 tensor 的路径均无 `setindex!`，可以安全出现在 Zygote 计算图中。

## 用法

```julia
include("e2e_final.jl")
using .JuliaFunE2E
```
"""
module JuliaFunE2E

using Flux
using Flux: glorot_uniform, Dense, Chain, Conv, Dropout, LayerNorm, BatchNorm, Embedding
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

Fraction of batch samples whose displacement error exceeds `threshold`.
`metric` is `:fde` (default — standard trajectory-prediction miss rate on
[`final_displacement_error`](@ref)) or `:ade` (on
[`average_displacement_error`](@ref)).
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
    return Float32(count(>(thr), err) / length(err))
end

"""
    along_track_error(pred, target) -> Vector{Float32}

Mean absolute along-track error: projection of `pred − target` onto the GT
path tangent (from previous GT point; `+x` if the segment is degenerate).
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
        for t = 1:Tlen
            # GT tangent from previous sample (or next if t==1 singleton handled below)
            if Tlen == 1
                ux, uy = 1.0f0, 0.0f0
            elseif t == 1
                dx = target[1, 2, b] - target[1, 1, b]
                dy = target[2, 2, b] - target[2, 1, b]
                n = hypot(dx, dy)
                ux, uy = n < 1.0f-8 ? (1.0f0, 0.0f0) : (dx / n, dy / n)
            else
                dx = target[1, t, b] - target[1, t - 1, b]
                dy = target[2, t, b] - target[2, t - 1, b]
                n = hypot(dx, dy)
                ux, uy = n < 1.0f-8 ? (1.0f0, 0.0f0) : (dx / n, dy / n)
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

function (mha::MultiHeadCrossAttention)(
    tgt::AbstractArray,
    src::AbstractArray,
    tgt_pos = nothing,
    src_pos = nothing;
    return_attn::Bool = false,
)
    D, N_q, B = size(tgt)
    N_k = size(src, 2)

    query_in = tgt_pos === nothing ? tgt : tgt .+ tgt_pos
    key_in = src_pos === nothing ? src : src .+ src_pos

    Q = split_heads(mha.q_proj(query_in), mha.head_dim, mha.nhead)
    K = split_heads(mha.k_proj(key_in), mha.head_dim, mha.nhead)
    V = split_heads(mha.v_proj(src), mha.head_dim, mha.nhead)

    # [N_k, N_q, nhead*B]，在 N_k 轴归一化 —— 每个 query 对所有 key 的权重和为 1
    scores = batched_mul(batched_adjoint(K), Q) .* mha.scale
    attn = softmax(scores, dims = 1)

    out = merge_heads(batched_mul(V, mha.attn_drop(attn)), mha.head_dim, mha.nhead, N_q, B)
    final_out = mha.out_drop(mha.out_proj(out))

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
    src_pos = nothing,
)
    x = l.norm1(tgt .+ l.attn(tgt, src, tgt_pos, src_pos))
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

function (m::TemporalKVGenerator)(
    bev_feat::AbstractArray,
    egopose::AbstractArray,
    timestamp::AbstractArray,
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

    # ── 空间编码：角点经各帧位姿变换 ──
    grid = _like(bev_feat, _corner_grid(g))                       # [4, (W+1)(H+1)]
    pose = reshape(egopose, 4, 4, T * B)
    xyzw = batched_mul(pose, repeat(reshape(grid, 4, :, 1), 1, 1, T * B))
    xy = reshape(xyzw[1:2, :, :], 2, W + 1, H + 1, T, B)

    corners = cat(
        xy[:, 1:W, 1:H, :, :],          # top-left
        xy[:, 2:(W+1), 1:H, :, :],    # top-right
        xy[:, 1:W, 2:(H+1), :, :],    # bottom-left
        xy[:, 2:(W+1), 2:(H+1), :, :],  # bottom-right
        dims = 1,
    )                                                              # [8, W, H, T, B]
    ego_xy = repeat(reshape(egopose[1:2, 4, :, :], 2, 1, 1, T, B), 1, W, H, 1, 1)
    spatial_enc = cat(corners, ego_xy, dims = 1)                   # [10, W, H, T, B]

    # ── 时间编码：相对当前帧的时间差 ──
    time_sec = timestamp .* m.timestamp_scale
    delta_t = time_sec .- time_sec[T:T, :]
    time_enc = temporal_position_encoding(delta_t, m.kernels)      # [6, T, B]
    time_enc = repeat(reshape(time_enc, 6, 1, 1, T, B), 1, W, H, 1, 1)

    # ── 融合并做残差 ──
    pe = m.mlp_3blocks(reshape(cat(spatial_enc, time_enc, dims = 1), 16, :))
    feat = reshape(bev_feat, m.embed_dim, W, H, T, B) .+ reshape(pe, m.embed_dim, W, H, T, B)
    out = m.mlp_2blocks(reshape(feat, m.embed_dim, :))
    return reshape(out, m.embed_dim, W * H * T, B)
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

function _temporal_stage(query, memory, cross, selfs, ffns, norms)
    x = norms[1](query .+ first(cross(query, memory, memory)))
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

function (m::TemporalTransformer)(key_value::AbstractArray)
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

    kv = reshape(key_value, C, N, T, B)
    query = kv[:, :, end, :]
    memory = reshape(kv[:, :, 1:(end-1), :], C, N * (T - 1), B)

    out_1 = _temporal_stage(query, memory, m.cross_attn_1, m.self_attn_1, m.ffn_1, m.norm_1)
    return _temporal_stage(out_1, memory, m.cross_attn_2, m.self_attn_2, m.ffn_2, m.norm_2)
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
key_padding_mask(mask::AbstractArray) =
    reshape(permutedims(mask, (2, 1, 3)), size(mask, 2), 1, 1, size(mask, 3)) .> 0

function (m::TransformerEncoderLayer)(x::AbstractArray; mask = nothing)
    attn_mask = mask === nothing ? nothing : key_padding_mask(mask)
    x = m.norm1(x .+ first(m.mha(x, x, x; mask = attn_mask)))
    return m.norm2(x .+ m.ffn(x))
end

"""
    TrajectoryEncoder(; use_v=true, use_theta=true, feat_dim=64, out_dim=256,
                        nheads=8, dim_feedforward=256, dt=0.2f0)

历史轨迹编码，五个阶段：
1. 分别用 MLP 编码位置 `[2]`、速度 `[2]`、航向角 `[1]`，拼成 `d_model` 维；
2. 按 mask 算出各样本的有效长度，生成连续时间步 `t_i = -dt*(n-1) + i*dt`
   并投影相加；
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
    indices = reshape(Float32.(1:N), 1, N, 1)
    last_valid = max.(maximum(indices .* (mask .> 0); dims = 2), 1.0f0)
    return (-dt .* (last_valid .- indices)) .* mask
end

function (m::TrajectoryEncoder)(
    history::AbstractArray,
    velocity::AbstractArray,
    theta::AbstractArray,
    mask::AbstractArray,
)
    feats = [m.spatial_encoder(history)]
    m.use_v && push!(feats, m.velocity_encoder(velocity))
    m.use_theta && push!(feats, m.theta_encoder(theta))
    spatial_features = cat(feats..., dims = 1)

    t_emb = m.temporal_position_encoder(compute_temporal_positions(mask, m.dt))
    attn_out = m.transformer(spatial_features .+ t_emb; mask = mask)

    # Masked mean pooling：先按 mask 置零求和，再除以有效点数（下限 1 防除零）
    sum_features = sum(attn_out .* mask, dims = 2)
    valid_count = max.(sum(mask, dims = 2), 1.0f0)
    return m.final_encoder(sum_features ./ valid_count)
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

**修复**：原实现把切分写死成 `x[:, 1:10, :]` 和 `x[:, 11:40, :]`，与
`traj_len`/`path_len` 的配置脱钩。
"""
function flow_velocity(
    m::FlowTrajModel,
    x::AbstractArray,
    t::AbstractVector,
    encoding::AbstractDict,
)
    size(x, 2) == horizon(m) ||
        throw(DimensionMismatch("轨迹长度 $(size(x, 2)) ≠ traj_len + path_len = $(horizon(m))"))
    context_traj = cat(encoding["tfl"], encoding["bev"], encoding["sdmap"], dims = 2)
    context_path = cat(encoding["bev"], encoding["sdmap"], dims = 2)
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
    n_steps > 0 || throw(ArgumentError("n_steps 必须为正，收到 $n_steps"))
    method in (:euler, :heun, :midpoint, :rk4) ||
        throw(ArgumentError("method 必须是 :euler / :heun / :midpoint / :rk4，收到 $method"))
    ref = encoding["bev"]
    x = x0 === nothing ? _like(ref, randn(rng, Float32, 2, horizon(m), B)) : x0
    dt = 1.0f0 / n_steps
    for i = 0:(n_steps-1)
        t0 = Float32(i) * dt
        t = fill(t0, B)
        k1 = flow_velocity(m, x, t, encoding)
        if method === :euler
            x = x .+ k1 .* dt
        elseif method === :midpoint
            half = dt / 2.0f0
            mid = x .+ k1 .* half
            t_mid = fill(t0 + half, B)
            k2 = flow_velocity(m, mid, t_mid, encoding)
            x = x .+ k2 .* dt
        elseif method === :heun
            predictor = x .+ k1 .* dt
            t1 = fill(t0 + dt, B)
            k2 = flow_velocity(m, predictor, t1, encoding)
            x = x .+ (dt / 2.0f0) .* (k1 .+ k2)
        else  # :rk4
            half = dt / 2.0f0
            t_half = fill(t0 + half, B)
            t_end = fill(t0 + dt, B)
            k2 = flow_velocity(m, x .+ k1 .* half, t_half, encoding)
            k3 = flow_velocity(m, x .+ k2 .* half, t_half, encoding)
            k4 = flow_velocity(m, x .+ k3 .* dt, t_end, encoding)
            x = x .+ (dt / 6.0f0) .* (k1 .+ 2.0f0 .* k2 .+ 2.0f0 .* k3 .+ k4)
        end
    end
    return x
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
        μ = mean(rewards, dims = 2)
        sd = sqrt.(mean((rewards .- μ) .^ 2, dims = 2))
        return (rewards .- μ) ./ max.(sd, e)
    end
    throw(ArgumentError(
        "未知的归一化方式 $(mode)，可选 :positive / :minmax / :positive_normal / :zscore",
    ))
end

"""
    fpo_loss(v_pred, v_target, advantages) -> Float32

Flow Policy Optimization：`E[A(τ)·‖v_θ - u_t‖²]`。高奖励轨迹的 advantage 大，
网络更努力地去匹配它们的速度场；低奖励轨迹权重小，可以被偏离。

`advantages` 需能广播到 `v_pred` 的形状（通常是 `[1, 1, B]`）。
注意 rollout 阶段应当用 `Zygote.ignore` 包住 —— 它只提供奖励信号，梯度由这里的
重新采样路径给出，否则要存下 `n_steps × n_rollout` 次前向的中间状态。
"""
function fpo_loss(v_pred::AbstractArray, v_target::AbstractArray, advantages)
    size(v_pred) == size(v_target) ||
        throw(DimensionMismatch("v_pred $(size(v_pred)) 与 v_target $(size(v_target)) 形状不一致"))
    return mean(advantages .* mean((v_pred .- v_target) .^ 2, dims = (1, 2)))
end

# ═══════════════════════════════════════════════════════════════════════════
# 13. 顶层流水线
# ═══════════════════════════════════════════════════════════════════════════

"""
    E2EPipeline(; geom=BEVGeometry(), in_channels=512, embed_dim=256, num_cameras=8,
                  heatmap_geom=BEVGeometry(bev_h=20, bev_w=8), num_ref=10, num_dlp=6,
                  traj_len=10, path_len=30, flow_layers=6, nhead=4, feat_size=nothing)

Stage 1-8 的完整装配。三路分支（refpath / ld / od）各自拥有独立的
`SpatialTransformer` 与 `TemporalKVGenerator`，共享同一个 `TemporalTransformer`。

**修复**：
* 原 forward 里把特征维写死成 `256`，与构造参数 `out_channels` 脱钩，
  一改通道数就会 reshape 失败；这里统一用 `m.embed_dim`；
* Stage 4 → Stage 5 的交接：原实现 `cat(tkv_ref, tkv_ld, tkv_od, dims=2)` 让
  branch 成为最慢轴，而 `TemporalTransformer` 按「grid 最快、branch 次之、
  T 最慢」解释，于是 `T == 3` 时每个「时间步」恰好整好是一整路分支，切出来的
  plan/ld/od 实际上是 OD 分支的第 1/2/3 帧。这里显式在每个时间步内部交错；
* Stage 6 的 BEV 序列 → 图像排布走 [`bev_seq_to_spatial`]，与全局约定一致。
"""
struct E2EPipeline{K,RQ,LQ,OQ,S1,S2,S3,T1,T2,T3,TT,HM,HS,MT,FM}
    kv_generator::K
    refpath_query_gen::RQ
    ld_query_gen::LQ
    od_query_gen::OQ
    spatial_refpath::S1
    spatial_ld::S2
    spatial_od::S3
    temporal_kv_refpath::T1
    temporal_kv_ld::T2
    temporal_kv_od::T3
    temporal_transformer::TT
    heatmap_module::HM
    heatmap_spatial::HS
    multimodal_traj::MT
    flow_model::FM
    geom::BEVGeometry
    embed_dim::Int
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
    feat_size::Union{Nothing,Tuple{Int,Int}} = nothing,
    rng::AbstractRNG = Random.default_rng(),
)
    grid = ngrid(geom)
    spatial() = SpatialTransformer(; embed_dim = embed_dim, nhead = nhead, ffn_dim = ffn_dim)
    temporal_kv() = TemporalKVGenerator(geom; embed_dim = embed_dim)
    return E2EPipeline(
        KVGenerator(;
            in_channels = in_channels,
            out_channels = embed_dim,
            num_cameras = num_cameras,
            feat_size = feat_size,
        ),
        ContentDrivenQueryGenerator(embed_dim, geom; query_dim = embed_dim),
        BEVQueryGenerator(geom, embed_dim; rng = rng),
        BEVQueryGenerator(geom, embed_dim; rng = rng),
        spatial(),
        spatial(),
        spatial(),
        temporal_kv(),
        temporal_kv(),
        temporal_kv(),
        TemporalTransformer(embed_dim, nhead, 3; grid_size = grid, num_branches = 3),
        BEVHeatmapFusionModule(heatmap_geom; dim = embed_dim, rng = rng),
        spatial(),
        MultimodalTrajectoryModel(;
            hidden_dim = embed_dim,
            num_ref = num_ref,
            num_dlp = num_dlp,
            num_heads = 8,
        ),
        FlowTrajModel(;
            hidden_dim = embed_dim,
            bev_queries = grid * 3,
            traj_len = traj_len,
            path_len = path_len,
            num_layers = flow_layers,
            num_heads = nhead,
            num_sdmap = num_sdmap,
            num_temporal_frames = num_temporal_frames,
            rng = rng,
        ),
        geom,
        embed_dim,
    )
end

"""
    plan_features(m, cam_feat, cam_content_weights, egopose, timestamp, sdmap_feat)

Stage 1-7：从相机特征一路算到轨迹 query。返回一个 NamedTuple，字段为
`plan_bev` / `ld_bev` / `od_bev`（各 `[embed_dim, grid, B]`）、
`traj_queries` `[embed_dim, num_ref + num_ref*num_dlp, B]`、
`bev_all` `[embed_dim, 3*grid, B]`。

输入：
* `cam_feat` `[W, H, in_channels, N_cam, B]`，或带时间的
  `[W, H, in_channels, N_cam, T, B]`
* `cam_content_weights` 与之对应：`[W*H*N_cam, grid, B]` 或
  `[W*H*N_cam, grid, T, B]`
* `egopose` `[4, 4, T, B]`，`timestamp` `[T, B]`，`T ≥ 2`
* `sdmap_feat` `[embed_dim, N_sdmap, B]`

5 维相机特征没有时间轴，Stage 1-3 只算当前帧，再沿时间复制，供 Stage 4 使用位姿
和时间差。6 维输入则每一帧各自走 Stage 1-3，时序融合看到的是不同帧的 BEV。
"""
function _per_frame_bevs(m::E2EPipeline, cam_feat, cam_content_weights, B::Int)
    cam_kv = m.kv_generator(cam_feat)
    return (
        m.spatial_refpath(m.refpath_query_gen(cam_kv, cam_content_weights), cam_kv),
        m.spatial_ld(m.ld_query_gen(B), cam_kv),
        m.spatial_od(m.od_query_gen(B), cam_kv),
    )
end

function _stack_time(frames, B::Int)
    C, grid, _ = size(frames[1])
    return cat((reshape(frame, C, grid, 1, B) for frame in frames)...; dims = 3)
end

function plan_features(
    m::E2EPipeline,
    cam_feat::AbstractArray,
    cam_content_weights::AbstractArray,
    egopose::AbstractArray,
    timestamp::AbstractArray,
    sdmap_feat::AbstractArray,
)
    g = m.geom
    grid = ngrid(g)
    C = m.embed_dim
    ndims(cam_feat) in (5, 6) || throw(
        DimensionMismatch("cam_feat 必须是 [W,H,C,N,B] 或 [W,H,C,N,T,B]，收到 $(ndims(cam_feat)) 维"),
    )
    B = size(cam_feat, ndims(cam_feat))
    T = size(egopose, 3)
    T >= 2 || throw(DimensionMismatch("时序融合需要至少 2 帧，收到 T = $T"))

    # Stage 1-3。没有时间轴时复制当前帧；有时间轴时逐帧计算后再交给 Stage 4。
    bev_ref, bev_ld, bev_od = if ndims(cam_feat) == 5
        refpath_bev, ld_bev, od_bev = _per_frame_bevs(m, cam_feat, cam_content_weights, B)
        expand(x) = repeat(reshape(x, C, grid, 1, B), 1, 1, T, 1)
        (expand(refpath_bev), expand(ld_bev), expand(od_bev))
    else
        size(cam_feat, 5) == T || throw(
            DimensionMismatch("相机时间长度 $(size(cam_feat, 5)) 与 egopose 的 T = $T 不符"),
        )
        size(cam_content_weights)[3:4] == (T, B) || throw(
            DimensionMismatch(
                "cam_content_weights 后两轴应为 (T, B) = ($T, $B)，收到 $(size(cam_content_weights)[3:4])",
            ),
        )
        frames = [
            _per_frame_bevs(m, cam_feat[:, :, :, :, t, :], cam_content_weights[:, :, t, :], B)
            for t = 1:T
        ]
        (
            _stack_time([frame[1] for frame in frames], B),
            _stack_time([frame[2] for frame in frames], B),
            _stack_time([frame[3] for frame in frames], B),
        )
    end

    # Stage 4
    tkv_ref = m.temporal_kv_refpath(bev_ref, egopose, timestamp)
    tkv_ld = m.temporal_kv_ld(bev_ld, egopose, timestamp)
    tkv_od = m.temporal_kv_od(bev_od, egopose, timestamp)

    # 三路在「每个时间步内部」交错，得到 (grid 最快, branch 次之, T 最慢)
    per_branch(x) = reshape(x, C, grid, T, B)
    temporal_kv = reshape(
        cat(per_branch(tkv_ref), per_branch(tkv_ld), per_branch(tkv_od), dims = 2),
        C,
        3 * grid * T,
        B,
    )

    # Stage 5
    temporal_out = m.temporal_transformer(temporal_kv)
    plan_bev = temporal_out[:, 1:grid, :]
    ld_temporal = temporal_out[:, (grid+1):(2*grid), :]
    od_temporal = temporal_out[:, (2*grid+1):(3*grid), :]

    # Stage 6-7
    # plan_bev 已经是 [C, grid, B] 的 token 序列，正是 heatmap 的 memory 格式。
    # 原实现先 reshape+permutedims 成 [bev_w, bev_h, C, B] 再在模块内部摊平回去，
    # 正确实现下这一来一回恰好是恒等变换，纯属多余的两次搬运。
    heatmap_feat = m.heatmap_module(plan_bev, sdmap_feat)
    traj_queries = m.multimodal_traj(m.heatmap_spatial(heatmap_feat, plan_bev))

    return (
        plan_bev = plan_bev,
        ld_bev = ld_temporal,
        od_bev = od_temporal,
        traj_queries = traj_queries,
        bev_all = cat(plan_bev, ld_temporal, od_temporal, dims = 2),
    )
end

"""
    scene_encoding(m, feats, agent_feats, static_feats, tfl_feats, sdmap_feat)

用 Stage 1-7 的输出与各路历史特征组装 Flow Matching 的场景条件编码。
"""
scene_encoding(m::E2EPipeline, feats, agent_feats, static_feats, tfl_feats, sdmap_feat) =
    m.flow_model.encoder(
        Dict(
            "agents" => agent_feats,
            "statics" => static_feats,
            "bev_all" => feats.bev_all,
            "traffic_lights" => tfl_feats,
            "sdmap" => sdmap_feat,
        ),
    )

"""
    (m::E2EPipeline)(cam_feat, cam_content_weights, egopose, timestamp, sdmap_feat,
                     agent_feats, static_feats, tfl_feats;
                     gt_traj=nothing, mode=:inference, n_steps=10, rng=...)

完整前向。

* `mode = :inference` —— Euler ODE 采样出轨迹并反归一化，返回含
  `trajectory` `[2, traj_len+path_len, B]`、`traj_short`、`traj_long` 及三路 BEV 的 Dict；
* `mode = :train` —— 需要 `gt_traj`（未归一化 `[2, traj_len+path_len, B]`），
  返回含 `flow_loss`、`v_pred`、`v_target` 及三路 BEV 的 Dict。

这是一次**前向**，不含优化器与训练循环 —— 训练策略由调用方决定。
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
    mode::Symbol = :inference,
    n_steps::Int = 10,
    method::Symbol = :euler,
    rng::AbstractRNG = Random.default_rng(),
)
    mode in (:train, :inference) ||
        throw(ArgumentError("mode 只能是 :train 或 :inference，收到 $mode"))
    feats = plan_features(m, cam_feat, cam_content_weights, egopose, timestamp, sdmap_feat)
    encoding = scene_encoding(m, feats, agent_feats, static_feats, tfl_feats, sdmap_feat)
    base = Dict{String,Any}(
        "plan_bev" => feats.plan_bev,
        "ld_bev" => feats.ld_bev,
        "od_bev" => feats.od_bev,
        "traj_queries" => feats.traj_queries,
    )

    if mode === :train
        gt_traj === nothing && throw(ArgumentError("mode = :train 时必须提供 gt_traj"))
        loss, v_pred, v_target = flow_matching_loss(m.flow_model, encoding, gt_traj; rng = rng)
        base["flow_loss"] = loss
        base["v_pred"] = v_pred
        base["v_target"] = v_target
        return base
    end

    B = size(cam_feat, ndims(cam_feat))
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

end # module JuliaFunE2E
