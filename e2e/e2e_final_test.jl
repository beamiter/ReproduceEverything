using Test
using Flux
using NNlib
using LinearAlgebra
using Random
using Statistics

include("e2e_final.jl")
using .JuliaFunE2E

const SEED = 20260913
rng() = MersenneTwister(SEED)

"把 `f` 的梯度算出来并检查全部有限（同时证明这条路径 Zygote 可微）。"
function grad_is_finite(f, model)
    loss, grads = Flux.withgradient(f, model)
    isfinite(loss) || return false
    ok = Ref(true)
    Flux.fmapstructure(grads[1]) do leaf
        leaf isa AbstractArray{<:AbstractFloat} && !all(isfinite, leaf) && (ok[] = false)
        leaf
    end
    return ok[]
end

@testset "JuliaFunE2E" begin

    # ═══════════════════════════════════════════════════════════════════════
    @testset "BEV 几何约定" begin
        g = BEVGeometry(bev_h = 40, bev_w = 16)
        @test ngrid(g) == 640
        # x 沿 bev_h、y 沿 bev_w：100 m 分 40 格、64 m 分 16 格
        @test meter_per_pixel(g) == (2.5f0, 4.0f0)
        @test xbound_temporal(g) == (-50.0f0, 50.0f0, 2.5f0)
        @test ybound_temporal(g) == (-32.0f0, 32.0f0, 4.0f0)
        @test_throws ArgumentError BEVGeometry(bev_h = 0)
        @test_throws ArgumentError BEVGeometry(xbound = (50.0f0, -50.0f0))

        # 序列 ↔ 空间：w-fastest，第 2 轴展成 bev_w
        small =
            BEVGeometry(bev_h = 3, bev_w = 2, xbound = (-3.0f0, 3.0f0), ybound = (-2.0f0, 2.0f0))
        x = reshape(Float32.(1:(4*6)), 4, 6, 1)
        sp = bev_seq_to_spatial(x, small)
        @test size(sp) == (4, 2, 3, 1)
        @test bev_spatial_to_seq(sp, small) == x
        @test_throws DimensionMismatch bev_seq_to_spatial(randn(Float32, 4, 5, 1), small)
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "位置编码" begin
        @testset "2D sin-cos (图像平面)" begin
            pe = generate_2d_sincos_pos_embed(5, 4, 8)
            @test size(pe) == (5, 4, 8)
            @test eltype(pe) === Float32
            @test pe == generate_2d_sincos_pos_embed(5, 4, 8)        # 确定性
            @test_throws ArgumentError generate_2d_sincos_pos_embed(5, 4, 7)
            # 前半通道只依赖 H 轴、后半只依赖 W 轴
            @test all(pe[1, :, 1:4] .== pe[3, :, 1:4])
            @test all(pe[:, 1, 5:8] .== pe[:, 3, 5:8])
        end

        @testset "BEV 度量编码按 w-fastest 排列" begin
            g = BEVGeometry(
                bev_h = 3,
                bev_w = 2,
                xbound = (-3.0f0, 3.0f0),
                ybound = (-2.0f0, 2.0f0),
            )
            pe = generate_2d_pe(g, 8)
            @test size(pe) == (8, 6, 1)
            @test_throws ArgumentError generate_2d_pe(g, 6)

            # 手算参考：token s = i_w + (i_h-1)*bev_w
            mpp = meter_per_pixel(g)                                  # (2.0, 2.0)
            dt = 10_000.0f0 .^ (Float32.(0:2:3) ./ 4.0f0)
            for i_h = 1:3, i_w = 1:2
                x = g.xbound[2] - (i_h - 0.5f0) * mpp[1]
                y = g.ybound[2] - (i_w - 0.5f0) * mpp[2]
                want = vcat(sin.(x ./ dt), cos.(x ./ dt), sin.(y ./ dt), cos.(y ./ dt))
                @test pe[:, i_w+(i_h-1)*2, 1] ≈ want
            end
            # 相邻 token 先走 y(=bev_w) 方向：s=1,2 同一 x、不同 y
            @test pe[1:2, 1, 1] ≈ pe[1:2, 2, 1]
            @test !(pe[5:6, 1, 1] ≈ pe[5:6, 2, 1])
        end

        @testset "Flow 时间嵌入" begin
            emb = sinusoidal_embedding(Float32[0.0, 0.5], 8)
            @test size(emb) == (8, 2)
            @test eltype(emb) === Float32
            # t = 0：奇数位 sin 全 0、偶数位 cos 全 1
            @test all(emb[1:2:end, 1] .== 0.0f0)
            @test all(emb[2:2:end, 1] .≈ 1.0f0)
            @test_throws ArgumentError sinusoidal_embedding(Float32[0.1], 7)
        end

        @testset "多尺度时间编码：当前帧必须编码成全 0" begin
            # 这正是原实现 cat(dims=1) 打散布局后丢掉的不变量
            T, B = 4, 3
            ts = Float32.(repeat(1:T, 1, B)) .* 1.0f5
            delta_t = (ts .- ts[T:T, :]) .* 1.0f-6
            enc = temporal_position_encoding(delta_t, (-1.0f0, -2.0f0, -4.0f0))
            @test size(enc) == (6, T, B)
            for b = 1:B
                @test all(enc[:, T, b] .== 0.0f0)
                @test any(enc[:, 1, b] .!= 0.0f0)
            end
            # 8 秒的历史：原式 1-exp(8) ≈ -2980，有界编码必须留在 [-1, 1]
            long_dt = fill(-8.0f0, 2, 1)
            long_dt[2, 1] = 0.0f0
            long_enc = temporal_position_encoding(long_dt, (-1.0f0, -2.0f0, -4.0f0))
            @test all(-1.0f0 .<= long_enc .<= 1.0f0)
            @test long_enc[2, 1, 1] ≈ expm1(-8.0f0)
            @test_throws ArgumentError temporal_position_encoding(Float32[0 NaN; 0 0], (-1.0f0,))
        end

        @testset "轨迹归一化可逆且可微" begin
            traj = randn(rng(), Float32, 2, 7, 3) .* 10.0f0
            @test unnormalize_xy(normalize_xy(traj)) ≈ traj
            @test size(normalize_xy(traj)) == size(traj)
            # 原实现用 similar + setindex!，反向传播会抛 "Mutating arrays is not supported"
            gs = Flux.gradient(t -> sum(abs2, normalize_xy(t)), traj)
            @test all(isfinite, gs[1])
        end

        @testset "轨迹路径度量" begin
            # unit square path: (0,0)→(1,0)→(1,1) → length 2, displacement √2
            line = Float32[0 1 1; 0 0 1]
            line_b = reshape(line, 2, 3, 1)
            @test trajectory_path_length(line) ≈ Float32[2]
            @test trajectory_path_length(line_b) ≈ Float32[2]
            m = trajectory_metrics(line_b)
            @test m.n == 3
            @test m.path_length ≈ Float32[2]
            @test m.displacement ≈ Float32[√2]
            @test m.peak_abs_x ≈ Float32[1] && m.peak_abs_y ≈ Float32[1]
            @test trajectory_path_length(cat(Float32[0 1; 0 0], Float32[0 0; 0 3]; dims = 3)) ≈
                  Float32[1, 3]
            @test_throws ArgumentError trajectory_metrics(randn(Float32, 3, 4, 2))
            @test all(trajectory_path_length(randn(Float32, 2, 1, 2)) .== 0)

            pred = Float32[0 1 2; 0 0 0]
            gt = Float32[0 0 0; 0 0 0]
            # distances: 0, 1, 2 → ADE = 1, FDE = 2
            @test average_displacement_error(pred, gt) ≈ Float32[1]
            @test final_displacement_error(pred, gt) ≈ Float32[2]
            @test average_displacement_error(pred, pred) ≈ Float32[0]
            @test miss_rate(pred, gt; threshold = 1.5) == 1.0f0  # FDE=2 > 1.5
            @test miss_rate(pred, gt; threshold = 2.0) == 0.0f0
            @test miss_rate(pred, pred; threshold = 0.1) == 0.0f0
            @test miss_rate(pred, gt; threshold = 1.5) ==
                  miss_rate(pred, gt; threshold = 1.5, metric = :fde)
            # ADE=1: miss at 0.5, hit at 1.0
            @test miss_rate(pred, gt; threshold = 0.5, metric = :ade) == 1.0f0
            @test miss_rate(pred, gt; threshold = 1.0, metric = :ade) == 0.0f0
            @test_throws ArgumentError miss_rate(pred, gt; threshold = -1)
            @test_throws ArgumentError miss_rate(pred, gt; metric = :rmse)
            # Stationary GT → default tangent +x: along = |Δx|, cross = |Δy|
            @test along_track_error(pred, gt) ≈ Float32[1]  # mean(|0|,|1|,|2|)
            @test cross_track_error(pred, gt) ≈ Float32[0]
            # GT along +y: pred offset in x is pure cross-track
            gt_y = Float32[0 0 0; 0 1 2]
            pred_x = Float32[1 1 1; 0 1 2]
            @test along_track_error(pred_x, gt_y) ≈ Float32[0] atol = 1.0f-6
            @test cross_track_error(pred_x, gt_y) ≈ Float32[1] atol = 1.0f-6
            # 零长度 GT 段（停车）沿用最近的行驶方向，而不是世界系 +x：
            # 否则同一场景旋转后 along/cross 会互换（原实现在 +y 行驶后停车时给出 0/0.25）
            gt_stop = Float32[0 0 0 0; 0 1 2 2]
            pred_over = Float32[0 0 0 0; 0 1 2 3]         # 末点沿行驶方向超出 1 m
            rot(p, θ) = vcat(cos(θ) .* p[1:1, :] .- sin(θ) .* p[2:2, :],
                sin(θ) .* p[1:1, :] .+ cos(θ) .* p[2:2, :])
            for θ in (0.0f0, 0.3f0, -1.2f0, Float32(π))
                @test along_track_error(rot(pred_over, θ), rot(gt_stop, θ)) ≈ Float32[0.25] atol = 1.0f-5
                @test cross_track_error(rot(pred_over, θ), rot(gt_stop, θ)) ≈ Float32[0] atol = 1.0f-5
            end
            # 起步前的静止前导点用第一段非零方向
            gt_start = Float32[0 0 0 0; 0 0 1 2]
            pred_lead = Float32[0 0 0 0; 1 0 1 2]
            @test along_track_error(pred_lead, gt_start) ≈ Float32[0.25]
            @test cross_track_error(pred_lead, gt_start) ≈ Float32[0] atol = 1.0f-6
            # NaN 误差（发散或缺失坐标）只能算 miss，不能被 `>` 比较悄悄算成命中
            diverged = cat(Float32[0 1 2; 0 0 0], fill(NaN32, 2, 3); dims = 3)
            @test miss_rate(diverged, zeros(Float32, 2, 3, 2); threshold = 5) == 0.5f0
            @test miss_rate(diverged, zeros(Float32, 2, 3, 2); threshold = 5, metric = :ade) == 0.5f0
            @test_throws DimensionMismatch average_displacement_error(
                randn(Float32, 2, 3, 1),
                randn(Float32, 2, 4, 1),
            )
        end
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "多头拆分/合并" begin
        head_dim, nhead, N, B = 3, 4, 5, 2
        x = randn(rng(), Float32, head_dim * nhead, N, B)
        sp = split_heads(x, head_dim, nhead)
        @test size(sp) == (head_dim, N, nhead * B)
        @test merge_heads(sp, head_dim, nhead, N, B) == x            # 严格可逆

        # 每个 (head, batch) 切片必须恰好是该头在该样本上的连续通道块
        for h = 1:nhead, b = 1:B
            @test sp[:, :, h+(b-1)*nhead] == x[((h-1)*head_dim+1):(h*head_dim), :, b]
        end
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "注意力基元" begin
        D, nhead, N_q, N_k, B = 16, 4, 5, 7, 2
        mha = MultiHeadCrossAttention(D, nhead; dropout_rate = 0.0)
        Flux.testmode!(mha)
        tgt = randn(rng(), Float32, D, N_q, B)
        src = randn(rng(), Float32, D, N_k, B)

        out = mha(tgt, src)
        @test size(out) == (D, N_q, B)
        @test eltype(out) === Float32

        out2, attn = mha(tgt, src; return_attn = true)
        @test out2 ≈ out
        @test size(attn) == (N_k, N_q, nhead, B)
        @test all(≈(1.0f0), sum(attn, dims = 1))                     # 在 key 轴归一化
        @test all(attn .>= 0)

        @test mha.scale ≈ Float32(1 / sqrt(D ÷ nhead))
        @test_throws ArgumentError MultiHeadCrossAttention(16, 5)

        # 位置编码加在投影之前：加了 PE 结果必须变
        pos = randn(rng(), Float32, D, N_q, B)
        @test !(mha(tgt, src, pos) ≈ out)

        layer = CrossAttentionLayer(D, nhead, 32; dropout_rate = 0.0)
        Flux.testmode!(layer)
        @test size(layer(tgt, src)) == (D, N_q, B)
        @test self_attention(layer, tgt) ≈ layer(tgt, tgt)

        st = SpatialTransformer(;
            embed_dim = D,
            nhead = nhead,
            ffn_dim = 32,
            num_layers_0 = 1,
            num_layers_1 = 2,
            num_layers_2 = 1,
        )
        Flux.testmode!(st)
        @test size(st(tgt, src)) == (D, N_q, B)
        @test grad_is_finite(m -> sum(abs2, m(tgt, src)), st)
    end

    @testset "SeqBatchNorm 会把 testmode! 传进内层 BatchNorm" begin
        sbn = SeqBatchNorm(4)
        x = randn(rng(), Float32, 4, 6, 3)
        @test size(sbn(x)) == (4, 6, 3)
        @test sbn.bn.active !== false
        Flux.testmode!(sbn)
        @test sbn.bn.active === false                                # 原实现传不进去
        Flux.trainmode!(sbn)
        @test sbn.bn.active === true
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "Stage 1 KVGenerator" begin
        W, H, Cin, Cout, N, B = 3, 2, 6, 4, 2, 2
        kv_gen = KVGenerator(; in_channels = Cin, out_channels = Cout, num_cameras = N)
        cam = randn(rng(), Float32, W, H, Cin, N, B)
        kv = kv_gen(cam)
        @test size(kv) == (Cout, W * H * N, B)
        @test eltype(kv) === Float32

        # 布局回归：1×1 Conv 下改动单个像素只应影响它自己那一列 token。
        # 原实现缺 permutedims，改动会散到一整片 token 上。
        w0, h0, n0, b0 = 2, 2, 2, 1
        cam2 = copy(cam)
        cam2[w0, h0, :, n0, b0] .+= 5.0f0
        kv2 = kv_gen(cam2)
        changed = [t for t = 1:(W*H*N) if !(kv[:, t, b0] ≈ kv2[:, t, b0])]
        @test changed == [w0 + W * (h0 - 1) + W * H * (n0 - 1)]
        @test kv[:, :, 2] ≈ kv2[:, :, 2]                             # 其他样本不受影响

        # 预缓存位置编码不改变结果
        cached = KVGenerator(;
            in_channels = Cin,
            out_channels = Cout,
            num_cameras = N,
            feat_size = (W, H),
        )
        @test cached.pos_cache !== nothing
        @test size(cached.pos_cache) == (W, H, Cout)
        @test_throws DimensionMismatch cached(randn(Float32, W + 1, H, Cin, N, B))
        @test_throws DimensionMismatch kv_gen(randn(Float32, W, H, Cin + 1, N, B))
        @test grad_is_finite(m -> sum(abs2, m(cam)), kv_gen)
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "Stage 2 BEV Query" begin
        g = BEVGeometry(bev_h = 3, bev_w = 2, xbound = (-3.0f0, 3.0f0), ybound = (-2.0f0, 2.0f0))
        d, B = 8, 2
        qg = BEVQueryGenerator(g, d; rng = rng())
        q = qg(B)
        @test size(q) == (d, 6, B)
        @test q[:, :, 1] ≈ q[:, :, 2]                                # batch 内复制

        # w-fastest：token s = i_w + (i_h-1)*bev_w，通道顺序 [col; row]
        for i_h = 1:3, i_w = 1:2
            s = i_w + (i_h - 1) * 2
            want = qg.grid_embed[:, s] .+ vcat(qg.col_embed[:, i_w], qg.row_embed[:, i_h])
            @test q[:, s, 1] ≈ want
        end

        # 参数化字段：Flux.f64 之后必须真的变成 Float64（原实现会被 convert 回去）
        @test eltype(Flux.f64(qg).grid_embed) === Float64
        @test BEVQueryGenerator(g, d; rng = rng()).grid_embed == qg.grid_embed  # 可复现
        @test_throws ArgumentError BEVQueryGenerator(g, 7)

        cq = ContentDrivenQueryGenerator(5, g; query_dim = d)
        Flux.testmode!(cq)
        cam_feat = randn(rng(), Float32, 5, 12, B)
        weights = randn(rng(), Float32, 12, 6, B)
        @test size(cq(cam_feat, weights)) == (d, 6, B)
        @test_throws DimensionMismatch cq(cam_feat, randn(Float32, 12, 5, B))
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "Stage 4 TemporalKVGenerator" begin
        g = BEVGeometry(bev_h = 3, bev_w = 2, xbound = (-3.0f0, 3.0f0), ybound = (-2.0f0, 2.0f0))
        C, T, B = 8, 3, 2
        tkv = TemporalKVGenerator(g; embed_dim = C)
        bev = randn(rng(), Float32, C, 6, T, B)
        pose = repeat(Matrix{Float32}(I, 4, 4), 1, 1, 1, 1)
        egopose = repeat(reshape(pose, 4, 4, 1, 1), 1, 1, T, B)
        ts = Float32.(repeat(1:T, 1, B)) .* 1.0f5

        out = tkv(bev, egopose, ts)
        @test size(out) == (C, 6 * T, B)
        @test eltype(out) === Float32
        @test all(isfinite, out)

        @test_throws DimensionMismatch tkv(randn(Float32, C + 1, 6, T, B), egopose, ts)
        @test_throws DimensionMismatch tkv(randn(Float32, C, 5, T, B), egopose, ts)
        @test_throws DimensionMismatch tkv(bev, egopose, ts[1:(T-1), :])

        # 角点网格：自上界向下数，x 沿 bev_h、y 沿 bev_w
        grid = JuliaFunE2E._corner_grid(g)
        @test size(grid) == (4, 3 * 4)
        @test all(grid[4, :] .== 1.0f0)
        @test grid[1, 1] ≈ 3.0f0 && grid[2, 1] ≈ 2.0f0
        @test grid[1, end] ≈ -3.0f0 && grid[2, end] ≈ -2.0f0
        @test grad_is_finite(m -> sum(abs2, m(bev, egopose, ts)), tkv)
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "Stage 5 TemporalTransformer" begin
        C, grid, T, B = 8, 6, 3, 2
        tt = TemporalTransformer(C, 2, 1; grid_size = grid, num_branches = 3)
        Flux.testmode!(tt)
        @test frame_tokens(tt) == 18
        kv = randn(rng(), Float32, C, 18 * T, B)
        @test size(tt(kv)) == (C, 18, B)

        # 长度不是每帧 token 数的整数倍 → 必须报错而不是静默切错
        @test_throws DimensionMismatch tt(randn(Float32, C, 18 * T + 1, B))
        # T = 1 会让历史 Memory 长度为 0
        @test_throws DimensionMismatch tt(randn(Float32, C, 18, B))
        @test_throws DimensionMismatch tt(randn(Float32, C + 1, 18 * T, B))
        @test_throws ArgumentError TemporalTransformer(C, 2, 1; grid_size = 0)
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "Stage 6 Heatmap 融合" begin
        # bev_to_tokens 必须换轴，不能只 reshape
        bev4 = randn(rng(), Float32, 3, 4, 5, 2)                     # [W,H,C,B]
        tok = bev_to_tokens(bev4)
        @test size(tok) == (5, 12, 2)
        @test tok[:, 1, 1] == bev4[1, 1, :, 1]
        @test tok[:, 2, 1] == bev4[2, 1, :, 1]                       # w 最快
        @test tok[:, 4, 1] == bev4[1, 2, :, 1]
        @test bev_to_tokens(tok) === tok
        # 序列 → 图像排布 → token 的往返是恒等变换，所以流水线里直接传序列
        gg = BEVGeometry(bev_h = 4, bev_w = 3)
        seq = randn(rng(), Float32, 5, 12, 2)
        @test bev_to_tokens(permutedims(bev_seq_to_spatial(seq, gg), (2, 3, 1, 4))) ≈ seq

        g = BEVGeometry(bev_h = 2, bev_w = 2)
        dim, B, N_sd = 8, 2, 3
        hm = BEVHeatmapFusionModule(g; dim = dim, transformer_layers = 1, heads = 2, rng = rng())
        Flux.testmode!(hm)
        mem = randn(rng(), Float32, dim, 9, B)
        sd = randn(rng(), Float32, dim, N_sd, B)
        @test size(hm(mem, sd)) == (dim, 4, B)
        @test size(hm(randn(Float32, 3, 3, dim, B), sd)) == (dim, 4, B)
        @test_throws DimensionMismatch hm(mem, randn(Float32, dim, N_sd, B + 1))
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "Stage 7 多模态轨迹头" begin
        d, n_ref, n_dlp, B = 8, 3, 2, 2
        qg = QueryGenerator(n_ref, d)
        @test size(qg()) == (d, n_ref)
        @test size(qg(B)) == (d, n_ref, B)
        @test qg.idx == collect(1:n_ref)

        fusion = CartesianFusion(d)
        ref_q = randn(rng(), Float32, d, n_ref, B)
        dlp_q = randn(rng(), Float32, d, n_dlp, B)
        fused = fusion(ref_q, dlp_q)
        @test size(fused) == (d, n_ref * n_dlp, B)

        # 列布局 j = (i_ref-1)*n_dlp + i_dlp：直接核对 reduce_dim 的输入
        for i_ref = 1:n_ref, i_dlp = 1:n_dlp
            j = (i_ref - 1) * n_dlp + i_dlp
            want = fusion.reduce_dim(vcat(ref_q[:, i_ref, 1], dlp_q[:, i_dlp, 1]))
            @test fused[:, j, 1] ≈ want
        end
        @test_throws DimensionMismatch fusion(ref_q, randn(Float32, d + 1, n_dlp, B))

        model = MultimodalTrajectoryModel(;
            hidden_dim = d,
            num_ref = n_ref,
            num_dlp = n_dlp,
            num_heads = 2,
        )
        feat = randn(rng(), Float32, d, 10, B)
        out = model(feat)
        @test num_outputs(model) == n_ref + n_ref * n_dlp
        @test size(out) == (d, num_outputs(model), B)
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "历史轨迹编码器" begin
        # 原实现构造函数用了错误的关键字 nhead=，这个层根本建不起来
        enc = TrajectoryEncoder(; feat_dim = 8, out_dim = 16, nheads = 2, dim_feedforward = 16)
        N, B = 5, 2
        hist = randn(rng(), Float32, 2, N, B)
        vel = randn(rng(), Float32, 2, N, B)
        theta = randn(rng(), Float32, 1, N, B)
        mask = ones(Float32, 1, N, B)
        @test size(enc(hist, vel, theta, mask)) == (16, 1, B)

        # 连续时间位置：最后一个有效点为 0，向前每步 -dt
        t_pos = compute_temporal_positions(mask, 0.2f0)
        @test size(t_pos) == (1, N, B)
        @test t_pos[1, N, 1] ≈ 0.0f0
        @test t_pos[1, 1, 1] ≈ -0.8f0
        # 左侧 padding：最新的有效点仍是 t = 0，而不是按有效个数从序列开头起算
        left_pad = Float32[0 0 1 1 1]
        left_pos = compute_temporal_positions(reshape(left_pad, 1, N, 1), 0.2f0)
        @test left_pos[1, :, 1] ≈ Float32[0, 0, -0.4, -0.2, 0]

        # mask 掉的位置不能影响输出（masked mean pooling 的意义）
        mask2 = copy(mask)
        mask2[1, N, :] .= 0.0f0
        hist2 = copy(hist)
        hist2[:, N, :] .+= 100.0f0
        @test enc(hist, vel, theta, mask2) ≈ enc(hist2, vel, theta, mask2)

        @test size(key_padding_mask(mask)) == (N, 1, 1, B)
        @test eltype(key_padding_mask(mask)) === Bool

        enc_min = TrajectoryEncoder(;
            use_v = false,
            use_theta = false,
            feat_dim = 8,
            out_dim = 16,
            nheads = 2,
            dim_feedforward = 16,
        )
        @test size(enc_min(hist, vel, theta, mask)) == (16, 1, B)
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "Stage 8 Flow Matching" begin
        @testset "FlowMHA 的头必须真正并行而不是被打散" begin
            D, nh, SeqQ, SeqK, B = 8, 4, 3, 5, 2
            mha = FlowMHA(D, nh)
            q = randn(rng(), Float32, D, SeqQ, B)
            k = randn(rng(), Float32, D, SeqK, B)
            v = randn(rng(), Float32, D, SeqK, B)
            got = mha(q, k, v)
            @test size(got) == (D, SeqQ, B)

            # 参照实现：逐 head、逐样本显式循环
            hd = D ÷ nh
            Qp, Kp, Vp = mha.q_proj(q), mha.k_proj(k), mha.v_proj(v)
            ref = similar(Qp)
            for b = 1:B, h = 1:nh
                rows = ((h-1)*hd+1):(h*hd)
                s = (Kp[rows, :, b]' * Qp[rows, :, b]) .* Float32(1 / sqrt(hd))
                ref[rows, :, b] = Vp[rows, :, b] * NNlib.softmax(s; dims = 1)
            end
            @test got ≈ mha.out_proj(ref)
            @test_throws ArgumentError FlowMHA(8, 3)
        end

        @testset "OT 采样与 Euler 积分" begin
            x1 = randn(rng(), Float32, 2, 6, 3)
            x_t, v_t, t, x0 = sample_optimal_transport(x1; rng = rng())
            @test size(x_t) == size(x1) && size(v_t) == size(x1)
            @test length(t) == 3 && all(0 .<= t .<= 1)
            @test v_t ≈ x1 .- x0
            tb = reshape(t, 1, 1, 3)
            @test x_t ≈ (1 .- tb) .* x0 .+ tb .* x1                  # 直线 OT 路径
            # 同一 rng 种子必须给出同一组采样
            @test sample_optimal_transport(x1; rng = rng())[1] ≈ x_t
        end

        @testset "双解码器与端到端可微" begin
            d, grid, B = 8, 6, 2
            fm = FlowTrajModel(;
                hidden_dim = d,
                bev_queries = grid,
                traj_len = 2,
                path_len = 3,
                num_layers = 1,
                num_heads = 2,
                num_sdmap = 2,
                num_temporal_frames = 4,
                rng = rng(),
            )
            @test horizon(fm) == 5
            batch = Dict(
                "agents" => randn(rng(), Float32, d, 4, B),
                "statics" => randn(rng(), Float32, d, 4, B),
                "bev_all" => randn(rng(), Float32, d, grid, B),
                "traffic_lights" => randn(rng(), Float32, d, 4, B),
                "sdmap" => randn(rng(), Float32, d, 2, B),
            )
            enc = fm.encoder(batch)
            @test size(enc["ego"]) == (d, 1, B)
            @test size(enc["bev"]) == (d, grid, B)
            @test size(enc["sdmap"]) == (d, 2, B)
            @test_throws ArgumentError fm.encoder(Dict("agents" => batch["agents"]))

            x = randn(rng(), Float32, 2, 5, B)
            v = flow_velocity(fm, x, fill(0.3f0, B), enc)
            @test size(v) == (2, 5, B)
            # ego / kinematics 进了速度场：换掉它们，输出不能逐元素相同。
            # 一层随机网络里这个差可能小于 `≈` 的相对容差，所以比的是精确相等。
            enc_ego = merge(enc, Dict("ego" => enc["ego"] .+ 1.0f0))
            @test !isequal(flow_velocity(fm, x, fill(0.3f0, B), enc_ego), v)
            enc_kin = merge(enc, Dict("kinematics" => randn(rng(), Float32, d, 1, B)))
            @test !isequal(flow_velocity(fm, x, fill(0.3f0, B), enc_kin), v)
            @test_throws DimensionMismatch flow_velocity(
                fm,
                randn(Float32, 2, 4, B),
                fill(0.3f0, B),
                enc,
            )

            traj = sample_posterior_euler(fm, enc, B; n_steps = 2, rng = rng())
            @test size(traj) == (2, 5, B)
            @test all(isfinite, traj)
            @test sample_posterior_euler(fm, enc, B; n_steps = 2, rng = rng()) ≈ traj
            @test_throws ArgumentError sample_posterior_euler(fm, enc, B; n_steps = 0)
            x_noise = randn(rng(), Float32, 2, 5, B)
            traj_e = sample_posterior(fm, enc, B; n_steps = 2, method = :euler, x0 = copy(x_noise))
            traj_h = sample_posterior_heun(fm, enc, B; n_steps = 2, x0 = copy(x_noise))
            traj_m = sample_posterior_midpoint(fm, enc, B; n_steps = 2, x0 = copy(x_noise))
            traj_r = sample_posterior_rk4(fm, enc, B; n_steps = 2, x0 = copy(x_noise))
            @test size(traj_h) == (2, 5, B) && all(isfinite, traj_h)
            @test size(traj_m) == (2, 5, B) && all(isfinite, traj_m)
            @test size(traj_r) == (2, 5, B) && all(isfinite, traj_r)
            @test traj_e ≈ sample_posterior_euler(fm, enc, B; n_steps = 2, x0 = copy(x_noise))
            @test traj_m ≈
                  sample_posterior(fm, enc, B; n_steps = 2, method = :midpoint, x0 = copy(x_noise))
            @test traj_r ≈
                  sample_posterior(fm, enc, B; n_steps = 2, method = :rk4, x0 = copy(x_noise))
            @test_throws ArgumentError sample_posterior(fm, enc, B; method = :dopri5)

            gt = randn(rng(), Float32, 2, 5, B) .* 10.0f0
            loss, v_pred, v_target = flow_matching_loss(fm, enc, gt; rng = rng())
            @test isfinite(loss) && loss >= 0
            @test size(v_pred) == size(v_target) == (2, 5, B)
            draw = sample_optimal_transport(normalize_xy(gt);rng=rng())
            replay = flow_matching_loss(fm,enc,gt;times=draw[3],noise=draw[4])
            @test replay[1] == loss && replay[2] == v_pred && replay[3] == v_target
            @test_throws DimensionMismatch sample_posterior(fm,enc,B;x0=x_noise[:,:,1])
            @test grad_is_finite(
                m -> first(flow_matching_loss(m, m.encoder(batch), gt; rng = rng())),
                fm,
            )
        end

        @testset "GRPO 优势与 FPO 损失" begin
            r = reshape(Float32[1, 2, 3, 4, 5, 6, 7, 8], 1, 4, 2)
            @test grpo_advantages(r; mode = :positive) ==
                  reshape(Float32[0, 1, 2, 3, 0, 1, 2, 3], 1, 4, 2)
            mm = grpo_advantages(r; mode = :minmax)
            @test all(minimum(mm, dims = 2) .== 0) && all(maximum(mm, dims = 2) .== 1)
            @test all(isfinite, grpo_advantages(ones(Float32, 1, 4, 2); mode = :minmax))
            @test all(isfinite, grpo_advantages(ones(Float32, 1, 4, 2); mode = :positive_normal))
            zs = grpo_advantages(r; mode = :zscore)
            @test all(abs.(mean(zs, dims = 2)) .< 1.0f-5)
            @test all(isfinite, grpo_advantages(ones(Float32, 1, 4, 2); mode = :zscore))
            # 常数组没有相对优劣：Float32 均值的舍入误差不能被 sd 放大成伪优势
            # （原实现 fill(123.456f0, 1, 5, 1) 得到全 -1，0.3f0×6 得到全 0.0298）
            for v in (0.1f0, 0.3f0, -7.77f0, 123.456f0, 1000.1f0), n in (3, 5, 6, 7, 12)
                @test all(iszero, grpo_advantages(fill(v, 2, n, 3); mode = :zscore))
            end
            mixed = cat(fill(123.456f0, 1, 5, 1), reshape(Float32[1, 2, 3, 4, 5], 1, 5, 1); dims = 3)
            zm = grpo_advantages(mixed; mode = :zscore)
            @test all(iszero, zm[:, :, 1])
            @test zm[1, :, 2] ≈ (Float32[1, 2, 3, 4, 5] .- 3.0f0) ./ sqrt(2.0f0)
            @test_throws ArgumentError grpo_advantages(r; mode = :nope)
            @test_throws ArgumentError grpo_advantages(randn(Float32, 4, 2))

            vp = randn(rng(), Float32, 2, 5, 3)
            vt = randn(rng(), Float32, 2, 5, 3)
            @test fpo_loss(vp, vt, reshape(zeros(Float32, 3), 1, 1, 3)) == 0.0f0
            @test fpo_loss(vp, vt, reshape(ones(Float32, 3), 1, 1, 3)) ≈
                  mean(mean((vp .- vt) .^ 2, dims = (1, 2)))
            @test_throws DimensionMismatch fpo_loss(
                vp,
                vt[:, 1:4, :],
                reshape(ones(Float32, 3), 1, 1, 3),
            )
        end
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "端到端流水线" begin
        g = BEVGeometry(bev_h = 4, bev_w = 2, xbound = (-4.0f0, 4.0f0), ybound = (-2.0f0, 2.0f0))
        hg = BEVGeometry(bev_h = 2, bev_w = 2)
        C, Cin, W, H, N_cam, B, T, N_sd, T_hist = 16, 6, 2, 2, 2, 2, 2, 3, 4
        grid = ngrid(g)

        pipe = E2EPipeline(;
            geom = g,
            in_channels = Cin,
            embed_dim = C,
            num_cameras = N_cam,
            heatmap_geom = hg,
            num_ref = 2,
            num_dlp = 2,
            traj_len = 2,
            path_len = 3,
            flow_layers = 1,
            nhead = 2,
            ffn_dim = 32,
            num_sdmap = N_sd,
            num_temporal_frames = T_hist,
            feat_size = (W, H),
            rng = rng(),
        )
        Flux.testmode!(pipe)

        cam = randn(rng(), Float32, W, H, Cin, N_cam, B)
        weights = randn(rng(), Float32, W * H * N_cam, grid, B)
        egopose = repeat(reshape(Matrix{Float32}(I, 4, 4), 4, 4, 1, 1), 1, 1, T, B)
        ts = Float32.(repeat(1:T, 1, B)) .* 1.0f5
        sd = randn(rng(), Float32, C, N_sd, B)
        agents = randn(rng(), Float32, C, T_hist, B)
        statics = randn(rng(), Float32, C, T_hist, B)
        tfl = randn(rng(), Float32, C, T_hist, B)
        gt = randn(rng(), Float32, 2, 5, B) .* 10.0f0

        feats = plan_features(pipe, cam, weights, egopose, ts, sd)
        @test size(feats.plan_bev) == (C, grid, B)
        @test size(feats.occupancy) == (3, grid, B)
        @test size(feats.lane_tokens) == (C, 8, B)
        @test size(feats.object_tokens) == (C, 8, B)
        @test size(feats.light_tokens) == (C, 4, B)
        @test size(feats.bev_all) == (C, grid, B)
        @test feats.bev_all === feats.plan_bev || feats.bev_all ≈ feats.plan_bev
        @test size(feats.traj_queries) == (C, 2 + 2 * 2, B)
        @test all(isfinite, feats.plan_bev)
        # 辅助查询不是同一套权重的副本
        @test !(feats.lane_tokens ≈ feats.object_tokens)
        @test_throws DimensionMismatch plan_features(
            pipe,
            cam,
            weights,
            egopose[:, :, 1:1, :],
            ts[1:1, :],
            sd,
        )

        # 6 维相机特征：各帧相同时应复现 5 维复制路径；帧之间不同则时序输出必须变
        cam_same = repeat(reshape(cam, W, H, Cin, N_cam, 1, B), 1, 1, 1, 1, T, 1)
        weights_same = repeat(reshape(weights, size(weights, 1), size(weights, 2), 1, B), 1, 1, T, 1)
        feats_same = plan_features(pipe, cam_same, weights_same, egopose, ts, sd)
        @test feats_same.plan_bev ≈ feats.plan_bev
        @test feats_same.occupancy ≈ feats.occupancy
        @test feats_same.lane_tokens ≈ feats.lane_tokens
        cam_vary = copy(cam_same)
        cam_vary[:, :, :, :, 1, :] .+= 1.0f0
        feats_vary = plan_features(pipe, cam_vary, weights_same, egopose, ts, sd)
        @test !(feats_vary.plan_bev ≈ feats.plan_bev)
        @test_throws DimensionMismatch plan_features(
            pipe,
            cam_same[:, :, :, :, 1:1, :],
            weights_same[:, :, 1:1, :],
            egopose,
            ts,
            sd,
        )

        infer = pipe(cam, weights, egopose, ts, sd, agents, statics, tfl; rng = rng())
        @test size(infer["actions"]) == (2, 5, B)
        @test size(infer["trajectory"]) == (2, 5, B)
        @test size(infer["traj_short"]) == (2, 2, B)
        @test size(infer["traj_long"]) == (2, 3, B)
        @test all(isfinite, infer["trajectory"])
        @test !haskey(infer, "reason_logits")
        tm = trajectory_metrics(infer["trajectory"])
        @test tm.n == 5 && length(tm.path_length) == B && all(isfinite, tm.path_length)
        # 快路径是一次解码，不吃采样噪声
        again_rng = pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            rng = MersenneTwister(SEED + 1),
        )
        @test again_rng["actions"] ≈ infer["actions"]
        @test again_rng["trajectory"] ≈ infer["trajectory"]

        heun_out = pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            mode = :flow,
            n_steps = 2,
            method = :heun,
            rng = MersenneTwister(7),
        )
        @test size(heun_out["trajectory"]) == (2, 5, B) && all(isfinite, heun_out["trajectory"])
        rk4_out = pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            mode = :flow,
            n_steps = 2,
            method = :rk4,
            rng = MersenneTwister(7),
        )
        @test size(rk4_out["trajectory"]) == (2, 5, B) && all(isfinite, rk4_out["trajectory"])
        @test_throws ArgumentError pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            mode = :flow,
            method = :dopri5,
            rng = rng(),
        )

        train =
            pipe(cam, weights, egopose, ts, sd, agents, statics, tfl; gt_traj = gt, mode = :train)
        @test isfinite(train["flow_loss"]) && train["flow_loss"] >= 0
        @test size(train["v_pred"]) == (2, 5, B)
        @test_throws ArgumentError pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            mode = :train,
        )
        @test_throws ArgumentError pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            mode = :nope,
        )

        # 慢路径仍是随机 ODE：同种子可复现，换种子轨迹变
        flow_a = pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            mode = :flow,
            n_steps = 2,
            rng = rng(),
        )
        flow_b = pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            mode = :flow,
            n_steps = 2,
            rng = rng(),
        )
        flow_c = pipe(
            cam,
            weights,
            egopose,
            ts,
            sd,
            agents,
            statics,
            tfl;
            mode = :flow,
            n_steps = 2,
            rng = MersenneTwister(SEED + 1),
        )
        @test flow_a["trajectory"] ≈ flow_b["trajectory"]
        @test !(flow_c["trajectory"] ≈ flow_a["trajectory"])

        # 警笛、路线、历史运动学都必须能改变动作，否则这些 token 是摆设
        siren = pipe(
            cam, weights, egopose, ts, sd, agents, statics, tfl;
            audio_ids = fill(2, B), mode = :control,
        )
        @test !(siren["actions"] ≈ infer["actions"])
        route = pipe(
            cam, weights, egopose, ts, sd, agents, statics, tfl;
            route_ids = fill(2, B), mode = :control,
        )
        @test !(route["actions"] ≈ infer["actions"])
        hist = zeros(Float32, 2, 3, B)
        hist2 = ones(Float32, 2, 3, B)
        vel = zeros(Float32, 2, 3, B)
        th = zeros(Float32, 1, 3, B)
        hmask = ones(Float32, 1, 3, B)
        kin_a = pipe(
            cam, weights, egopose, ts, sd, agents, statics, tfl;
            history = hist, velocity = vel, theta = th, hist_mask = hmask, mode = :control,
        )
        kin_b = pipe(
            cam, weights, egopose, ts, sd, agents, statics, tfl;
            history = hist2, velocity = vel, theta = th, hist_mask = hmask, mode = :control,
        )
        @test !(kin_a["actions"] ≈ kin_b["actions"])

        # 视频 token 按帧进主干，不再复制单帧
        n_patch = 3
        vid = randn(rng(), Float32, C, n_patch, T, B)
        vid_feats = plan_features(pipe, cam, weights, egopose, ts, sd; video_tokens = vid)
        vid2 = copy(vid)
        vid2[:, :, 1, :] .+= 1.0f0
        vid_feats2 = plan_features(pipe, cam, weights, egopose, ts, sd; video_tokens = vid2)
        @test size(vid_feats.plan_bev) == (C, grid, B)
        @test !(vid_feats.plan_bev ≈ vid_feats2.plan_bev)

        reasoned = pipe(
            cam, weights, egopose, ts, sd, agents, statics, tfl;
            reason = true, mode = :control,
        )
        @test size(reasoned["reason_logits"]) == (length(REASON_LABELS), B)
        @test !(reasoned["actions"] ≈ infer["actions"])

        gt_actions = randn(rng(), Float32, 2, 5, B) .* 0.1f0
        im = pipe(
            cam, weights, egopose, ts, sd, agents, statics, tfl;
            mode = :imitate, gt_actions = gt_actions,
        )
        @test isfinite(im["action_loss"]) && im["action_loss"] >= 0
        @test grad_is_finite(
            model -> model(
                cam, weights, egopose, ts, sd, agents, statics, tfl;
                mode = :imitate, gt_actions = gt_actions,
            )["action_loss"],
            pipe,
        )
        gt_shift = copy(gt_actions)
        gt_shift[:, 1, :] .+= 0.5f0
        ctx = randn(rng(), Float32, C, 4, B)
        pred1 = teacher_forced_actions(pipe.fast.actions, ctx, gt_actions)
        pred2 = teacher_forced_actions(pipe.fast.actions, ctx, gt_shift)
        @test !(pred1[:, 2:end, :] ≈ pred2[:, 2:end, :])

        reason_tgt = fill(1, B)
        im_r = pipe(
            cam, weights, egopose, ts, sd, agents, statics, tfl;
            mode = :imitate, gt_actions = gt_actions, reason = true, reason_target = reason_tgt,
        )
        @test isfinite(im_r["action_loss"])
        @test size(im_r["reason_logits"]) == (length(REASON_LABELS), B)
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "多任务损失" begin
        l = MultiTaskLoss(; flow_weight = 2.0f0, planning_weight = 3.0f0, bev_weight = 0.5f0)
        @test l(1.0f0, 1.0f0, 2.0f0) ≈ 6.0f0
        @test l(1.0f0) ≈ 2.0f0                                       # 只给 flow 项
        a = randn(rng(), Float32, 2, 4, 2)
        @test planning_l2(a, a) == 0.0f0
        @test planning_l2(a, a .+ 1) ≈ 1.0f0
        @test bev_l2_regularizer(zeros(Float32, 3, 3)) == 0.0f0
        @test_throws DimensionMismatch planning_l2(a, a[:, 1:3, :])
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "v14 动作、奖励、世界模型" begin
        kin = BicycleKinematics(; wheelbase = 2.7f0, dt = 1.0f0)
        straight = zeros(Float32, 2, 2, 1)
        state0 = reshape(Float32[0, 0, 0, 1], 4, 1)
        rolled = rollout_actions(straight; kinematics = kin, state0 = state0)
        @test rolled.xy[1, :, 1] ≈ Float32[1, 2]
        @test rolled.xy[2, :, 1] ≈ zeros(Float32, 2)

        kin_step = BicycleKinematics(; wheelbase = 2.7f0, dt = 0.1f0)
        turn = zeros(Float32, 2, 1, 1)
        turn[1, 1, 1] = Float32(π / 4)
        one = rollout_actions(turn; kinematics = kin_step, state0 = reshape(Float32[0, 0, 0, 4], 4, 1))
        @test one.xy[1, 1, 1] ≈ 0.4f0
        @test one.xy[2, 1, 1] ≈ 0.0f0 atol = 1.0f-6
        @test one.heading[1, 1, 1] ≈ 0.1f0 * 4.0f0 / 2.7f0
        @test one.speed[1, 1, 1] ≈ 4.0f0
        @test_throws ArgumentError rollout_actions(zeros(Float32, 3, 2, 1))

        g = BEVGeometry(bev_h = 2, bev_w = 2, xbound = (-2.0f0, 2.0f0), ybound = (-2.0f0, 2.0f0))
        xy = ones(Float32, 2, 2, 1)
        xy[1, 2, 1] = 2.0f0
        hot_occ = fill(-30.0f0, 3, 4, 1)
        hot_occ[1, 1, 1] = 30.0f0
        cold_occ = fill(-30.0f0, 3, 4, 1)
        @test occupancy_overlap(xy, hot_occ, g)[1] > 0.9f0
        @test occupancy_overlap(xy, cold_occ, g)[1] < 0.1f0
        @test progress_reward(xy)[1] ≈ 1.0f0
        @test arrival_match([2, 1], [2, 3]) == Float32[1, 0]

        speed = ones(Float32, 1, 2, 1)
        sharp = zeros(Float32, 2, 2, 1)
        sharp[1, :, 1] .= 0.4f0
        mild = zeros(Float32, 2, 2, 1)
        @test comfort_cost(sharp, speed; dt = 0.2f0, wheelbase = 2.7f0)[1] >
              comfort_cost(mild, speed; dt = 0.2f0, wheelbase = 2.7f0)[1]
        actions = zeros(Float32, 2, 2, 1)
        r_hot = driving_reward(xy, actions, hot_occ, g; speed = speed)
        r_cold = driving_reward(xy, actions, cold_occ, g; speed = speed)
        @test r_cold[1] > r_hot[1]
        r_arrive = driving_reward(xy, actions, cold_occ, g; speed = speed, arrival = [1.0f0])
        r_miss = driving_reward(xy, actions, cold_occ, g; speed = speed, arrival = [0.0f0])
        @test r_arrive[1] > r_miss[1]

        rewards = reshape(Float32[1, 3, 2, 8], 1, 2, 2)
        hw = reshape(Float32[1, 0], 1, 1, 2)
        adv = advantages_from_rewards(rewards; hard_weights = hw, mode = :positive)
        @test all(adv[:, :, 2] .== 0)
        vp = randn(rng(), Float32, 2, 3, 2)
        vt = randn(rng(), Float32, 2, 3, 2)
        adv_b = reshape(Float32[1, 2], 1, 1, 2)
        hw_b = reshape(Float32[1, 0], 1, 1, 2)
        @test fpo_loss(vp, vt, adv_b; hard_weights = hw_b) ≈ fpo_loss(vp, vt, adv_b .* hw_b)

        wm = ActionWorldModel(; dim = 8, num_heads = 2)
        z0 = randn(rng(), Float32, 8, 3, 2)
        z1 = randn(rng(), Float32, 8, 3, 2)
        act = randn(rng(), Float32, 2, 2) .* 0.1f0
        wloss = world_matching_loss(wm, z0, z1, act; rng = rng())
        @test isfinite(wloss) && wloss >= 0
        latent_draw = sample_optimal_transport(z1;rng=rng())
        @test world_matching_loss(wm,z0,z1,act;times=latent_draw[3],noise=latent_draw[4]) == wloss
        @test_throws DimensionMismatch sample_next_latent(wm,z0,act;x0=z0[:,:,1])
        @test grad_is_finite(m -> world_matching_loss(m, z0, z1, act; rng = rng()), wm)
        nxt = sample_next_latent(wm, z0, act; n_steps = 2, method = :heun, rng = rng())
        @test size(nxt) == size(z0) && all(isfinite, nxt)
        @test_throws ArgumentError sample_next_latent(wm, z0, act; method = :dopri5)
    end

    # ═══════════════════════════════════════════════════════════════════════
    @testset "跟车与变道过拟合" begin
        # Flux Dense/Embedding initialization also uses the task RNG. The rng
        # keyword alone does not seed those layers. A fixed 40-step budget tests
        # actual overfitting rather than relying on chance after eight updates.
        Random.seed!(SEED)
        pipe = local_driving_pipeline(; rng = rng())
        batch = synthetic_driving_batch(pipe; rng = rng())
        H = size(batch.gt_actions, 2)
        half = H ÷ 2
        @test batch.kinds == [:follow, :follow, :lane_left, :lane_right]
        @test batch.route_ids == [1, 1, 2, 3]
        @test size(batch.gt_actions) == (2, H, 4)
        @test size(batch.gt_xy) == (2, H, 4)
        @test all(batch.gt_actions[1, :, 1:2] .== 0)
        @test all(batch.gt_actions[1, 1:half, 3] .≈ 0.15f0)
        @test all(batch.gt_actions[1, (half+1):end, 3] .== 0)
        @test all(batch.gt_actions[1, 1:half, 4] .≈ -0.15f0)
        @test all(isfinite, batch.gt_xy)
        @test_throws ArgumentError fit_scenarios!(pipe, batch; steps = 0)

        before = planning_l2(infer_driving(pipe, batch)["actions"], batch.gt_actions)
        trained = train_driving!(pipe, batch; steps = 40, lr = 5.0f-4)
        losses = trained.losses
        @test trained.model === pipe
        @test length(losses) == 40
        @test all(isfinite, losses)
        @test losses[end] < losses[1]

        pred = infer_driving(pipe, batch)
        actions = pred["actions"]
        @test size(pred["trajectory"]) == size(batch.gt_xy)
        after = planning_l2(actions, batch.gt_actions)
        @test after < before
        follow_steer = mean(abs.(actions[1, :, 1:2]))
        lane_steer = mean(abs.(actions[1, :, 3:4]))
        @test follow_steer < lane_steer
    end
end

include("test_trajectory_metrics.jl")
include("test_flow_objectives.jl")
include("test_transport.jl")
