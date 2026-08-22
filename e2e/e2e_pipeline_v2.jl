### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 86239529-c9eb-4275-8f60-1cb9410a3b9d
begin
    using Flux
    using Flux: glorot_uniform
    using NNlib
    using NNlib: softmax, batched_mul, batched_transpose, batched_adjoint
    using LinearAlgebra
    using Random
    using Statistics
    using Zygote
end


# ╔═╡ e4384c63-90a2-4340-8b3d-d22eb2e9d86d
begin
    # ═══════════════════════════════════════════════════════════════
    # Stage 3: Spatial Transformer (1-3-3, head=4)
    # ═══════════════════════════════════════════════════════════════

    # --- 自定义多头交叉注意力 (带 PE 加在投影前) ---
    struct MultiHeadCrossAttention
        nhead::Int
        head_dim::Int
        scale::Float32
        q_proj::Dense
        k_proj::Dense
        v_proj::Dense
        out_proj::Dense
        attn_drop::Dropout
        out_drop::Dropout
    end
    Flux.@layer MultiHeadCrossAttention

    function MultiHeadCrossAttention(embed_dim::Int, nhead::Int; dropout_rate=0.1)
        @assert embed_dim % nhead == 0
        head_dim = embed_dim ÷ nhead
        scale = Float32(1.0 / sqrt(head_dim))
        return MultiHeadCrossAttention(
            nhead, head_dim, scale,
            Dense(embed_dim => embed_dim),
            Dense(embed_dim => embed_dim),
            Dense(embed_dim => embed_dim),
            Dense(embed_dim => embed_dim),
            Dropout(dropout_rate),
            Dropout(dropout_rate)
        )
    end

    function (mha::MultiHeadCrossAttention)(tgt, src, tgt_pos, src_pos)
        D, N_q, B = size(tgt)
        _, N_k, _ = size(src)
        query_in = tgt_pos !== nothing ? tgt .+ tgt_pos : tgt
        key_in   = src_pos !== nothing ? src .+ src_pos : src
        value_in = src

        Q = mha.q_proj(query_in)
        K = mha.k_proj(key_in)
        V = mha.v_proj(value_in)

        prepare_tensor(x, N) = reshape(
            permutedims(reshape(x, mha.head_dim, mha.nhead, N, B), (1, 3, 2, 4)),
            mha.head_dim, N, mha.nhead * B
        )

        Q_p = prepare_tensor(Q, N_q)
        K_p = prepare_tensor(K, N_k)
        V_p = prepare_tensor(V, N_k)

        scores = batched_mul(batched_adjoint(K_p), Q_p) .* mha.scale
        attn_weights = softmax(scores, dims=1)
        attn_weights = mha.attn_drop(attn_weights)

        out = batched_mul(V_p, attn_weights)
        out = reshape(out, mha.head_dim, N_q, mha.nhead, B)
        out = permutedims(out, (1, 3, 2, 4))
        out = reshape(out, D, N_q, B)
        final_out = mha.out_drop(mha.out_proj(out))
        return final_out
    end

    # --- CrossAttentionLayer ---
    struct CrossAttentionLayer
        attn::MultiHeadCrossAttention
        norm1::LayerNorm
        ffn_linear1::Dense
        ffn_linear2::Dense
        ffn_drop::Dropout
        norm2::LayerNorm
    end
    Flux.@layer CrossAttentionLayer

    function CrossAttentionLayer(embed_dim::Int, nhead::Int, ffn_dim::Int; dropout_rate=0.1)
        return CrossAttentionLayer(
            MultiHeadCrossAttention(embed_dim, nhead; dropout_rate=dropout_rate),
            LayerNorm(embed_dim),
            Dense(embed_dim => ffn_dim, relu),
            Dense(ffn_dim => embed_dim),
            Dropout(dropout_rate),
            LayerNorm(embed_dim)
        )
    end

    function (layer::CrossAttentionLayer)(tgt, src, tgt_pos, src_pos)
        attn_out = layer.attn(tgt, src, tgt_pos, src_pos)
        x = layer.norm1(tgt .+ attn_out)
        ffn_out = layer.ffn_drop(layer.ffn_linear1(x))
        ffn_out = layer.ffn_drop(layer.ffn_linear2(ffn_out))
        out = layer.norm2(x .+ ffn_out)
        return out
    end

    # --- SpatialTransformer ---
    struct SpatialTransformer
        encoder_0
        decoder_1::CrossAttentionLayer
        encoder_1
        decoder_2::CrossAttentionLayer
        encoder_2
    end
    Flux.@layer SpatialTransformer

    build_self_attn_layers(n_layers, embed_dim, nhead, ffn_dim) =
        Chain([CrossAttentionLayer(embed_dim, nhead, ffn_dim) for _ in 1:n_layers]...)

    function SpatialTransformer(; embed_dim=256, nhead=4, ffn_dim=1024,
                                  num_layers_0=1, num_layers_1=3, num_layers_2=3)
        return SpatialTransformer(
            build_self_attn_layers(num_layers_0, embed_dim, nhead, ffn_dim),
            CrossAttentionLayer(embed_dim, nhead, ffn_dim),
            build_self_attn_layers(num_layers_1, embed_dim, nhead, ffn_dim),
            CrossAttentionLayer(embed_dim, nhead, ffn_dim),
            build_self_attn_layers(num_layers_2, embed_dim, nhead, ffn_dim)
        )
    end

    function (model::SpatialTransformer)(bev_query, cam_kv, bev_pos=nothing, cam_pos=nothing)
        run_self_attn(chain, x, pos) = foldl(
            (val, layer) -> layer(val, val, pos, pos), chain.layers, init=x
        )
        out_0 = run_self_attn(model.encoder_0, bev_query, bev_pos)
        out_1_cross = model.decoder_1(out_0, cam_kv, bev_pos, cam_pos)
        out_1 = run_self_attn(model.encoder_1, out_1_cross, bev_pos)
        out_2_cross = model.decoder_2(out_1, cam_kv, bev_pos, cam_pos)
        out_2 = run_self_attn(model.encoder_2, out_2_cross, bev_pos)
        return out_2
    end

    println("Stage 3: SpatialTransformer 定义完成")
end


# ╔═╡ 20354b9c-782d-496a-8fa4-4a22097a1c19
begin
    # ═══════════════════════════════════════════════════════════════
    # Stage 4: Temporal KV Generator
    # ═══════════════════════════════════════════════════════════════
    struct TemporalKVGenerator
        mlp_3blocks
        mlp_2blocks
        bev_w::Int
        bev_h::Int
        xbound::Tuple{Float32, Float32, Float32}
        ybound::Tuple{Float32, Float32, Float32}
        timestamp_scale::Float32
    end
    Flux.@layer TemporalKVGenerator

    function TemporalKVGenerator(;
        bev_w=16, bev_h=40,
        xbound=(-50.0f0, 50.0f0, 4.0f0),
        ybound=(-32.0f0, 32.0f0, 4.0f0),
        timestamp_scale=1f-6
    )
        mlp_3blocks = Chain(
            Dense(16 => 256, relu),
            Dense(256 => 256, relu),
            Dense(256 => 256, relu)
        )
        mlp_2blocks = Chain(
            Dense(256 => 256, relu),
            Dense(256 => 256, relu)
        )
        TemporalKVGenerator(mlp_3blocks, mlp_2blocks,
                            bev_w, bev_h, xbound, ybound, timestamp_scale)
    end

    function (m::TemporalKVGenerator)(bev_feat::AbstractArray, egopose::AbstractArray, timestamp::AbstractArray)
        C, N, T, B = size(bev_feat)
        H, W = m.bev_h, m.bev_w

        # Step 1: 空间位置编码
        x_coords = Float32.(m.xbound[2] .- (0:H) .* m.xbound[3])
        y_coords = Float32.(m.ybound[2] .- (0:W) .* m.ybound[3])

        grid = zeros(Float32, 4, W+1, H+1)
        for i in 1:H+1, j in 1:W+1
            grid[1, j, i] = x_coords[i]
            grid[2, j, i] = y_coords[j]
            grid[3, j, i] = 0.0f0
            grid[4, j, i] = 1.0f0
        end

        grid_flat = reshape(grid, 4, :)
        xy_grid = zeros(Float32, 2, W+1, H+1, T, B)
        for b in 1:B, t in 1:T
            pose_t = egopose[:, :, t, b]
            grid_t_flat = pose_t * grid_flat
            grid_t = reshape(grid_t_flat, 4, W+1, H+1)
            xy_grid[:, :, :, t, b] .= grid_t[1:2, :, :]
        end

        xy_coor = zeros(Float32, 8, W, H, T, B)
        for b in 1:B, t in 1:T, i in 1:H, j in 1:W
            top_left  = xy_grid[:, j, i, t, b]
            top_right = xy_grid[:, j+1, i, t, b]
            bot_left  = xy_grid[:, j, i+1, t, b]
            bot_right = xy_grid[:, j+1, i+1, t, b]
            xy_coor[:, j, i, t, b] .= vcat(top_left, top_right, bot_left, bot_right)
        end

        pose_origin = egopose[1:2, 4, :, :]
        pose_origin_expand = reshape(pose_origin, 2, 1, 1, T, B)
        pose_origin_repeat = repeat(pose_origin_expand, 1, W, H, 1, 1)
        spatial_enc = cat(xy_coor, pose_origin_repeat, dims=1)

        # Step 2: 时间位置编码
        time_sec = timestamp .* m.timestamp_scale
        time_current = time_sec[T:T, :]
        delta_t = time_sec .- time_current

        kernel_k_list = Float32[-1, -2, -4]
        time_encodings = Matrix{Float32}[]
        for k in kernel_k_list
            t_clip = clamp.(delta_t ./ k, 0.0f0, 1.0f0)
            t_exp = 1.0f0 .- exp.(delta_t ./ k)
            push!(time_encodings, t_clip)
            push!(time_encodings, t_exp)
        end

        time_enc_flat = cat(time_encodings..., dims=1)
        time_enc_expand = reshape(time_enc_flat, 6, 1, 1, T, B)
        time_enc = repeat(time_enc_expand, 1, W, H, 1, 1)

        # Step 3: 融合
        pe_xy_coor_time = cat(spatial_enc, time_enc, dims=1)
        pe_flat = reshape(pe_xy_coor_time, 16, :)
        pe = m.mlp_3blocks(pe_flat)
        pe = reshape(pe, 256, W, H, T, B)

        # Step 4: 残差连接
        bev_feat_reshaped = reshape(bev_feat, 256, W, H, T, B)
        feat = bev_feat_reshaped .+ pe
        feat_flat = reshape(feat, 256, :)
        feat_out = m.mlp_2blocks(feat_flat)
        key_value = reshape(feat_out, 256, W*H*T, B)
        return key_value
    end

    println("Stage 4: TemporalKVGenerator 定义完成")
end


# ╔═╡ e6a0c861-55e5-446f-89e3-f813e9fb930d
begin
    # ═══════════════════════════════════════════════════════════════
    # Stage 7: Multimodal Trajectory
    # ═══════════════════════════════════════════════════════════════

    # --- QueryGenerator ---
    struct QueryGenerator
        embed::Embedding
        mlp::Chain
        num_queries::Int
    end
    Flux.@layer QueryGenerator

    function QueryGenerator(num_queries::Int, hidden_dim::Int)
        embed = Embedding(num_queries => hidden_dim)
        mlp = Chain(
            Dense(hidden_dim => hidden_dim, relu),
            Dense(hidden_dim => hidden_dim)
        )
        return QueryGenerator(embed, mlp, num_queries)
    end

    function (m::QueryGenerator)(batch_size::Int)
        indices = 1:m.num_queries
        q_embedded = m.embed(indices)
        q = m.mlp(q_embedded)
        q_expanded = repeat(q, 1, 1, batch_size)
        return q_expanded
    end

    # --- CartesianFusion ---
    struct CartesianFusion
        reduce_dim::Dense
    end
    Flux.@layer CartesianFusion

    CartesianFusion(hidden_dim::Int) = CartesianFusion(Dense(hidden_dim * 2 => hidden_dim))

    function (m::CartesianFusion)(ref_q::AbstractArray, dlp_q::AbstractArray)
        dim, n_ref, B = size(ref_q)
        _,   n_dlp, _ = size(dlp_q)
        ref_q_reshaped = reshape(ref_q, dim, 1, n_ref, B)
        ref_repeated = repeat(ref_q_reshaped, 1, n_dlp, 1, 1)
        ref_flat = reshape(ref_repeated, dim, n_ref * n_dlp, B)
        dlp_q_reshaped = reshape(dlp_q, dim, n_dlp, 1, B)
        dlp_repeated = repeat(dlp_q_reshaped, 1, 1, n_ref, 1)
        dlp_flat = reshape(dlp_repeated, dim, n_ref * n_dlp, B)
        cat_features = vcat(ref_flat, dlp_flat)
        fused_q = m.reduce_dim(cat_features)
        return fused_q
    end

    # --- MultimodalTrajectoryModel ---
    struct MultimodalTrajectoryModel
        ref_generator::QueryGenerator
        dlp_generator::QueryGenerator
        ref_attention::MultiHeadAttention
        dlp_attention::MultiHeadAttention
        fusion::CartesianFusion
    end
    Flux.@layer MultimodalTrajectoryModel

    function MultimodalTrajectoryModel(; hidden_dim=256, num_ref=10, num_dlp=6, num_heads=8)
        return MultimodalTrajectoryModel(
            QueryGenerator(num_ref, hidden_dim),
            QueryGenerator(num_dlp, hidden_dim),
            MultiHeadAttention(hidden_dim, nheads=num_heads),
            MultiHeadAttention(hidden_dim, nheads=num_heads),
            CartesianFusion(hidden_dim)
        )
    end

    function (m::MultimodalTrajectoryModel)(feat::AbstractArray)
        batch_size = size(feat, 3)
        q_ref = m.ref_generator(batch_size)
        q_ref, _ = m.ref_attention(q_ref, feat, feat)
        q_dlp = m.dlp_generator(batch_size)
        q_fused = m.fusion(q_ref, q_dlp)
        q_fused, _ = m.dlp_attention(q_fused, feat, feat)
        final_output = hcat(q_ref, q_fused)
        return final_output
    end

    println("Stage 7: MultimodalTrajectoryModel 定义完成")
end


# ╔═╡ 8c4f8aca-f631-4fd9-b476-230a1afa333b
begin
    # ═══════════════════════════════════════════════════════════════
    # 可视化工具 - 位置编码可视化
    # ═══════════════════════════════════════════════════════════════

    """
    可视化2D Sin-Cos位置编码（用于KVGenerator）
    """
    function visualize_2d_sincos_pe(W::Int, H::Int, dim::Int; save_path=nothing)
        pe = generate_2d_sincos_pos_embed(W, H, dim)
        # pe: [W, H, dim]

        println("\n=== 2D Sin-Cos 位置编码可视化 ===")
        println("Shape: ($W, $H, $dim)")
        println("位置编码范围: [$(minimum(pe)), $(maximum(pe))]")

        # 可视化前4个维度的空间分布
        fig_data = []
        for i in 1:min(4, dim)
            slice = pe[:, :, i]
            push!(fig_data, ("Dim $i", slice))
        end

        println("前4个维度的统计:")
        for (name, data) in fig_data
            println("  $name: mean=$(mean(data)), std=$(std(data))")
        end

        return pe, fig_data
    end

    """
    可视化2D BEV位置编码（用于ContentDrivenQueryGenerator）
    """
    function visualize_2d_bev_pe(bev_h, bev_w, query_dim, xbound, ybound, meter_per_pixel)
        pe = generate_2d_pe(bev_h, bev_w, query_dim, xbound, ybound, meter_per_pixel)
        # pe: [query_dim, bev_h*bev_w, 1]

        println("\n=== 2D BEV 位置编码可视化 ===")
        println("Shape: ($query_dim, $(bev_h*bev_w), 1)")
        println("BEV Grid: $bev_h × $bev_w")
        println("位置编码范围: [$(minimum(pe)), $(maximum(pe))]")

        # Reshape to spatial format
        pe_spatial = reshape(pe[:, :, 1], query_dim, bev_w, bev_h)

        # 可视化X和Y的sin/cos分量
        d_half = query_dim ÷ 2
        x_sin = pe_spatial[1:2:d_half, :, :]  # X的sin分量
        x_cos = pe_spatial[2:2:d_half, :, :]  # X的cos分量
        y_sin = pe_spatial[(d_half+1):2:end, :, :]  # Y的sin分量
        y_cos = pe_spatial[(d_half+2):2:end, :, :]  # Y的cos分量

        println("X-sin分量: size=$(size(x_sin)), range=[$(minimum(x_sin)), $(maximum(x_sin))]")
        println("X-cos分量: size=$(size(x_cos)), range=[$(minimum(x_cos)), $(maximum(x_cos))]")
        println("Y-sin分量: size=$(size(y_sin)), range=[$(minimum(y_sin)), $(maximum(y_sin))]")
        println("Y-cos分量: size=$(size(y_cos)), range=[$(minimum(y_cos)), $(maximum(y_cos))]")

        return pe, Dict(
            "x_sin" => x_sin,
            "x_cos" => x_cos,
            "y_sin" => y_sin,
            "y_cos" => y_cos
        )
    end

    """
    可视化Temporal位置编码
    """
    function visualize_temporal_pe(T::Int=16)
        println("\n=== Temporal 位置编码可视化 ===")

        # 模拟时间戳
        timestamp = Float32.(1:T) .* 100000.0f0
        timestamp_scale = 1f-6
        time_sec = timestamp .* timestamp_scale
        time_current = time_sec[T:T]
        delta_t = time_sec .- time_current

        println("时间范围: $(delta_t[1]) ~ $(delta_t[end]) 秒")

        # 计算3种kernel的编码
        kernel_k_list = Float32[-1, -2, -4]
        encodings = Dict()

        for (idx, k) in enumerate(kernel_k_list)
            t_clip = clamp.(delta_t ./ k, 0.0f0, 1.0f0)
            t_exp = 1.0f0 .- exp.(delta_t ./ k)

            encodings["kernel_$(k)_clip"] = t_clip
            encodings["kernel_$(k)_exp"] = t_exp

            println("Kernel k=$k:")
            println("  Clip: range=[$(minimum(t_clip)), $(maximum(t_clip))]")
            println("  Exp:  range=[$(minimum(t_exp)), $(maximum(t_exp))]")
        end

        return encodings
    end

    println("位置编码可视化工具定义完成")
end


# ╔═╡ 12a7f11f-c4a2-4148-bff9-e9a7e3ce536e
begin
    # ═══════════════════════════════════════════════════════════════
    # 可视化工具 - 注意力权重可视化
    # ═══════════════════════════════════════════════════════════════

    # --- 修改MultiHeadCrossAttention以返回注意力权重 ---
    struct MultiHeadCrossAttentionWithVis
        nhead::Int
        head_dim::Int
        scale::Float32
        q_proj::Dense
        k_proj::Dense
        v_proj::Dense
        out_proj::Dense
        attn_drop::Dropout
        out_drop::Dropout
    end
    Flux.@layer MultiHeadCrossAttentionWithVis

    function MultiHeadCrossAttentionWithVis(embed_dim::Int, nhead::Int; dropout_rate=0.1)
        @assert embed_dim % nhead == 0
        head_dim = embed_dim ÷ nhead
        scale = Float32(1.0 / sqrt(head_dim))
        return MultiHeadCrossAttentionWithVis(
            nhead, head_dim, scale,
            Dense(embed_dim => embed_dim),
            Dense(embed_dim => embed_dim),
            Dense(embed_dim => embed_dim),
            Dense(embed_dim => embed_dim),
            Dropout(dropout_rate),
            Dropout(dropout_rate)
        )
    end

    function (mha::MultiHeadCrossAttentionWithVis)(tgt, src, tgt_pos, src_pos; return_attn=false)
        D, N_q, B = size(tgt)
        _, N_k, _ = size(src)
        query_in = tgt_pos !== nothing ? tgt .+ tgt_pos : tgt
        key_in   = src_pos !== nothing ? src .+ src_pos : src
        value_in = src

        Q = mha.q_proj(query_in)
        K = mha.k_proj(key_in)
        V = mha.v_proj(value_in)

        prepare_tensor(x, N) = reshape(
            permutedims(reshape(x, mha.head_dim, mha.nhead, N, B), (1, 3, 2, 4)),
            mha.head_dim, N, mha.nhead * B
        )

        Q_p = prepare_tensor(Q, N_q)
        K_p = prepare_tensor(K, N_k)
        V_p = prepare_tensor(V, N_k)

        scores = batched_mul(batched_adjoint(K_p), Q_p) .* mha.scale
        attn_weights = softmax(scores, dims=1)
        attn_weights_dropped = mha.attn_drop(attn_weights)

        out = batched_mul(V_p, attn_weights_dropped)
        out = reshape(out, mha.head_dim, N_q, mha.nhead, B)
        out = permutedims(out, (1, 3, 2, 4))
        out = reshape(out, D, N_q, B)
        final_out = mha.out_drop(mha.out_proj(out))

        if return_attn
            # 返回注意力权重 [N_k, N_q, nhead*B]
            attn_vis = reshape(attn_weights, N_k, N_q, mha.nhead, B)
            return final_out, attn_vis
        else
            return final_out
        end
    end

    """
    可视化注意力权重
    attn_weights: [N_k, N_q, nhead, B]
    """
    function visualize_attention_weights(attn_weights::AbstractArray;
                                          head_idx=1,
                                          batch_idx=1,
                                          query_range=nothing,
                                          key_range=nothing)
        N_k, N_q, nhead, B = size(attn_weights)

        println("\n=== 注意力权重可视化 ===")
        println("Shape: [N_k=$N_k, N_q=$N_q, nhead=$nhead, B=$B]")
        println("选择: Head $head_idx, Batch $batch_idx")

        # 提取指定head和batch的注意力
        attn_map = attn_weights[:, :, head_idx, batch_idx]  # [N_k, N_q]

        # 应用范围裁剪
        if query_range !== nothing
            attn_map = attn_map[:, query_range]
        end
        if key_range !== nothing
            attn_map = attn_map[key_range, :]
        end

        println("注意力图尺寸: $(size(attn_map))")
        println("数值范围: [$(minimum(attn_map)), $(maximum(attn_map))]")
        println("每个query的注意力和: $(sum(attn_map, dims=1)[1:min(5, end)])")

        # 统计信息
        println("\n注意力统计:")
        println("  平均值: $(mean(attn_map))")
        println("  标准差: $(std(attn_map))")
        println("  最大值位置: $(argmax(attn_map))")

        # 分析每个query的注意力分布
        max_attn_per_query = maximum(attn_map, dims=1)[1, :]
        println("  每个query的最大注意力: mean=$(mean(max_attn_per_query)), std=$(std(max_attn_per_query))")

        return attn_map
    end

    """
    对比多个head的注意力模式
    """
    function compare_attention_heads(attn_weights::AbstractArray, batch_idx=1)
        N_k, N_q, nhead, B = size(attn_weights)

        println("\n=== 多头注意力对比 ===")
        println("总共 $nhead 个头")

        head_stats = []
        for h in 1:nhead
            attn_h = attn_weights[:, :, h, batch_idx]
            entropy = -sum(attn_h .* log.(attn_h .+ 1e-8), dims=1)

            stats = Dict(
                "head" => h,
                "mean" => mean(attn_h),
                "std" => std(attn_h),
                "max" => maximum(attn_h),
                "entropy_mean" => mean(entropy),
                "sparsity" => sum(attn_h .< 0.01) / length(attn_h)
            )
            push!(head_stats, stats)

            println("Head $h: mean=$(round(stats["mean"], digits=4)), " *
                    "std=$(round(stats["std"], digits=4)), " *
                    "entropy=$(round(stats["entropy_mean"], digits=2)), " *
                    "sparsity=$(round(stats["sparsity"]*100, digits=1))%")
        end

        return head_stats
    end

    println("注意力可视化工具定义完成")
end


# ╔═╡ 4776d9f4-0c5a-4f94-8ce3-34c49f049010
begin
    # ═══════════════════════════════════════════════════════════════
    # 训练循环骨架
    # ═══════════════════════════════════════════════════════════════

    # --- 多任务损失函数 ---
    struct MultiTaskLoss
        flow_weight::Float32
        planning_weight::Float32
        bev_weight::Float32
    end

    function (loss_fn::MultiTaskLoss)(model_output::Dict, ground_truth::Dict)
        losses = Dict{String, Float32}()

        # 1. Flow matching loss (主损失)
        if haskey(model_output, "loss")
            losses["flow"] = model_output["loss"]
        end

        # 2. Planning trajectory MSE loss (辅助损失)
        if haskey(ground_truth, "trajectory") && haskey(model_output, "trajectory")
            traj_pred = model_output["trajectory"]
            traj_gt = ground_truth["trajectory"]
            losses["planning"] = mean((traj_pred .- traj_gt).^2)
        end

        # 3. BEV feature loss (可选)
        if haskey(ground_truth, "bev_feat") && haskey(model_output, "plan_bev")
            bev_pred = model_output["plan_bev"]
            bev_gt = ground_truth["bev_feat"]
            losses["bev"] = mean((bev_pred .- bev_gt).^2)
        end

        # 计算总损失
        total_loss = 0.0f0
        if haskey(losses, "flow")
            total_loss += loss_fn.flow_weight * losses["flow"]
        end
        if haskey(losses, "planning")
            total_loss += loss_fn.planning_weight * losses["planning"]
        end
        if haskey(losses, "bev")
            total_loss += loss_fn.bev_weight * losses["bev"]
        end

        losses["total"] = total_loss
        return losses
    end

    # --- 训练一个epoch ---
    function train_one_epoch!(model, dataloader, optimizer, loss_fn;
                               log_interval=10,
                               grad_clip=1.0f0)
        total_losses = Dict{String, Float32}()
        num_batches = 0

        println("\n开始训练...")

        for (batch_idx, batch) in enumerate(dataloader)
            # Forward pass
            output = model(
                batch["cam_feat"],
                batch["cam_content_weights"],
                batch["egopose"],
                batch["timestamp"],
                batch["sdmap_feat"],
                batch["agent_feats"],
                batch["static_feats"],
                batch["tfl_feats"];
                gt_traj=batch["gt_traj"],
                mode=:train
            )

            # Compute losses
            losses = loss_fn(output, batch)

            # Backward pass
            grads = Flux.gradient(model) do m
                # 重新前向传播以计算梯度
                out = m(
                    batch["cam_feat"],
                    batch["cam_content_weights"],
                    batch["egopose"],
                    batch["timestamp"],
                    batch["sdmap_feat"],
                    batch["agent_feats"],
                    batch["static_feats"],
                    batch["tfl_feats"];
                    gt_traj=batch["gt_traj"],
                    mode=:train
                )
                loss_fn(out, batch)["total"]
            end

            # Gradient clipping
            if grad_clip > 0
                Flux.clipnorm!(grads[1], grad_clip)
            end

            # Update parameters
            Flux.update!(optimizer, model, grads[1])

            # 累积损失
            for (k, v) in losses
                total_losses[k] = get(total_losses, k, 0.0f0) + v
            end
            num_batches += 1

            # 定期打印
            if batch_idx % log_interval == 0
                avg_loss = losses["total"]
                print("Batch $batch_idx: ")
                for (k, v) in losses
                    print("$k=$(round(v, digits=4)) ")
                end
                println()
            end
        end

        # 计算平均损失
        avg_losses = Dict(k => v / num_batches for (k, v) in total_losses)
        return avg_losses
    end

    # --- 验证函数 ---
    function validate(model, dataloader, loss_fn)
        total_losses = Dict{String, Float32}()
        num_batches = 0

        println("\n开始验证...")

        for batch in dataloader
            # Forward pass (no gradient)
            output = model(
                batch["cam_feat"],
                batch["cam_content_weights"],
                batch["egopose"],
                batch["timestamp"],
                batch["sdmap_feat"],
                batch["agent_feats"],
                batch["static_feats"],
                batch["tfl_feats"];
                gt_traj=batch["gt_traj"],
                mode=:train
            )

            # Compute losses
            losses = loss_fn(output, batch)

            for (k, v) in losses
                total_losses[k] = get(total_losses, k, 0.0f0) + v
            end
            num_batches += 1
        end

        # 计算平均损失
        avg_losses = Dict(k => v / num_batches for (k, v) in total_losses)

        print("Validation: ")
        for (k, v) in avg_losses
            print("$k=$(round(v, digits=4)) ")
        end
        println()

        return avg_losses
    end

    # --- 完整训练循环 ---
    function train_model(model, train_loader, val_loader;
                         num_epochs=10,
                         learning_rate=1e-4,
                         loss_weights=(1.0f0, 0.1f0, 0.05f0),
                         save_dir="checkpoints")

        # 初始化
        optimizer = Flux.Adam(learning_rate)
        loss_fn = MultiTaskLoss(loss_weights...)

        mkpath(save_dir)

        best_val_loss = Inf
        training_history = Dict(
            "train_loss" => Float32[],
            "val_loss" => Float32[]
        )

        println("=" ^ 60)
        println("开始训练: $num_epochs epochs")
        println("学习率: $learning_rate")
        println("损失权重: flow=$(loss_weights[1]), planning=$(loss_weights[2]), bev=$(loss_weights[3])")
        println("=" ^ 60)

        for epoch in 1:num_epochs
            println("\nEpoch $epoch/$num_epochs")
            println("-" ^ 60)

            # 训练
            train_losses = train_one_epoch!(model, train_loader, optimizer, loss_fn)
            push!(training_history["train_loss"], train_losses["total"])

            println("\nTrain Summary:")
            for (k, v) in train_losses
                println("  $k: $(round(v, digits=6))")
            end

            # 验证
            val_losses = validate(model, val_loader, loss_fn)
            push!(training_history["val_loss"], val_losses["total"])

            # 保存最佳模型
            if val_losses["total"] < best_val_loss
                best_val_loss = val_losses["total"]
                # checkpoint_path = joinpath(save_dir, "best_model_epoch_$epoch.bson")
                # save_checkpoint(model, checkpoint_path)
                println("\n✓ 新的最佳模型! Val Loss: $(round(best_val_loss, digits=6))")
            end

            # 保存定期checkpoint
            if epoch % 5 == 0
                # checkpoint_path = joinpath(save_dir, "model_epoch_$epoch.bson")
                # save_checkpoint(model, checkpoint_path)
                println("✓ Checkpoint saved at epoch $epoch")
            end
        end

        println("\n" * "=" ^ 60)
        println("训练完成!")
        println("最佳验证损失: $(round(best_val_loss, digits=6))")
        println("=" ^ 60)

        return training_history
    end

    # --- Mock DataLoader (用于测试) ---
    struct MockDataLoader
        num_batches::Int
        batch_size::Int
        data_config::Dict
    end

    function Base.iterate(loader::MockDataLoader, state=1)
        if state > loader.num_batches
            return nothing
        end

        cfg = loader.data_config
        batch = Dict(
            "cam_feat" => randn(Float32, cfg["W"], cfg["H"], 512, cfg["N_cam"], loader.batch_size),
            "cam_content_weights" => randn(Float32, cfg["N_cam"]*cfg["H"]*cfg["W"], cfg["bev_grid"], loader.batch_size),
            "egopose" => repeat(reshape(Matrix{Float32}(I, 4, 4), 4, 4, 1, 1), 1, 1, cfg["T"], loader.batch_size),
            "timestamp" => Float32.(repeat(1:cfg["T"], 1, loader.batch_size)) .* 100000.0f0,
            "sdmap_feat" => randn(Float32, 256, cfg["N_sdmap"], loader.batch_size),
            "agent_feats" => randn(Float32, 256, cfg["T_hist"], loader.batch_size),
            "static_feats" => randn(Float32, 256, cfg["T_hist"], loader.batch_size),
            "tfl_feats" => randn(Float32, 256, cfg["T_hist"], loader.batch_size),
            "gt_traj" => randn(Float32, 2, 40, loader.batch_size),
            "trajectory" => randn(Float32, 2, 40, loader.batch_size)
        )

        return (batch, state + 1)
    end

    Base.length(loader::MockDataLoader) = loader.num_batches

    println("训练循环骨架定义完成")
end


# ╔═╡ 5b5507eb-8029-4eb9-b591-c822bff93c85
begin
    # ═══════════════════════════════════════════════════════════════
    # 工具函数
    # ═══════════════════════════════════════════════════════════════

    # --- 2D Sin-Cos 位置编码 (KVGenerator 用) ---
    function generate_2d_sincos_pos_embed(W::Int, H::Int, dim::Int; base::Float32=10000.0f0)
        half_dim = div(dim, 2)
        pos_x = zeros(Float32, W, H, half_dim)
        pos_y = zeros(Float32, W, H, half_dim)
        for y in 1:H, x in 1:W
            x_norm = Float32(x / W * 2π)
            y_norm = Float32(y / H * 2π)
            for i in 0:(half_dim - 1)
                freq = base ^ (-2.0f0 * div(i, 2) / half_dim)
                if i % 2 == 0
                    pos_x[x, y, i+1] = sin(x_norm * freq)
                    pos_y[x, y, i+1] = sin(y_norm * freq)
                else
                    pos_x[x, y, i+1] = cos(x_norm * freq)
                    pos_y[x, y, i+1] = cos(y_norm * freq)
                end
            end
        end
        return cat(pos_y, pos_x, dims=3)
    end

    # --- 2D BEV 位置编码 (ContentDrivenQueryGenerator 用) ---
    function generate_2d_pe(bev_h, bev_w, query_dim, xbound, ybound, meter_per_pixel)
        @assert query_dim % 4 == 0 "query_dim 必须是 4 的倍数"
        d_half = query_dim ÷ 2
        pe = zeros(Float32, query_dim, bev_h, bev_w)
        div_term = 10000.0f0 .^ ((0:2:d_half-1) ./ Float32(d_half))
        for v in 1:bev_h, u in 1:bev_w
            x = xbound[2] - ((u - 1) + 0.5f0) * meter_per_pixel[1]
            y = ybound[2] - ((v - 1) + 0.5f0) * meter_per_pixel[2]
            pe[:, v, u] = vcat(sin.(x ./ div_term), cos.(x ./ div_term),
                               sin.(y ./ div_term), cos.(y ./ div_term))
        end
        return reshape(pe, query_dim, bev_h * bev_w, 1)
    end

    # --- 正弦时间嵌入 (Flow Matching 用) ---
    function sinusoidal_embedding(time_steps::AbstractVector, dim::Int;
                                  min_period=4e-3, max_period=4.0)
        B = length(time_steps)
        emb = zeros(Float32, dim, B)
        half_dim = dim ÷ 2
        for i in 1:half_dim
            fraction = (i - 1) / (half_dim - 1)
            period = min_period * (max_period / min_period)^fraction
            freq = 2π / period
            emb[2i-1, :] = sin.(time_steps .* freq)
            emb[2i, :] = cos.(time_steps .* freq)
        end
        return emb
    end

    # --- 轨迹归一化 ---
    function normalize_xy(traj::AbstractArray)
        mean_x, mean_y = 21.7872f0, 0.0f0
        std_x, std_y = 25.926981f0, 2.0f0
        traj_norm = similar(traj)
        traj_norm[1, :, :] = (traj[1, :, :] .- mean_x) ./ std_x
        traj_norm[2, :, :] = (traj[2, :, :] .- mean_y) ./ std_y
        return traj_norm
    end

    function unnormalize_xy(traj_norm::AbstractArray)
        traj = similar(traj_norm)
        traj[1, :, :] = traj_norm[1, :, :] .* 25.926981f0 .+ 21.7872f0
        traj[2, :, :] = traj_norm[2, :, :] .* 2.0f0
        return traj
    end

    println("工具函数定义完成")
end


# ╔═╡ 3d6cda01-a99a-4094-8e43-7f8a767cecae
begin
    # ═══════════════════════════════════════════════════════════════
    # Stage 1: KV Generator (8路相机 → KV)
    # ═══════════════════════════════════════════════════════════════
    struct KVGenerator
        feat_mlp::Chain
        cam_embed::Flux.Embedding
        in_channels::Int
        out_channels::Int
        num_cameras::Int
    end
    Flux.@layer KVGenerator

    function KVGenerator(; in_channels=512, out_channels=256, num_cameras=8)
        feat_mlp = Chain(
            Conv((1, 1), in_channels => out_channels, relu),
            Conv((1, 1), out_channels => out_channels)
        )
        cam_embed = Flux.Embedding(num_cameras, out_channels)
        return KVGenerator(feat_mlp, cam_embed, in_channels, out_channels, num_cameras)
    end

    function (m::KVGenerator)(cam_feat::AbstractArray{T, 5}) where T
        W, H, C, N, B = size(cam_feat)
        feat_folded = reshape(cam_feat, W, H, C, N * B)
        feat_proj = m.feat_mlp(feat_folded)
        feat_proj = reshape(feat_proj, W, H, m.out_channels, N, B)

        pos_2d = generate_2d_sincos_pos_embed(W, H, m.out_channels)
        pos_2d = reshape(pos_2d, W, H, m.out_channels, 1, 1)

        cam_idx = 1:N
        cam_emb = m.cam_embed(cam_idx)
        cam_emb = reshape(cam_emb, 1, 1, m.out_channels, N, 1)

        pos = pos_2d .+ cam_emb
        cam_feat_with_pe = feat_proj .+ pos
        kv = reshape(cam_feat_with_pe, m.out_channels, N * H * W, B)
        return kv
    end

    println("Stage 1: KVGenerator 定义完成")
end


# ╔═╡ 4520acbc-840d-4821-8b89-c46d997be9bb
begin
    # ═══════════════════════════════════════════════════════════════
    # Stage 2: BEV Query Generators
    # ═══════════════════════════════════════════════════════════════

    # --- ContentDrivenQueryGenerator (refpath 用) ---
    struct ContentDrivenQueryGenerator
        mlp::Chain
        bev_h::Int
        bev_w::Int
        query_dim::Int
        xbound::Tuple{Float32, Float32}
        ybound::Tuple{Float32, Float32}
        meter_per_pixel::Tuple{Float32, Float32}
        bev_2d_pe::Array{Float32, 3}
    end
    Flux.@layer ContentDrivenQueryGenerator

    function ContentDrivenQueryGenerator(
        in_channels::Int, query_dim::Int=256;
        bev_h::Int, bev_w::Int,
        xbound::Tuple{Float32, Float32}, ybound::Tuple{Float32, Float32},
        meter_per_pixel::Tuple{Float32, Float32}
    )
        mlp = Chain(
            Dense(in_channels => query_dim),
            BatchNorm(query_dim, relu),
            Dense(query_dim => query_dim),
            BatchNorm(query_dim, relu)
        )
        bev_2d_pe = generate_2d_pe(bev_h, bev_w, query_dim, xbound, ybound, meter_per_pixel)
        return ContentDrivenQueryGenerator(mlp, bev_h, bev_w, query_dim,
                                           xbound, ybound, meter_per_pixel, bev_2d_pe)
    end

    function (m::ContentDrivenQueryGenerator)(cam_feature::AbstractArray,
cam_content_query_weights::AbstractArray)
        query_content = NNlib.batched_mul(cam_feature, cam_content_query_weights)
        C_in, seq_len, batch_size = size(query_content)
        query_content_2d = reshape(query_content, C_in, seq_len * batch_size)
        query_transformed_2d = m.mlp(query_content_2d)
        C_out = size(query_transformed_2d, 1)
        query_transformed = reshape(query_transformed_2d, C_out, seq_len, batch_size)
        query_out = query_transformed .+ m.bev_2d_pe
        return query_out
    end

    # --- BEVQueryGenerator (ld/od/heatmap 用) ---
    struct BEVQueryGenerator
        bev_h::Int
        bev_w::Int
        query_dim::Int
        grid_embed::Matrix{Float32}
        row_embed::Matrix{Float32}
        col_embed::Matrix{Float32}
    end
    Flux.@layer BEVQueryGenerator

    function BEVQueryGenerator(bev_h::Int, bev_w::Int, query_dim::Int)
        @assert query_dim % 2 == 0 "query_dim 必须是偶数"
        grid_embed = randn(Float32, query_dim, bev_h * bev_w) .* 0.02f0
        row_embed = randn(Float32, query_dim ÷ 2, bev_h) .* 0.02f0
        col_embed = randn(Float32, query_dim ÷ 2, bev_w) .* 0.02f0
        return BEVQueryGenerator(bev_h, bev_w, query_dim, grid_embed, row_embed, col_embed)
    end

    function (m::BEVQueryGenerator)(batch_size::Int)
        h, w, d = m.bev_h, m.bev_w, m.query_dim
        d_half = d ÷ 2
        row_expanded = reshape(m.row_embed, d_half, h, 1)
        col_expanded = reshape(m.col_embed, d_half, 1, w)
        row_grid = repeat(row_expanded, 1, 1, w)
        col_grid = repeat(col_expanded, 1, h, 1)
        cr_embed = vcat(col_grid, row_grid)
        cr_embed_flat = reshape(cr_embed, d, h * w)
        query = m.grid_embed .+ cr_embed_flat
        query_batched = repeat(query, 1, 1, batch_size)
        return query_batched
    end

    println("Stage 2: BEV Query Generators 定义完成")
end


# ╔═╡ 4270d50e-2a00-4a6e-9178-da1acbfaf346
begin
    # ═══════════════════════════════════════════════════════════════
    # Stage 6: Heatmap 生成
    # ═══════════════════════════════════════════════════════════════

    # --- FusionBlock (交叉注意力 + 自注意力 + FFN) ---
    struct FusionBlock
        cross_attn::MultiHeadAttention
        ln_q1::LayerNorm
        ln_kv1::LayerNorm
        self_attn::MultiHeadAttention
        ln_q2::LayerNorm
        ffn::Chain
        ln_ffn::LayerNorm
    end
    Flux.@layer FusionBlock

    function FusionBlock(dim::Int; heads::Int=8, ffn_dim::Int=1024)
        return FusionBlock(
            MultiHeadAttention(dim; nheads=heads),
            LayerNorm(dim), LayerNorm(dim),
            MultiHeadAttention(dim; nheads=heads),
            LayerNorm(dim),
            Chain(Dense(dim => ffn_dim, relu), Dense(ffn_dim => dim)),
            LayerNorm(dim)
        )
    end

    function (m::FusionBlock)(query_target, memory; mask=nothing)
        q_norm1 = m.ln_q1(query_target)
        kv_norm = m.ln_kv1(memory)
        attn_out1 = m.cross_attn(q_norm1, kv_norm, kv_norm)[1]
        query_target = query_target .+ attn_out1

        q_norm2 = m.ln_q2(query_target)
        attn_out2 = m.self_attn(q_norm2, q_norm2, q_norm2; mask=mask)[1]
        query_target = query_target .+ attn_out2

        ffn_out = m.ffn(m.ln_ffn(query_target))
        query_target = query_target .+ ffn_out
        return query_target
    end

    # --- HeatmapTransformer ---
    struct HeatmapTransformer
        blocks::Vector{FusionBlock}
    end
    Flux.@layer HeatmapTransformer
    HeatmapTransformer(dim::Int, num_layers::Int) =
        HeatmapTransformer([FusionBlock(dim) for _ in 1:num_layers])

    function (m::HeatmapTransformer)(query_target, memory; mask=nothing)
        out = query_target
        for block in m.blocks
            out = block(out, memory; mask=mask)
        end
        return out
    end

    # --- BEVHeatmapFusionModule ---
    struct BEVHeatmapFusionModule
        query_generator::BEVQueryGenerator
        transformer::HeatmapTransformer
        num_queries::Int
    end
    Flux.@layer BEVHeatmapFusionModule

    function BEVHeatmapFusionModule(; bev_h=20, bev_w=8, dim=256, transformer_layers=2)
        q_gen = BEVQueryGenerator(bev_h, bev_w, dim)
        transformer = HeatmapTransformer(dim, transformer_layers)
        num_queries = bev_h * bev_w
        return BEVHeatmapFusionModule(q_gen, transformer, num_queries)
    end

    function (m::BEVHeatmapFusionModule)(bev_feat, sdmap_feat; mask=nothing)
        W, H, C, B = size(bev_feat)
        queries = m.query_generator(B)
        target = cat(queries, sdmap_feat, dims=2)
        memory = reshape(bev_feat, C, W * H, B)
        enhanced_target = m.transformer(target, memory; mask=mask)
        feat = enhanced_target[:, 1:m.num_queries, :]
        return feat
    end

    println("Stage 6: Heatmap 模块定义完成")
end


# ╔═╡ dbdfa828-39d5-40b0-84a4-e06836e19572
begin
    # ═══════════════════════════════════════════════════════════════
    # Stage 8: Flow Matching Planning Head
    # ═══════════════════════════════════════════════════════════════

    # --- LearnableQuery ---
    struct LearnableQuery
        weight::AbstractArray
    end
    Flux.@layer LearnableQuery

    LearnableQuery(dim::Int, num_query::Int) = LearnableQuery(glorot_uniform(dim, num_query))

    function (lq::LearnableQuery)(batch_size::Int)
        repeat(lq.weight, 1, 1, batch_size)
    end

    # --- FlowMHA
    struct FlowMHA
        num_heads::Int
        head_dim::Int
        q_proj::Dense
        k_proj::Dense
        v_proj::Dense
        out_proj::Dense
    end
    Flux.@layer FlowMHA

    function FlowMHA(embed_dim::Int, num_heads::Int)
        @assert embed_dim % num_heads == 0
        head_dim = embed_dim ÷ num_heads
        FlowMHA(
            num_heads, head_dim,
            Dense(embed_dim => embed_dim, bias=false),
            Dense(embed_dim => embed_dim, bias=false),
            Dense(embed_dim => embed_dim, bias=false),
            Dense(embed_dim => embed_dim, bias=false)
        )
    end

    function (mha::FlowMHA)(query, key, value; mask=nothing)
        Dim, SeqQ, B = size(query)
        SeqK = size(key, 2)
        Q = reshape(mha.q_proj(query), mha.head_dim, mha.num_heads, SeqQ, B)
        K = reshape(mha.k_proj(key), mha.head_dim, mha.num_heads, SeqK, B)
        V = reshape(mha.v_proj(value), mha.head_dim, mha.num_heads, SeqK, B)
        Q = reshape(Q, mha.head_dim, SeqQ, B * mha.num_heads)
        K = reshape(K, mha.head_dim, SeqK, B * mha.num_heads)
        V = reshape(V, mha.head_dim, SeqK, B * mha.num_heads)
        scores = batched_mul(batched_transpose(Q), K) ./ Float32(sqrt(mha.head_dim))
        if mask !== nothing
            scores = scores .+ mask
        end
        attn_weights = softmax(scores, dims=2)
        context = batched_mul(V, batched_transpose(attn_weights))
        context = reshape(context, Dim, SeqQ, B)
        return mha.out_proj(context)
    end

    # --- SceneContextEncoder ---
    struct SceneContextEncoder
        agent_pos_emb::Embedding
        static_pos_emb::Embedding
        tfl_pos_emb::Embedding
        ego_query::LearnableQuery
        social_query::LearnableQuery
        map_query::LearnableQuery
        bev_query::LearnableQuery
        tfl_query::LearnableQuery
        sdmap_query::LearnableQuery
        ego_temporal_attn::FlowMHA
        social_temporal_attn::FlowMHA
        map_temporal_attn::FlowMHA
        bev_fusion_attn::FlowMHA
        tfl_temporal_attn::FlowMHA
        sdmap_temporal_attn::FlowMHA
    end
    Flux.@layer SceneContextEncoder

    function SceneContextEncoder(; hidden_dim=256, bev_queries=640,
                                   num_temporal_frames=16)
        SceneContextEncoder(
            Embedding(num_temporal_frames => 96),
            Embedding(num_temporal_frames => 96),
            Embedding(num_temporal_frames => 96),
            LearnableQuery(hidden_dim, 1),
            LearnableQuery(hidden_dim, 1),
            LearnableQuery(hidden_dim, 1),
            LearnableQuery(hidden_dim, bev_queries),
            LearnableQuery(hidden_dim, 1),
            LearnableQuery(hidden_dim, 19),
            FlowMHA(hidden_dim, 4),
            FlowMHA(hidden_dim, 4),
            FlowMHA(hidden_dim, 4),
            FlowMHA(hidden_dim, 4),
            FlowMHA(hidden_dim, 4),
            FlowMHA(hidden_dim, 4)
        )
    end

    function (enc::SceneContextEncoder)(batch_data::Dict)
        agent_feats = batch_data["agents"]
        map_feats = batch_data["statics"]
        bev_feats = batch_data["bev_all"]
        tfl_feats = batch_data["traffic_lights"]
        sdmap_feats = batch_data["sdmap"]
        B = size(agent_feats, 3)

        q_ego = enc.ego_query(B)
        q_social = enc.social_query(B)
        q_map = enc.map_query(B)
        q_bev = enc.bev_query(B)
        q_tfl = enc.tfl_query(B)
        q_sdmap = enc.sdmap_query(B)

        ego_latent = enc.ego_temporal_attn(q_ego, agent_feats, agent_feats)
        social_latent = enc.social_temporal_attn(q_social, agent_feats, agent_feats)
        map_latent = enc.map_temporal_attn(q_map, map_feats, map_feats)
        bev_latent = enc.bev_fusion_attn(q_bev, bev_feats, bev_feats)
        tfl_latent = enc.tfl_temporal_attn(q_tfl, tfl_feats, tfl_feats)
        sdmap_latent = enc.sdmap_temporal_attn(q_sdmap, sdmap_feats, sdmap_feats)

        return Dict(
            "ego" => ego_latent,
            "social" => social_latent,
            "map" => map_latent,
            "bev" => bev_latent,
            "tfl" => tfl_latent,
            "sdmap" => sdmap_latent
        )
    end

    # --- FlowTransformerBlock ---
    struct FlowTransformerBlock
        attn::FlowMHA
        ln1::LayerNorm
        ffn::Chain
        ln2::LayerNorm
    end
    Flux.@layer FlowTransformerBlock

    function FlowTransformerBlock(dim::Int, num_heads::Int)
        FlowTransformerBlock(
            FlowMHA(dim, num_heads),
            LayerNorm(dim),
            Chain(Dense(dim => dim * 4, relu), Dense(dim * 4 => dim)),
            LayerNorm(dim)
        )
    end

    function (block::FlowTransformerBlock)(x; mask=nothing)
        x_norm = block.ln1(x)
        attn_out = block.attn(x_norm, x_norm, x_norm; mask=mask)
        x = x .+ attn_out
        x_norm2 = block.ln2(x)
        ffn_out = block.ffn(x_norm2)
        out = x .+ ffn_out
        return out
    end

    # --- FlowConditionedGPT2 ---
    struct FlowConditionedGPT2
        in_proj::Chain
        time_proj::Dense
        pos_emb::LearnableQuery
        blocks::Vector{FlowTransformerBlock}
        ln_f::LayerNorm
        out_proj::Chain
    end
    Flux.@layer FlowConditionedGPT2

    function FlowConditionedGPT2(; hidden_dim=256, num_layers=6, max_seq=40)
        FlowConditionedGPT2(
            Chain(Dense(2 => hidden_dim * 2, relu), Dense(hidden_dim * 2 => hidden_dim)),
            Dense(hidden_dim => hidden_dim),
            LearnableQuery(hidden_dim, max_seq),
            [FlowTransformerBlock(hidden_dim, 4) for _ in 1:num_layers],
            LayerNorm(hidden_dim),
            Chain(Dense(hidden_dim => hidden_dim * 2, relu), Dense(hidden_dim * 2 => 2))
        )
    end

    function (gpt::FlowConditionedGPT2)(traj, time_steps, context_emb)
        Dim_traj, Seq, B = size(traj)
        Dim_hidden, C, _ = size(context_emb)
        x_emb = gpt.in_proj(traj)
        t_emb = sinusoidal_embedding(time_steps, Dim_hidden)
        t_emb = reshape(gpt.time_proj(t_emb), Dim_hidden, 1, B)
        p_emb = gpt.pos_emb(B)[:, 1:Seq, :]
        tok_emb = x_emb .+ t_emb .+ p_emb
        hidden = cat(context_emb, tok_emb, dims=2)
        for block in gpt.blocks
            hidden = block(hidden)
        end
        hidden = gpt.ln_f(hidden)
        traj_hidden = hidden[:, (C+1):(C+Seq), :]
        v_pred = gpt.out_proj(traj_hidden)
        return v_pred
    end

    # --- FlowTrajModel ---
    struct FlowTrajModel
        encoder::SceneContextEncoder
        short_term_decoder::FlowConditionedGPT2
        long_term_decoder::FlowConditionedGPT2
    end
    Flux.@layer FlowTrajModel

    function FlowTrajModel(; hidden_dim=256, bev_queries=640,
                             traj_len=10, path_len=30, num_layers=6)
        FlowTrajModel(
            SceneContextEncoder(hidden_dim=hidden_dim, bev_queries=bev_queries),
            FlowConditionedGPT2(hidden_dim=hidden_dim, num_layers=num_layers, max_seq=traj_len),
            FlowConditionedGPT2(hidden_dim=hidden_dim, num_layers=num_layers, max_seq=path_len)
        )
    end

    # --- ODE 函数 ---
    function ode_func(model::FlowTrajModel, t, x, encoding)
        B = size(x, 3)
        t_vec = t isa Number ? fill(Float32(t), B) : t
        result = roll_out_impl(model, x, t_vec, encoding)
        return result["action_pred"]
    end

    function roll_out_impl(model::FlowTrajModel, x, t, encoding)
        B = size(x, 3)
        context_traj = cat(encoding["tfl"], encoding["bev"], encoding["sdmap"], dims=2)
        context_path = cat(encoding["bev"], encoding["sdmap"], dims=2)
        x_traj = x[:, 1:10, :]
        x_path = x[:, 11:40, :]
        v_traj = model.short_term_decoder(x_traj, t, context_traj)
        v_path = model.long_term_decoder(x_path, t, context_path)
        v_t = cat(v_traj, v_path, dims=2)
        return Dict("action_pred" => v_t)
    end

    # --- OT 采样 ---
    function sample_optimal_transport(x1::AbstractArray)
        B = size(x1, 3)
        t = rand(Float32, B)
        t_reshaped = reshape(t, 1, 1, B)
        x0 = randn(Float32, size(x1))
        x_t = (1 .- t_reshaped) .* x0 .+ t_reshaped .* x1
        v_t = x1 .- x0
        return x_t, v_t, t, x0
    end

    # --- Euler ODE 求解器 ---
    function sample_posterior_euler(model::FlowTrajModel, encoding::Dict,
                                   B::Int, seq_len::Int; n_steps=10)
        x_current = randn(Float32, 2, seq_len, B)
        dt = 1.0f0 / n_steps
        for i in 0:(n_steps-1)
            t_val = i * dt
            v_pred = ode_func(model, t_val, x_current, encoding)
            x_current = x_current .+ v_pred .* dt
        end
        return x_current
    end

    println("Stage 8: FlowTrajModel 定义完成")
end


# ╔═╡ ebd95a83-20a8-4b2c-8dc6-c57339ed6f91
begin
    # ═══════════════════════════════════════════════════════════════
    # Stage 5: Temporal Transformer (0-3-3)
    # ═══════════════════════════════════════════════════════════════

    # --- SeqBatchNorm ---
    struct SeqBatchNorm
        bn::BatchNorm
    end
    Flux.@layer SeqBatchNorm
    SeqBatchNorm(channels::Int) = SeqBatchNorm(BatchNorm(channels))

    function (m::SeqBatchNorm)(x::AbstractArray{T, 3}) where T
        x_perm = permutedims(x, (2, 1, 3))
        out_perm = m.bn(x_perm)
        return permutedims(out_perm, (2, 1, 3))
    end

    # --- FFN ---
    struct FFN
        net::Chain
    end
    Flux.@layer FFN
    function FFN(dim::Int, hidden_dim::Int=1024, dropout_rate::Float64=0.1)
        FFN(Chain(
            Dense(dim => hidden_dim, relu),
            Dropout(dropout_rate),
            Dense(hidden_dim => dim),
            Dropout(dropout_rate)
        ))
    end
    (m::FFN)(x) = m.net(x)

    # --- TemporalTransformer (参数化 grid_size) ---
    struct TemporalTransformer
        dim::Int
        num_heads::Int
        grid_size::Int
        cross_attn_1::MultiHeadAttention
        self_attn_1::Vector{MultiHeadAttention}
        ffn_1::Vector{FFN}
        norm_1::Vector{SeqBatchNorm}
        cross_attn_2::MultiHeadAttention
        self_attn_2::Vector{MultiHeadAttention}
        ffn_2::Vector{FFN}
        norm_2::Vector{SeqBatchNorm}
    end
    Flux.@layer TemporalTransformer

    function TemporalTransformer(dim::Int=256, num_heads::Int=4,
                                  num_self_layers::Int=3; grid_size::Int=640)
        cross_attn_1 = MultiHeadAttention(dim; nheads=num_heads)
        cross_attn_2 = MultiHeadAttention(dim; nheads=num_heads)
        self_attn_1 = [MultiHeadAttention(dim; nheads=num_heads) for _ in 1:num_self_layers]
        self_attn_2 = [MultiHeadAttention(dim; nheads=num_heads) for _ in 1:num_self_layers]
        ffn_1 = [FFN(dim) for _ in 1:(num_self_layers + 1)]
        ffn_2 = [FFN(dim) for _ in 1:(num_self_layers + 1)]
        norm_1 = [SeqBatchNorm(dim) for _ in 1:(num_self_layers * 2 + 2)]
        norm_2 = [SeqBatchNorm(dim) for _ in 1:(num_self_layers * 2 + 2)]
        TemporalTransformer(dim, num_heads, grid_size,
                            cross_attn_1, self_attn_1, ffn_1, norm_1,
                            cross_attn_2, self_attn_2, ffn_2, norm_2)
    end

    function (m::TemporalTransformer)(key_value, seq_valid=nothing)
        C, total_len, B = size(key_value)
        N = m.grid_size
        T = total_len ÷ N

        kv_reshaped = reshape(key_value, C, N, T, B)
        query = kv_reshaped[:, :, end, :]
        memory = reshape(kv_reshaped[:, :, 1:end-1, :], C, N * (T - 1), B)

        # 阶段 1: cross-attn + FFN + 3 self-attn
        ca_out_1, _ = m.cross_attn_1(query, memory, memory)
        query = m.norm_1[1](query .+ ca_out_1)
        query = m.norm_1[2](query .+ m.ffn_1[1](query))

        norm_idx = 3
        for i in 1:length(m.self_attn_1)
            sa_out, _ = m.self_attn_1[i](query, query, query)
            query = m.norm_1[norm_idx](query .+ sa_out)
            norm_idx += 1
            query = m.norm_1[norm_idx](query .+ m.ffn_1[i+1](query))
            norm_idx += 1
        end
        out_1 = query

        # 阶段 2: cross-attn + FFN + 3 self-attn
        ca_out_2, _ = m.cross_attn_2(out_1, memory, memory)
        out_2 = m.norm_2[1](out_1 .+ ca_out_2)
        out_2 = m.norm_2[2](out_2 .+ m.ffn_2[1](out_2))

        norm_idx = 3
        for i in 1:length(m.self_attn_2)
            sa_out, _ = m.self_attn_2[i](out_2, out_2, out_2)
            out_2 = m.norm_2[norm_idx](out_2 .+ sa_out)
            norm_idx += 1
            out_2 = m.norm_2[norm_idx](out_2 .+ m.ffn_2[i+1](out_2))
            norm_idx += 1
        end

        return out_2
    end

    println("Stage 5: TemporalTransformer 定义完成")
end


# ╔═╡ 90277eb8-4557-40fa-abc3-e697f1047603
begin
    # ═══════════════════════════════════════════════════════════════
    # E2E Pipeline 主结构
    # ═══════════════════════════════════════════════════════════════
    struct E2EPipeline
        # Stage 1: Camera KV
        kv_generator::KVGenerator
        # Stage 2: BEV Query Generators
        refpath_query_gen::ContentDrivenQueryGenerator
        ld_query_gen::BEVQueryGenerator
        od_query_gen::BEVQueryGenerator
        # Stage 3: Spatial Transformers (1-3-3, head=4)
        spatial_refpath::SpatialTransformer
        spatial_ld::SpatialTransformer
        spatial_od::SpatialTransformer
        # Stage 4: Temporal KV Generators (per-branch)
        temporal_kv_refpath::TemporalKVGenerator
        temporal_kv_ld::TemporalKVGenerator
        temporal_kv_od::TemporalKVGenerator
        # Stage 5: Temporal Transformer (0-3-3)
        temporal_transformer::TemporalTransformer
        # Stage 6: Heatmap
        heatmap_module::BEVHeatmapFusionModule
        # Stage 7: Multimodal Trajectory
        heatmap_spatial::SpatialTransformer
        multimodal_traj::MultimodalTrajectoryModel
        # Stage 8: Flow Matching
        flow_model::FlowTrajModel
        # Config
        bev_h::Int
        bev_w::Int
        bev_grid::Int  # bev_h * bev_w
    end
    Flux.@layer E2EPipeline

    function E2EPipeline(;
        in_channels=512, out_channels=256, num_cameras=8,
        bev_h=40, bev_w=16,
        xbound=(-50.0f0, 50.0f0), ybound=(-32.0f0, 32.0f0),
        meter_per_pixel=(100.0f0/16, 64.0f0/40),
        xbound_temporal=(-50.0f0, 50.0f0, Float32(100.0/bev_w)),
        ybound_temporal=(-32.0f0, 32.0f0, Float32(64.0/bev_h)),
        heatmap_bev_h=20, heatmap_bev_w=8,
        num_ref=10, num_dlp=6,
        traj_len=10, path_len=30, flow_layers=6
    )
        bev_grid = bev_h * bev_w  # 640

        E2EPipeline(
            # Stage 1
            KVGenerator(in_channels=in_channels, out_channels=out_channels,
                        num_cameras=num_cameras),
            # Stage 2
            ContentDrivenQueryGenerator(out_channels, out_channels;
                bev_h=bev_h, bev_w=bev_w,
                xbound=xbound, ybound=ybound, meter_per_pixel=meter_per_pixel),
            BEVQueryGenerator(bev_h, bev_w, out_channels),
            BEVQueryGenerator(bev_h, bev_w, out_channels),
            # Stage 3
            SpatialTransformer(embed_dim=out_channels, nhead=4,
                               num_layers_0=1, num_layers_1=3, num_layers_2=3),
            SpatialTransformer(embed_dim=out_channels, nhead=4,
                               num_layers_0=1, num_layers_1=3, num_layers_2=3),
            SpatialTransformer(embed_dim=out_channels, nhead=4,
                               num_layers_0=1, num_layers_1=3, num_layers_2=3),
            # Stage 4
            TemporalKVGenerator(bev_w=bev_w, bev_h=bev_h,
                                xbound=xbound_temporal, ybound=ybound_temporal),
            TemporalKVGenerator(bev_w=bev_w, bev_h=bev_h,
                                xbound=xbound_temporal, ybound=ybound_temporal),
            TemporalKVGenerator(bev_w=bev_w, bev_h=bev_h,
                                xbound=xbound_temporal, ybound=ybound_temporal),
            # Stage 5
            TemporalTransformer(out_channels, 4, 3; grid_size=bev_grid * 3),
            # Stage 6
            BEVHeatmapFusionModule(bev_h=heatmap_bev_h, bev_w=heatmap_bev_w,
                                    dim=out_channels, transformer_layers=2),
            # Stage 7
            SpatialTransformer(embed_dim=out_channels, nhead=4,
                               num_layers_0=1, num_layers_1=3, num_layers_2=3),
            MultimodalTrajectoryModel(hidden_dim=out_channels,
                                       num_ref=num_ref, num_dlp=num_dlp, num_heads=8),
            # Stage 8
            FlowTrajModel(hidden_dim=out_channels, bev_queries=bev_grid,
                          traj_len=traj_len, path_len=path_len, num_layers=flow_layers),
            # Config
            bev_h, bev_w, bev_grid
        )
    end

    println("E2EPipeline 结构定义完成")

    # ═══════════════════════════════════════════════════════════════
    # Forward Pass
    # ═══════════════════════════════════════════════════════════════

    function (m::E2EPipeline)(
        cam_feat::AbstractArray,          # [W, H, 512, N_cam, B]
        cam_content_weights::AbstractArray,# [N_cam*H*W, bev_grid, B]
        egopose::AbstractArray,           # [4, 4, T, B]
        timestamp::AbstractArray,         # [T, B]
        sdmap_feat::AbstractArray,        # [256, N_sdmap, B]
        agent_feats::AbstractArray,       # [256, T_hist, B]
        static_feats::AbstractArray,      # [256, T_hist, B]
        tfl_feats::AbstractArray;         # [256, T_hist, B]
        gt_traj=nothing,                  # [2, 40, B] (训练时提供)
        mode::Symbol=:inference
    )
        W, H, C_in, N_cam, B = size(cam_feat)
        T = size(egopose, 3)
        grid = m.bev_grid  # 640

        # ═══════════════════════════════════════════════
        # Stage 1: 8路相机 → KV (512→256)
        # ═══════════════════════════════════════════════
        cam_kv = m.kv_generator(cam_feat)  # [256, N_cam*H*W, B]

        # ═══════════════════════════════════════════════
        # Stage 2: 三路 BEV Query 生成
        # ═══════════════════════════════════════════════
        refpath_q = m.refpath_query_gen(cam_kv, cam_content_weights)  # [256, 640, B]
        ld_q = m.ld_query_gen(B)      # [256, 640, B]
        od_q = m.od_query_gen(B)      # [256, 640, B]

        # ═══════════════════════════════════════════════
        # Stage 3: 三路 Spatial Transformer (1-3-3, head=4)
        # ═══════════════════════════════════════════════
        refpath_bev = m.spatial_refpath(refpath_q, cam_kv)  # [256, 640, B]
        ld_bev = m.spatial_ld(ld_q, cam_kv)                 # [256, 640, B]
        od_bev = m.spatial_od(od_q, cam_kv)                 # [256, 640, B]

        # ═══════════════════════════════════════════════
        # Stage 4: Temporal KV Generator
        # 多帧处理: 将单帧BEV扩展为 [256, 640, T, B]
        # 实际应用中每帧独立经过 Stage 1-3, 此处用 repeat 模拟
        # ═══════════════════════════════════════════════
        refpath_bev_multi = repeat(reshape(refpath_bev, 256, grid, 1, B), 1, 1, T, 1)
        ld_bev_multi = repeat(reshape(ld_bev, 256, grid, 1, B), 1, 1, T, 1)
        od_bev_multi = repeat(reshape(od_bev, 256, grid, 1, B), 1, 1, T, 1)

        tkv_ref = m.temporal_kv_refpath(refpath_bev_multi, egopose, timestamp)
        tkv_ld  = m.temporal_kv_ld(ld_bev_multi, egopose, timestamp)
        tkv_od  = m.temporal_kv_od(od_bev_multi, egopose, timestamp)

        # 三路 concat: [256, 640*T, B] × 3 → [256, 1920*T, B]
        temporal_kv = cat(tkv_ref, tkv_ld, tkv_od, dims=2)

        # ═══════════════════════════════════════════════
        # Stage 5: Temporal Transformer (0-3-3)
        # ═══════════════════════════════════════════════
        temporal_out = m.temporal_transformer(temporal_kv)  # [256, 1920, B]

        plan_bev = temporal_out[:, 1:grid, :]                    # [256, 640, B]
        ld_temporal = temporal_out[:, (grid+1):(2*grid), :]      # [256, 640, B]
        od_temporal = temporal_out[:, (2*grid+1):(3*grid), :]    # [256, 640, B]

        # ═══════════════════════════════════════════════
        # Stage 6: Heatmap 生成
        # plan_bev [256, 640, B] → reshape 为图像格式 [W, H, C, B]
        # ═══════════════════════════════════════════════
        plan_bev_spatial = reshape(plan_bev, 256, m.bev_w, m.bev_h, B)
        plan_bev_4d = permutedims(plan_bev_spatial, (2, 3, 1, 4))  # [bev_w, bev_h, 256, B]

        heatmap_feat = m.heatmap_module(plan_bev_4d, sdmap_feat)  # [256, 160, B]

        # ═══════════════════════════════════════════════
        # Stage 7: Heatmap → SpatialTF(1-3-3) → MultimodalTraj
        # heatmap_feat 作 query, plan_bev 作 KV
        # ═══════════════════════════════════════════════
        enhanced_feat = m.heatmap_spatial(heatmap_feat, plan_bev)  # [256, 160, B]
        traj_queries = m.multimodal_traj(enhanced_feat)            # [256, 70, B]

        # ═══════════════════════════════════════════════
        # Stage 8: Flow Matching Planning Head
        # ═══════════════════════════════════════════════
        bev_all = cat(plan_bev, ld_temporal, od_temporal, dims=2)  # [256, 1920, B]

        batch_data = Dict(
            "agents" => agent_feats,
            "statics" => static_feats,
            "bev_all" => bev_all,
            "traffic_lights" => tfl_feats,
            "sdmap" => sdmap_feat
        )

        encoding = m.flow_model.encoder(batch_data)

        if mode == :train && gt_traj !== nothing
            # 训练: OT 采样 → 速度场 MSE 损失
            gt_norm = normalize_xy(gt_traj)
            x_t, v_t, t, x0 = sample_optimal_transport(gt_norm)
            v_pred_dict = roll_out_impl(m.flow_model, x_t, t, encoding)
            v_pred = v_pred_dict["action_pred"]
            loss = mean((v_pred .- v_t).^2)

            return Dict(
                "loss" => loss,
                "plan_bev" => plan_bev,
                "ld_bev" => ld_temporal,
                "od_bev" => od_temporal,
                "traj_queries" => traj_queries
            )
        else
            # 推理: Euler ODE 求解
            traj_pred = sample_posterior_euler(m.flow_model, encoding, B, 40; n_steps=10)
            traj_pred = unnormalize_xy(traj_pred)

            return Dict(
                "trajectory" => traj_pred,         # [2, 40, B]
                "traj_short" => traj_pred[:, 1:10, :],  # [2, 10, B]
                "traj_long" => traj_pred[:, 11:40, :],   # [2, 30, B]
                "plan_bev" => plan_bev,
                "ld_bev" => ld_temporal,
                "od_bev" => od_temporal,
                "traj_queries" => traj_queries
            )
        end
    end

    println("Forward Pass 定义完成")

    # ═══════════════════════════════════════════════════════════════
    # 端到端测试 (缩小维度以节省内存)
    # ═══════════════════════════════════════════════════════════════
    println("========================================")
    println("开始端到端流水线测试...")
    println("========================================")

    # 测试用缩小参数
    test_B = 2
    test_W, test_H = 8, 8
    test_N_cam = 8
    test_T = 3
    test_bev_h, test_bev_w = 10, 4
    test_bev_grid = test_bev_h * test_bev_w  # 40
    test_N_sdmap = 19
    test_T_hist = 16

    println("初始化 E2EPipeline...")
    pipeline = E2EPipeline(
        in_channels=512, out_channels=256, num_cameras=test_N_cam,
        bev_h=test_bev_h, bev_w=test_bev_w,
        xbound=(-50.0f0, 50.0f0), ybound=(-32.0f0, 32.0f0),
        meter_per_pixel=(100.0f0/test_bev_w, 64.0f0/test_bev_h),
        xbound_temporal=(-50.0f0, 50.0f0, Float32(100.0/test_bev_w)),
        ybound_temporal=(-32.0f0, 32.0f0, Float32(64.0/test_bev_h)),
        heatmap_bev_h=5, heatmap_bev_w=4,
        num_ref=10, num_dlp=6,
        traj_len=10, path_len=30, flow_layers=2
    )
    println("模型初始化完成")

    # 构造 Mock 输入
    println("构造测试数据...")
    mock_cam_feat = randn(Float32, test_W, test_H, 512, test_N_cam, test_B)
    mock_cam_weights = randn(Float32, test_N_cam * test_H * test_W, test_bev_grid, test_B)

    mock_egopose = zeros(Float32, 4, 4, test_T, test_B)
    for b in 1:test_B, t in 1:test_T
        mock_egopose[:, :, t, b] = Matrix{Float32}(I, 4, 4)
    end
    mock_timestamp = Float32.(repeat(1:test_T, 1, test_B)) .* 100000.0f0

    mock_sdmap = randn(Float32, 256, test_N_sdmap, test_B)
    mock_agents = randn(Float32, 256, test_T_hist, test_B)
    mock_statics = randn(Float32, 256, test_T_hist, test_B)
    mock_tfl = randn(Float32, 256, test_T_hist, test_B)
    mock_gt_traj = randn(Float32, 2, 40, test_B)

    # --- 推理模式测试 ---
    println("\n--- 推理模式 ---")
    result_infer = pipeline(
        mock_cam_feat, mock_cam_weights,
        mock_egopose, mock_timestamp,
        mock_sdmap, mock_agents, mock_statics, mock_tfl;
        mode=:inference
    )

    println("trajectory:    ", size(result_infer["trajectory"]))
    println("traj_short:    ", size(result_infer["traj_short"]))
    println("traj_long:     ", size(result_infer["traj_long"]))
    println("plan_bev:      ", size(result_infer["plan_bev"]))
    println("ld_bev:        ", size(result_infer["ld_bev"]))
    println("od_bev:        ", size(result_infer["od_bev"]))
    println("traj_queries:  ", size(result_infer["traj_queries"]))

    # --- 训练模式测试 ---
    println("\n--- 训练模式 ---")
    result_train = pipeline(
        mock_cam_feat, mock_cam_weights,
        mock_egopose, mock_timestamp,
        mock_sdmap, mock_agents, mock_statics, mock_tfl;
        gt_traj=mock_gt_traj, mode=:train
    )

    println("loss:          ", result_train["loss"])
    println("plan_bev:      ", size(result_train["plan_bev"]))
    println("traj_queries:  ", size(result_train["traj_queries"]))

    println("\n========================================")
    println("端到端流水线测试完成!")
    println("========================================")
end


# ╔═╡ 100f5a8f-1230-4cac-891b-97a2ddf29d16
begin
    # ═══════════════════════════════════════════════════════════════
    # 可视化和训练测试
    # ═══════════════════════════════════════════════════════════════

    println("\n" * "=" ^ 70)
    println("测试可视化和训练功能")
    println("=" ^ 70)

    # --- 测试1: 位置编码可视化 ---
    println("\n【测试1】位置编码可视化")
    println("-" ^ 70)

    # 2D Sin-Cos PE
    pe_sincos, sincos_data = visualize_2d_sincos_pe(8, 8, 256)

    # 2D BEV PE
    pe_bev, bev_pe_data = visualize_2d_bev_pe(
        40, 16, 256,
        (-50.0f0, 50.0f0), (-32.0f0, 32.0f0),
        (100.0f0/16, 64.0f0/40)
    )

    # Temporal PE
    temporal_pe_data = visualize_temporal_pe(16)

    # --- 测试2: 注意力可视化 ---
    println("\n【测试2】注意力权重可视化")
    println("-" ^ 70)

    # 创建一个带可视化的注意力层
    attn_vis = MultiHeadCrossAttentionWithVis(256, 4)

    # 生成测试数据
    test_tgt = randn(Float32, 256, 10, 2)  # [D, N_q, B]
    test_src = randn(Float32, 256, 50, 2)  # [D, N_k, B]

    # 前向传播并获取注意力权重
    out, attn_weights = attn_vis(test_tgt, test_src, nothing, nothing; return_attn=true)

    println("输出shape: $(size(out))")
    println("注意力权重shape: $(size(attn_weights))")

    # 可视化注意力
    attn_map = visualize_attention_weights(attn_weights; head_idx=1, batch_idx=1)

    # 对比多个head
    head_stats = compare_attention_heads(attn_weights, 1)

    # --- 测试3: 训练循环 ---
    println("\n【测试3】训练循环测试")
    println("-" ^ 70)

    # 创建mock数据加载器
    data_config = Dict(
        "W" => 8, "H" => 8, "N_cam" => 8,
        "T" => 3, "bev_grid" => 40,
        "N_sdmap" => 19, "T_hist" => 16
    )

    train_loader = MockDataLoader(5, 2, data_config)  # 5个batch, batch_size=2
    val_loader = MockDataLoader(2, 2, data_config)    # 2个batch

    println("创建训练数据加载器: $(length(train_loader)) batches")
    println("创建验证数据加载器: $(length(val_loader)) batches")

    # 创建损失函数
    loss_fn = MultiTaskLoss(1.0f0, 0.1f0, 0.05f0)
    println("损失函数: flow_weight=1.0, planning_weight=0.1, bev_weight=0.05")

    # 测试单个batch的损失计算
    println("\n测试损失计算:")
    test_batch = first(train_loader)
    test_output = pipeline(
        test_batch["cam_feat"],
        test_batch["cam_content_weights"],
        test_batch["egopose"],
        test_batch["timestamp"],
        test_batch["sdmap_feat"],
        test_batch["agent_feats"],
        test_batch["static_feats"],
        test_batch["tfl_feats"];
        gt_traj=test_batch["gt_traj"],
        mode=:train
    )

    test_losses = loss_fn(test_output, test_batch)
    println("损失值:")
    for (k, v) in test_losses
        println("  $k: $(round(v, digits=6))")
    end

    println("\n" * "=" ^ 70)
    println("可视化和训练功能测试完成!")
    println("=" ^ 70)

    # 注意: 完整训练需要取消下面的注释
    # println("\n运行完整训练 (演示):")
    # history = train_model(
    #     pipeline,
    #     train_loader,
    #     val_loader;
    #     num_epochs=2,
    #     learning_rate=1e-4,
    #     save_dir="test_checkpoints"
    # )
end


# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
Flux = "587475ba-b771-5e3f-ad9e-33799f191a9c"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
NNlib = "872c559c-99b0-510c-b3b7-b6c96a88d5cd"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
Zygote = "e88e6eb3-aa80-5325-afca-941959d7151f"

[compat]
Flux = "~0.16.9"
NNlib = "~0.9.32"
Zygote = "~0.7.10"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.12.4"
manifest_format = "2.0"
project_hash = "cc477a6b7c77076fe14cdeb431262aea5eae554d"

[[deps.ADTypes]]
git-tree-sha1 = "f7304359109c768cf32dc5fa2d371565bb63b68a"
uuid = "47edcb42-4c32-4615-8424-f2b9edc5f35b"
version = "1.21.0"
weakdeps = ["ChainRulesCore", "ConstructionBase", "EnzymeCore"]

    [deps.ADTypes.extensions]
    ADTypesChainRulesCoreExt = "ChainRulesCore"
    ADTypesConstructionBaseExt = "ConstructionBase"
    ADTypesEnzymeCoreExt = "EnzymeCore"

[[deps.AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "d92ad398961a3ed262d8bf04a1a2b8340f915fef"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.5.0"
weakdeps = ["ChainRulesCore", "Test"]

    [deps.AbstractFFTs.extensions]
    AbstractFFTsChainRulesCoreExt = "ChainRulesCore"
    AbstractFFTsTestExt = "Test"

[[deps.Accessors]]
deps = ["CompositionsBase", "ConstructionBase", "Dates", "InverseFunctions", "MacroTools"]
git-tree-sha1 = "2eeb2c9bef11013efc6f8f97f32ee59b146b09fb"
uuid = "7d9f7c33-5ae7-4f3b-8dc6-eff91059b697"
version = "0.1.44"

    [deps.Accessors.extensions]
    AxisKeysExt = "AxisKeys"
    IntervalSetsExt = "IntervalSets"
    LinearAlgebraExt = "LinearAlgebra"
    StaticArraysExt = "StaticArrays"
    StructArraysExt = "StructArrays"
    TestExt = "Test"
    UnitfulExt = "Unitful"

    [deps.Accessors.weakdeps]
    AxisKeys = "94b1ba4f-4ee9-5380-92f1-94cde586c3c5"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.Adapt]]
deps = ["LinearAlgebra", "Requires"]
git-tree-sha1 = "35ea197a51ce46fcd01c4a44befce0578a1aaeca"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "4.5.0"
weakdeps = ["SparseArrays", "StaticArrays"]

    [deps.Adapt.extensions]
    AdaptSparseArraysExt = "SparseArrays"
    AdaptStaticArraysExt = "StaticArrays"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.ArgCheck]]
git-tree-sha1 = "f9e9a66c9b7be1ad7372bbd9b062d9230c30c5ce"
uuid = "dce04be8-c92d-5529-be00-80e4d2c0e197"
version = "2.5.0"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Atomix]]
deps = ["UnsafeAtomics"]
git-tree-sha1 = "b8651b2eb5796a386b0398a20b519a6a6150f75c"
uuid = "a9b6321e-bd34-4604-b9c9-b65b8de01458"
version = "1.1.3"

    [deps.Atomix.extensions]
    AtomixCUDAExt = "CUDA"
    AtomixMetalExt = "Metal"
    AtomixOpenCLExt = "OpenCL"
    AtomixoneAPIExt = "oneAPI"

    [deps.Atomix.weakdeps]
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    OpenCL = "08131aa3-fb12-5dee-8b74-c09406e224a2"
    oneAPI = "8f75cd03-7ff8-4ecb-9b8f-daf728133b1b"

[[deps.BangBang]]
deps = ["Accessors", "ConstructionBase", "InitialValues", "LinearAlgebra"]
git-tree-sha1 = "cceb62468025be98d42a5dc581b163c20896b040"
uuid = "198e06fe-97b7-11e9-32a5-e1d131e6ad66"
version = "0.4.9"

    [deps.BangBang.extensions]
    BangBangChainRulesCoreExt = "ChainRulesCore"
    BangBangDataFramesExt = "DataFrames"
    BangBangStaticArraysExt = "StaticArrays"
    BangBangStructArraysExt = "StructArrays"
    BangBangTablesExt = "Tables"
    BangBangTypedTablesExt = "TypedTables"

    [deps.BangBang.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
    TypedTables = "9d95f2ec-7b3d-5a63-8d20-e2491e220bb9"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.Baselet]]
git-tree-sha1 = "aebf55e6d7795e02ca500a689d326ac979aaf89e"
uuid = "9718e550-a3fa-408a-8086-8db961cd8217"
version = "0.1.1"

[[deps.ChainRules]]
deps = ["Adapt", "ChainRulesCore", "Compat", "Distributed", "GPUArraysCore", "IrrationalConstants", "LinearAlgebra", "Random", "RealDot", "SparseArrays", "SparseInverseSubset", "Statistics", "StructArrays", "SuiteSparse"]
git-tree-sha1 = "3c190c570fb3108c09f838607386d10c71701789"
uuid = "082447d4-558c-5d27-93f4-14fc19e9eca2"
version = "1.73.0"

[[deps.ChainRulesCore]]
deps = ["Compat", "LinearAlgebra"]
git-tree-sha1 = "e4c6a16e77171a5f5e25e9646617ab1c276c5607"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.26.0"
weakdeps = ["SparseArrays"]

    [deps.ChainRulesCore.extensions]
    ChainRulesCoreSparseArraysExt = "SparseArrays"

[[deps.CommonSubexpressions]]
deps = ["MacroTools"]
git-tree-sha1 = "cda2cfaebb4be89c9084adaca7dd7333369715c5"
uuid = "bbf7d656-a473-5ed7-a52c-81e309532950"
version = "0.3.1"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.3.0+1"

[[deps.CompositionsBase]]
git-tree-sha1 = "802bb88cd69dfd1509f6670416bd4434015693ad"
uuid = "a33af91c-f02d-484b-be07-31d278c5ca2b"
version = "0.1.2"
weakdeps = ["InverseFunctions"]

    [deps.CompositionsBase.extensions]
    CompositionsBaseInverseFunctionsExt = "InverseFunctions"

[[deps.ConstructionBase]]
git-tree-sha1 = "b4b092499347b18a015186eae3042f72267106cb"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.0"

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

    [deps.ConstructionBase.weakdeps]
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.ContextVariablesX]]
deps = ["Compat", "Logging", "UUIDs"]
git-tree-sha1 = "25cc3803f1030ab855e383129dcd3dc294e322cc"
uuid = "6add18c4-b38d-439d-96f6-d6bc489c04c5"
version = "0.1.3"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "e86f4a2805f7f19bec5129bc9150c38208e5dc23"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.4"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.DefineSingletons]]
git-tree-sha1 = "0fba8b706d0178b4dc7fd44a96a92382c9065c2c"
uuid = "244e2a9f-e319-4986-a169-4d1fe445cd52"
version = "0.1.2"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
git-tree-sha1 = "9e2f36d3c96a820c678f2f1f1782582fcf685bae"
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"
version = "1.9.1"

[[deps.DiffResults]]
deps = ["StaticArraysCore"]
git-tree-sha1 = "782dd5f4561f5d267313f23853baaaa4c52ea621"
uuid = "163ba53b-c6d8-5494-b064-1a9d43ac40c5"
version = "1.1.0"

[[deps.DiffRules]]
deps = ["IrrationalConstants", "LogExpFunctions", "NaNMath", "Random", "SpecialFunctions"]
git-tree-sha1 = "23163d55f885173722d1e4cf0f6110cdbaf7e272"
uuid = "b552c78f-8df3-52c6-915a-8e097449b14b"
version = "1.15.1"

[[deps.Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"
version = "1.11.0"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.EnzymeCore]]
git-tree-sha1 = "24bbb6fc8fb87eb71c1f8d00184a60fc22c63903"
uuid = "f151be2c-9106-41f4-ab19-57ee4f262869"
version = "0.8.19"
weakdeps = ["Adapt", "ChainRulesCore"]

    [deps.EnzymeCore.extensions]
    AdaptExt = "Adapt"
    EnzymeCoreChainRulesCoreExt = "ChainRulesCore"

[[deps.FLoops]]
deps = ["BangBang", "Compat", "FLoopsBase", "InitialValues", "JuliaVariables", "MLStyle", "Serialization", "Setfield", "Transducers"]
git-tree-sha1 = "0a2e5873e9a5f54abb06418d57a8df689336a660"
uuid = "cc61a311-1640-44b5-9fba-1b764f453329"
version = "0.2.2"

[[deps.FLoopsBase]]
deps = ["ContextVariablesX"]
git-tree-sha1 = "656f7a6859be8673bf1f35da5670246b923964f7"
uuid = "b9860ae5-e623-471e-878b-f6a53c775ea6"
version = "0.1.1"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "2f979084d1e13948a3352cf64a25df6bd3b4dca3"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.16.0"

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStaticArraysExt = "StaticArrays"
    FillArraysStatisticsExt = "Statistics"

    [deps.FillArrays.weakdeps]
    PDMats = "90014a1f-27ba-587c-ab20-58faa44d9150"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.Flux]]
deps = ["ADTypes", "Adapt", "ChainRulesCore", "Compat", "EnzymeCore", "Functors", "LinearAlgebra", "MLCore", "MLDataDevices", "MLUtils", "MacroTools", "NNlib", "OneHotArrays", "Optimisers", "Preferences", "ProgressLogging", "Random", "Reexport", "Setfield", "SparseArrays", "SpecialFunctions", "Statistics", "Zygote"]
git-tree-sha1 = "ea6715b3d7a95a07a62109df1c9ede2641a50706"
uuid = "587475ba-b771-5e3f-ad9e-33799f191a9c"
version = "0.16.9"

    [deps.Flux.extensions]
    FluxAMDGPUExt = "AMDGPU"
    FluxCUDAExt = "CUDA"
    FluxCUDAcuDNNExt = ["CUDA", "cuDNN"]
    FluxEnzymeExt = "Enzyme"
    FluxFiniteDifferencesExt = "FiniteDifferences"
    FluxMPIExt = "MPI"
    FluxMPINCCLExt = ["CUDA", "MPI", "NCCL"]
    FluxMooncakeExt = "Mooncake"

    [deps.Flux.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"
    FiniteDifferences = "26cc04aa-876d-5657-8c51-4c34ba976000"
    MPI = "da04e1cc-30fd-572f-bb4f-1f8673147195"
    Mooncake = "da2b9cff-9c12-43a0-ae48-6db2b0edb7d6"
    NCCL = "3fe64909-d7a1-4096-9b7d-7a0f12cf0f6b"
    cuDNN = "02a925ec-e4fe-4b08-9a7e-0d78e3d38ccd"

[[deps.ForwardDiff]]
deps = ["CommonSubexpressions", "DiffResults", "DiffRules", "LinearAlgebra", "LogExpFunctions", "NaNMath", "Preferences", "Printf", "Random", "SpecialFunctions"]
git-tree-sha1 = "b2977f86ed76484de6f29d5b36f2fa686f085487"
uuid = "f6369f11-7733-5829-9624-2563aa707210"
version = "1.3.1"
weakdeps = ["StaticArrays"]

    [deps.ForwardDiff.extensions]
    ForwardDiffStaticArraysExt = "StaticArrays"

[[deps.Functors]]
deps = ["Compat", "ConstructionBase", "LinearAlgebra", "Random"]
git-tree-sha1 = "60a0339f28a233601cb74468032b5c302d5067de"
uuid = "d9f16b24-f501-4c13-a1f2-28368ffc5196"
version = "0.5.2"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"
version = "1.11.0"

[[deps.GPUArraysCore]]
deps = ["Adapt"]
git-tree-sha1 = "83cf05ab16a73219e5f6bd1bdfa9848fa24ac627"
uuid = "46192b85-c4d5-4398-a991-12ede77f4527"
version = "0.2.0"

[[deps.HashArrayMappedTries]]
git-tree-sha1 = "2eaa69a7cab70a52b9687c8bf950a5a93ec895ae"
uuid = "076d061b-32b6-4027-95e0-9a2c6f6d7e74"
version = "0.2.0"

[[deps.IRTools]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "57e9ce6cf68d0abf5cb6b3b4abf9bedf05c939c0"
uuid = "7869d1d1-7146-5819-86e3-90919afe41df"
version = "0.4.15"

[[deps.InitialValues]]
git-tree-sha1 = "4da0f88e9a39111c2fa3add390ab15f3a44f3ca3"
uuid = "22cec73e-a1b8-11e9-2c92-598750a2cf9c"
version = "0.3.1"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.InverseFunctions]]
git-tree-sha1 = "a779299d77cd080bf77b97535acecd73e1c5e5cb"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.17"
weakdeps = ["Dates", "Test"]

    [deps.InverseFunctions.extensions]
    InverseFunctionsDatesExt = "Dates"
    InverseFunctionsTestExt = "Test"

[[deps.IrrationalConstants]]
git-tree-sha1 = "b2d91fe939cae05960e760110b328288867b5758"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.6"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "0533e564aae234aff59ab625543145446d8b6ec2"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.7.1"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.JuliaVariables]]
deps = ["MLStyle", "NameResolution"]
git-tree-sha1 = "49fb3cb53362ddadb4415e9b73926d6b40709e70"
uuid = "b14d175d-62b4-44ba-8fb7-3064adc8c3ec"
version = "0.2.4"

[[deps.KernelAbstractions]]
deps = ["Adapt", "Atomix", "InteractiveUtils", "MacroTools", "PrecompileTools", "Requires", "StaticArrays", "UUIDs"]
git-tree-sha1 = "f2e76d3ced51a2a9e185abc0b97494c7273f649f"
uuid = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
version = "0.9.41"
weakdeps = ["EnzymeCore", "LinearAlgebra", "SparseArrays"]

    [deps.KernelAbstractions.extensions]
    EnzymeExt = "EnzymeCore"
    LinearAlgebraExt = "LinearAlgebra"
    SparseArraysExt = "SparseArrays"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.12.0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "13ca9e2586b89836fd20cccf56e57e2b9ae7f38f"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.3.29"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MLCore]]
deps = ["DataAPI", "SimpleTraits", "Tables"]
git-tree-sha1 = "73907695f35bc7ffd9f11f6c4f2ee8c1302084be"
uuid = "c2834f40-e789-41da-a90e-33b280584a8c"
version = "1.0.0"

[[deps.MLDataDevices]]
deps = ["Adapt", "Functors", "Preferences", "Random", "SciMLPublic"]
git-tree-sha1 = "39a69ca451c3e78b9a6a2e42ef894fdf7505e629"
uuid = "7e8f7934-dd98-4c1a-8fe8-92b47a384d40"
version = "1.17.5"

    [deps.MLDataDevices.extensions]
    AMDGPUExt = "AMDGPU"
    CUDAExt = "CUDA"
    ChainRulesCoreExt = "ChainRulesCore"
    ChainRulesExt = "ChainRules"
    ComponentArraysExt = "ComponentArrays"
    FillArraysExt = "FillArrays"
    GPUArraysSparseArraysExt = ["GPUArrays", "SparseArrays"]
    MLUtilsExt = "MLUtils"
    MetalExt = ["GPUArrays", "Metal"]
    OneHotArraysExt = "OneHotArrays"
    OpenCLExt = ["GPUArrays", "OpenCL"]
    ReactantExt = "Reactant"
    RecursiveArrayToolsExt = "RecursiveArrayTools"
    ReverseDiffExt = "ReverseDiff"
    SparseArraysExt = "SparseArrays"
    TrackerExt = "Tracker"
    ZygoteExt = "Zygote"
    cuDNNExt = ["CUDA", "cuDNN"]
    oneAPIExt = ["GPUArrays", "oneAPI"]

    [deps.MLDataDevices.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    ChainRules = "082447d4-558c-5d27-93f4-14fc19e9eca2"
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ComponentArrays = "b0b7db55-cfe3-40fc-9ded-d10e2dbeff66"
    FillArrays = "1a297f60-69ca-5386-bcde-b61e274b549b"
    GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"
    MLUtils = "f1d291b0-491e-4a28-83b9-f70985020b54"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    OneHotArrays = "0b1bfda6-eb8a-41d2-88d8-f5af5cad476f"
    OpenCL = "08131aa3-fb12-5dee-8b74-c09406e224a2"
    Reactant = "3c362404-f566-11ee-1572-e11a4b42c853"
    RecursiveArrayTools = "731186ca-8d62-57ce-b412-fbd966d074cd"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"
    Zygote = "e88e6eb3-aa80-5325-afca-941959d7151f"
    cuDNN = "02a925ec-e4fe-4b08-9a7e-0d78e3d38ccd"
    oneAPI = "8f75cd03-7ff8-4ecb-9b8f-daf728133b1b"

[[deps.MLStyle]]
git-tree-sha1 = "bc38dff0548128765760c79eb7388a4b37fae2c8"
uuid = "d8e11817-5142-5d16-987a-aa16d5891078"
version = "0.4.17"

[[deps.MLUtils]]
deps = ["ChainRulesCore", "Compat", "DataAPI", "DelimitedFiles", "FLoops", "MLCore", "NNlib", "Random", "ShowCases", "SimpleTraits", "Statistics", "StatsBase", "Tables", "Transducers"]
git-tree-sha1 = "a772d8d1987433538a5c226f79393324b55f7846"
uuid = "f1d291b0-491e-4a28-83b9-f70985020b54"
version = "0.4.8"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MicroCollections]]
deps = ["Accessors", "BangBang", "InitialValues"]
git-tree-sha1 = "44d32db644e84c75dab479f1bc15ee76a1a3618f"
uuid = "128add7d-3638-4c79-886c-908ea0c25c34"
version = "0.2.0"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.NNlib]]
deps = ["Adapt", "Atomix", "ChainRulesCore", "GPUArraysCore", "KernelAbstractions", "LinearAlgebra", "Random", "ScopedValues", "Statistics"]
git-tree-sha1 = "09701dc1df4281fa9212b269a69210dfa81ee52a"
uuid = "872c559c-99b0-510c-b3b7-b6c96a88d5cd"
version = "0.9.32"

    [deps.NNlib.extensions]
    NNlibAMDGPUExt = "AMDGPU"
    NNlibCUDACUDNNExt = ["CUDA", "cuDNN"]
    NNlibCUDAExt = "CUDA"
    NNlibEnzymeCoreExt = "EnzymeCore"
    NNlibFFTWExt = "FFTW"
    NNlibForwardDiffExt = "ForwardDiff"
    NNlibMetalExt = "Metal"
    NNlibSpecialFunctionsExt = "SpecialFunctions"

    [deps.NNlib.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"
    FFTW = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    SpecialFunctions = "276daf66-3868-5448-9aa4-cd146d93841b"
    cuDNN = "02a925ec-e4fe-4b08-9a7e-0d78e3d38ccd"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "9b8215b1ee9e78a293f99797cd31375471b2bcae"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.3"

[[deps.NameResolution]]
deps = ["PrettyPrint"]
git-tree-sha1 = "1a0fa0e9613f46c9b8c11eee38ebb4f590013c5e"
uuid = "71a1bf82-56d0-4bbc-8a3c-48b961074391"
version = "0.1.5"

[[deps.OneHotArrays]]
deps = ["Adapt", "ChainRulesCore", "Compat", "GPUArraysCore", "LinearAlgebra", "NNlib"]
git-tree-sha1 = "bfe8e84c71972f77e775f75e6d8048ad3fdbe8bc"
uuid = "0b1bfda6-eb8a-41d2-88d8-f5af5cad476f"
version = "0.2.10"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.29+0"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Optimisers]]
deps = ["ChainRulesCore", "ConstructionBase", "Functors", "LinearAlgebra", "Random", "Statistics"]
git-tree-sha1 = "36b5d2b9dd06290cd65fcf5bdbc3a551ed133af5"
uuid = "3bd65402-5787-11e9-1adc-39752487f4e2"
version = "0.4.7"

    [deps.Optimisers.extensions]
    OptimisersAdaptExt = ["Adapt"]
    OptimisersEnzymeCoreExt = "EnzymeCore"
    OptimisersReactantExt = "Reactant"

    [deps.Optimisers.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"
    Reactant = "3c362404-f566-11ee-1572-e11a4b42c853"

[[deps.OrderedCollections]]
git-tree-sha1 = "05868e21324cede2207c6f0f466b4bfef6d5e7ee"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.1"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "07a921781cab75691315adc645096ed5e370cb77"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.3.3"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "8b770b60760d4451834fe79dd483e318eee709c4"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.2"

[[deps.PrettyPrint]]
git-tree-sha1 = "632eb4abab3449ab30c5e1afaa874f0b98b586e4"
uuid = "8162dcfd-2161-5ef2-ae6c-7681170c5f98"
version = "0.2.0"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.ProgressLogging]]
deps = ["Logging", "SHA", "UUIDs"]
git-tree-sha1 = "f0803bc1171e455a04124affa9c21bba5ac4db32"
uuid = "33c8b6b6-d38a-422a-b730-caa89a2f386c"
version = "0.1.6"

[[deps.PtrArrays]]
git-tree-sha1 = "4fbbafbc6251b883f4d2705356f3641f3652a7fe"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.4.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RealDot]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "9f0a1b71baaf7650f4fa8a1d168c7fb6ee41f0c9"
uuid = "c1ae055f-0cd5-4b69-90a6-9a35b1a98df9"
version = "0.1.0"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.SciMLPublic]]
git-tree-sha1 = "0ba076dbdce87ba230fff48ca9bca62e1f345c9b"
uuid = "431bcebd-1456-4ced-9d72-93c2757fff0b"
version = "1.0.1"

[[deps.ScopedValues]]
deps = ["HashArrayMappedTries", "Logging"]
git-tree-sha1 = "ac4b837d89a58c848e85e698e2a2514e9d59d8f6"
uuid = "7e506255-f358-4e82-b7e4-beb19740aa63"
version = "1.6.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.Setfield]]
deps = ["ConstructionBase", "Future", "MacroTools", "StaticArraysCore"]
git-tree-sha1 = "c5391c6ace3bc430ca630251d02ea9687169ca68"
uuid = "efcf1570-3423-57d1-acb7-fd33fddbac46"
version = "1.1.2"

[[deps.ShowCases]]
git-tree-sha1 = "7f534ad62ab2bd48591bdeac81994ea8c445e4a5"
uuid = "605ecd9f-84a6-4c9e-81e2-4798472b76a3"
version = "0.1.0"

[[deps.SimpleTraits]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "be8eeac05ec97d379347584fa9fe2f5f76795bcb"
uuid = "699a6c99-e7fa-54fc-8d76-47d257e15c1d"
version = "0.9.5"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "64d974c2e6fdf07f8155b5b2ca2ffa9069b608d9"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.2"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.12.0"

[[deps.SparseInverseSubset]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "52962839426b75b3021296f7df242e40ecfc0852"
uuid = "dc90abb0-5640-4711-901d-7e5b23a2fada"
version = "0.1.2"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "2700b235561b0335d5bef7097a111dc513b8655e"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.7.2"
weakdeps = ["ChainRulesCore"]

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

[[deps.SplittablesBase]]
deps = ["Setfield", "Test"]
git-tree-sha1 = "e08a62abc517eb79667d0a29dc08a3b589516bb5"
uuid = "171d559e-b47b-412a-8079-5efa626c420e"
version = "0.1.15"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "246a8bb2e6667f832eea063c3a56aef96429a3db"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.18"
weakdeps = ["ChainRulesCore", "Statistics"]

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

[[deps.StaticArraysCore]]
git-tree-sha1 = "6ab403037779dae8c514bad259f32a447262455a"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.4"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "ae3bb1eb3bba077cd276bc5cfc337cc65c3075c0"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.1"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "178ed29fd5b2a2cfc3bd31c13375ae925623ff36"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.8.0"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "IrrationalConstants", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "aceda6f4e598d331548e04cc6b2124a6148138e3"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.10"

[[deps.StructArrays]]
deps = ["ConstructionBase", "DataAPI", "Tables"]
git-tree-sha1 = "ad8002667372439f2e3611cfd14097e03fa4bccd"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.7.3"
weakdeps = ["Adapt", "GPUArraysCore", "KernelAbstractions", "LinearAlgebra", "SparseArrays", "StaticArrays"]

    [deps.StructArrays.extensions]
    StructArraysAdaptExt = "Adapt"
    StructArraysGPUArraysCoreExt = ["GPUArraysCore", "KernelAbstractions"]
    StructArraysLinearAlgebraExt = "LinearAlgebra"
    StructArraysSparseArraysExt = "SparseArrays"
    StructArraysStaticArraysExt = "StaticArrays"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.8.3+2"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "OrderedCollections", "TableTraits"]
git-tree-sha1 = "f2c1efbc8f3a609aadf318094f8fc5204bdaf344"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.12.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.Transducers]]
deps = ["Accessors", "ArgCheck", "BangBang", "Baselet", "CompositionsBase", "ConstructionBase", "DefineSingletons", "Distributed", "InitialValues", "Logging", "Markdown", "MicroCollections", "SplittablesBase", "Tables"]
git-tree-sha1 = "4aa1fdf6c1da74661f6f5d3edfd96648321dade9"
uuid = "28d57a85-8fef-5791-bfe6-a80928e7c999"
version = "0.4.85"

    [deps.Transducers.extensions]
    TransducersAdaptExt = "Adapt"
    TransducersBlockArraysExt = "BlockArrays"
    TransducersDataFramesExt = "DataFrames"
    TransducersLazyArraysExt = "LazyArrays"
    TransducersOnlineStatsBaseExt = "OnlineStatsBase"
    TransducersReferenceablesExt = "Referenceables"

    [deps.Transducers.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    BlockArrays = "8e7c35d0-a365-5155-bbbb-fb81a777f24e"
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    LazyArrays = "5078a376-72f3-5289-bfd5-ec5146d43c02"
    OnlineStatsBase = "925886fa-5bf2-5e8e-b522-a9147a512338"
    Referenceables = "42d2dcc6-99eb-4e98-b66c-637b7d73030e"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnsafeAtomics]]
git-tree-sha1 = "0f30765c32d66d58e41f4cb5624d4fc8a82ec13b"
uuid = "013be700-e6cd-48c3-b4a1-df204f14c38f"
version = "0.3.1"

    [deps.UnsafeAtomics.extensions]
    UnsafeAtomicsLLVM = ["LLVM"]

    [deps.UnsafeAtomics.weakdeps]
    LLVM = "929cbde3-209d-540e-8aea-75f648917ca0"

[[deps.Zygote]]
deps = ["AbstractFFTs", "ChainRules", "ChainRulesCore", "DiffRules", "Distributed", "FillArrays", "ForwardDiff", "GPUArraysCore", "IRTools", "InteractiveUtils", "LinearAlgebra", "LogExpFunctions", "MacroTools", "NaNMath", "PrecompileTools", "Random", "SparseArrays", "SpecialFunctions", "Statistics", "ZygoteRules"]
git-tree-sha1 = "a29cbf3968d36022198bcc6f23fdfd70f7caf737"
uuid = "e88e6eb3-aa80-5325-afca-941959d7151f"
version = "0.7.10"

    [deps.Zygote.extensions]
    ZygoteAtomExt = "Atom"
    ZygoteColorsExt = "Colors"
    ZygoteDistancesExt = "Distances"
    ZygoteTrackerExt = "Tracker"

    [deps.Zygote.weakdeps]
    Atom = "c52e3926-4ff0-5f6e-af25-54175e0327b1"
    Colors = "5ae59095-9a9b-59fe-a467-6f913c188581"
    Distances = "b4f34e82-e78d-54a5-968a-f98e89d6e8f7"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"

[[deps.ZygoteRules]]
deps = ["ChainRulesCore", "MacroTools"]
git-tree-sha1 = "434b3de333c75fc446aa0d19fc394edafd07ab08"
uuid = "700de1a5-db45-46bc-99cf-38207098b444"
version = "0.2.7"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"
"""

# ╔═╡ Cell order:
# ╠═86239529-c9eb-4275-8f60-1cb9410a3b9d
# ╠═5b5507eb-8029-4eb9-b591-c822bff93c85
# ╠═3d6cda01-a99a-4094-8e43-7f8a767cecae
# ╠═4520acbc-840d-4821-8b89-c46d997be9bb
# ╠═e4384c63-90a2-4340-8b3d-d22eb2e9d86d
# ╠═20354b9c-782d-496a-8fa4-4a22097a1c19
# ╠═ebd95a83-20a8-4b2c-8dc6-c57339ed6f91
# ╠═4270d50e-2a00-4a6e-9178-da1acbfaf346
# ╠═e6a0c861-55e5-446f-89e3-f813e9fb930d
# ╠═dbdfa828-39d5-40b0-84a4-e06836e19572
# ╠═90277eb8-4557-40fa-abc3-e697f1047603
# ╠═8c4f8aca-f631-4fd9-b476-230a1afa333b
# ╠═12a7f11f-c4a2-4148-bff9-e9a7e3ce536e
# ╠═4776d9f4-0c5a-4f94-8ce3-34c49f049010
# ╠═100f5a8f-1230-4cac-891b-97a2ddf29d16
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
