### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 8e5dc43c-a9b8-4938-8f1a-6111cc3e9a8b
begin
	using Flux
	using NNlib
	using LinearAlgebra
	using Statistics
end

# ╔═╡ 3327c95a-d2a2-4d8c-88af-31c15f9c2aec
begin
	# ==========================================
	# 1. 位置编码 (Positional Encoding)
	# ==========================================
	# Transformer 不包含循环和卷积，需要显式注入位置信息。
	struct PositionalEncoding
	    W::AbstractMatrix  # 预计算的位置矩阵
	end
	
	function PositionalEncoding(d_model::Int, max_len::Int=1000)
	    pe = zeros(Float32, d_model, max_len)
	    for pos in 1:max_len
	        for i in 1:2:d_model
	            div_term = exp((i-1) * -log(10000.0) / d_model)
	            pe[i, pos] = sin((pos-1) * div_term)
	            if i+1 <= d_model
	                pe[i+1, pos] = cos((pos-1) * div_term)
	            end
	        end
	    end
	    return PositionalEncoding(pe)
	end
	
	Flux.@layer PositionalEncoding
	
	function (pe::PositionalEncoding)(x)
	    # x shape: (d_model, seq_len, batch_size)
	    seq_len = size(x, 2)
	    # 将位置编码加到输入嵌入上（切片以匹配当前序列长度）
	    return x .+ pe.W[:, 1:seq_len]
	end
end

# ╔═╡ d712395d-f5c0-4115-896d-4dc81b255e38
begin
	# ==========================================
	# 2. 多头注意力机制 (Multi-Head Attention)
	# ==========================================
	struct MultiHeadAttention
	    n_head::Int
	    d_k::Int
	    d_v::Int
	    W_q::Dense
	    W_k::Dense
	    W_v::Dense
	    W_o::Dense
	end
	
	function MultiHeadAttention(d_model::Int, n_head::Int)
	    d_k = d_model ÷ n_head
	    d_v = d_model ÷ n_head
	    
	    return MultiHeadAttention(
	        n_head, d_k, d_v,
	        Dense(d_model, d_model), # Q projection
	        Dense(d_model, d_model), # K projection
	        Dense(d_model, d_model), # V projection
	        Dense(d_model, d_model)  # Output projection
	    )
	end
	
	Flux.@layer MultiHeadAttention
	
	function (mha::MultiHeadAttention)(query, key, value; mask=nothing)
	    # 输入维度: (d_model, seq_len, batch_size)
	    batch_size = size(query, 3)
	    seq_len_q = size(query, 2)
	    seq_len_k = size(key, 2)
	    
	    # 1. 线性变换
	    Q = mha.W_q(query)
	    K = mha.W_k(key)
	    V = mha.W_v(value)
	    
	    # 2. 分头 (Split Heads)
	    # 变换为: (d_k, n_head, seq_len, batch_size)
	    Q = reshape(Q, mha.d_k, mha.n_head, seq_len_q, batch_size)
	    K = reshape(K, mha.d_k, mha.n_head, seq_len_k, batch_size)
	    V = reshape(V, mha.d_v, mha.n_head, seq_len_k, batch_size)
	    
	    # 3. 调整维度以进行批量矩阵乘法
	    # 目标: (d_k, seq_len, n_head * batch_size)
	    # permutedims 将 seq_len 移到第2维，将 head 这里的维度展平到 batch 中
	    Q_flat = permutedims(Q, (1, 3, 2, 4)) # (d_k, seq, n_head, batch)
	    Q_flat = reshape(Q_flat, mha.d_k, seq_len_q, :) 
	    
	    K_flat = permutedims(K, (1, 3, 2, 4))
	    K_flat = reshape(K_flat, mha.d_k, seq_len_k, :)
	    
	    V_flat = permutedims(V, (1, 3, 2, 4))
	    V_flat = reshape(V_flat, mha.d_v, seq_len_k, :)
	    
	    # 4. 缩放点积注意力 (Scaled Dot-Product Attention)
	    # scores: (seq_len_k, seq_len_q, batch_flat)
	    scores = batched_mul(permutedims(K_flat, (2, 1, 3)), Q_flat) ./ sqrt(Float32(mha.d_k))
	    
	    # 如果有 mask，在这里应用 (将 mask 位置设为 -Inf)
	    if mask !== nothing
	        scores = scores .+ mask
	    end
	    
	    attn_weights = softmax(scores, dims=1)
	    
	    # weighted values: (d_v, seq_len_q, batch_flat)
	    output_flat = batched_mul(V_flat, attn_weights)
	    
	    # 5. 恢复维度 (Concatenate Heads)
	    output = reshape(output_flat, mha.d_v, seq_len_q, mha.n_head, batch_size)
	    output = permutedims(output, (1, 3, 2, 4)) # (d_v, n_head, seq, batch)
	    output = reshape(output, mha.d_v * mha.n_head, seq_len_q, batch_size)
	    
	    # 6. 最终线性变换
	    return mha.W_o(output)
	end
	
end

# ╔═╡ a34ccd36-7ec1-44ef-8edf-ade21b026b87
begin
	# ==========================================
	# 3. Transformer 编码器层 (Encoder Layer)
	# ==========================================
	struct EncoderLayer
	    mha::MultiHeadAttention
	    ffn::Chain
	    norm1::LayerNorm
	    norm2::LayerNorm
	    dropout::Dropout
	end
	
	function EncoderLayer(d_model::Int, n_head::Int, d_ff::Int; dropout_prob=0.1)
	    mha = MultiHeadAttention(d_model, n_head)
	    ffn = Chain(
	        Dense(d_model, d_ff, relu),
	        Dense(d_ff, d_model),
	        Dropout(dropout_prob)
	    )
	    return EncoderLayer(
	        mha,
	        ffn,
	        LayerNorm(d_model),
	        LayerNorm(d_model),
	        Dropout(dropout_prob)
	    )
	end
	
	Flux.@layer EncoderLayer
	
	function (l::EncoderLayer)(x; mask=nothing)
	    # 1. Self-Attention 子层
	    # 残差连接 + LayerNorm
	    # 这里的顺序是 Post-LN (Attention -> Add -> Norm)，也可以用 Pre-LN
	    attn_out = l.mha(x, x, x; mask=mask)
	    x = l.norm1(x + l.dropout(attn_out))
	    
	    # 2. Feed Forward 子层
	    ffn_out = l.ffn(x)
	    x = l.norm2(x + l.dropout(ffn_out))
	    
	    return x
	end
end

# ╔═╡ a7d90ef1-d71a-4805-b04c-a58cfcf8a4af
begin
	# ==========================================
	# 4. 完整的 Transformer 编码器模型
	# ==========================================
	struct TransformerEncoder
	    embedding::Embedding
	    pos_encoding::PositionalEncoding
	    layers::Vector{EncoderLayer}
	    norm::LayerNorm # 最终的归一化
	end
	
	function TransformerEncoder(; vocab_size::Int, d_model::Int, n_layers::Int, n_head::Int, d_ff::Int, max_len::Int=100, dropout_prob=0.1)
	    return TransformerEncoder(
	        Embedding(vocab_size, d_model),
	        PositionalEncoding(d_model, max_len),
	        [EncoderLayer(d_model, n_head, d_ff; dropout_prob=dropout_prob) for _ in 1:n_layers],
	        LayerNorm(d_model)
	    )
	end
	
	Flux.@layer TransformerEncoder
	
	function (m::TransformerEncoder)(x; mask=nothing)
	    # x: (seq_len, batch_size) -> 整数索引
	    
	    # Embedding 得到的形状是 (d_model, seq_len, batch_size)
	    embeds = m.embedding(x)
	    
	    # 加上位置编码
	    x_out = m.pos_encoding(embeds)
	    
	    # 通过 N 层 Encoder
	    for layer in m.layers
	        x_out = layer(x_out; mask=mask)
	    end
	    
	    return m.norm(x_out)
	end
end

# ╔═╡ 1c545262-deff-11f0-35ee-3f5d38c2bc69
begin
	# ==========================================
	# 5. 分类任务示例头部 (Task Head)
	# ==========================================
	struct TransformerClassifier
	    encoder::TransformerEncoder
	    classifier::Dense
	end
	
	Flux.@layer TransformerClassifier
	
	function (m::TransformerClassifier)(x)
	    # 获取 Encoder 输出: (d_model, seq_len, batch_size)
	    encoded = m.encoder(x)
	    
	    # 简单的池化策略：取平均值 (Mean Pooling)
	    # 也可以只取第一个 token (CLS token 策略)
	    pooled = dropdims(mean(encoded, dims=2), dims=2) # -> (d_model, batch_size)
	    
	    # 分类
	    return m.classifier(pooled)
	end
end

# ╔═╡ a8a01c64-4d1f-4ab9-b50c-9142abf7d711
begin
# ==========================================
# 7. 辅助函数：生成因果掩码 (Causal Mask)
# ==========================================
"""
生成一个上三角矩阵掩码（对角线以上为 -Inf，其余为 0）。
用于防止 Decoder 在 Self-Attention 中看到未来的位置。
"""
function make_causal_mask(seq_len::Int)
	# 1. 创建全 1 矩阵
	# 2. triu(..., 1) 取上三角（不含对角线），其余位置变 0
	# 3. 乘以 -1f9
	# - 上三角位置变成 -1e9
	# - 下三角和对角线位置 (0) 变成 -0.0
	# 整个过程都是创建新数组，没有修改原数组
	return triu(ones(Float32, seq_len, seq_len), 1) .* -1.0f9
end
end

# ╔═╡ d01b7b63-afc0-45a8-96f3-3e525ce8286b
make_causal_mask(4)

# ╔═╡ 275ead05-e3e0-47a2-8be0-15b2c9edafed
begin
# ==========================================
# 8. Transformer 解码器层 (Decoder Layer)
# ==========================================
struct DecoderLayer
self_attn::MultiHeadAttention # Masked Self-Attention
cross_attn::MultiHeadAttention # Encoder-Decoder Attention
ffn::Chain
norm1::LayerNorm
norm2::LayerNorm
norm3::LayerNorm
dropout::Dropout
end

function DecoderLayer(d_model::Int, n_head::Int, d_ff::Int; dropout_prob=0.1)
    return DecoderLayer(
        MultiHeadAttention(d_model, n_head), # Self-Attention
        MultiHeadAttention(d_model, n_head), # Cross-Attention
        Chain(
            Dense(d_model, d_ff, relu),
            Dense(d_ff, d_model),
            Dropout(dropout_prob)
        ),
        LayerNorm(d_model),
        LayerNorm(d_model),
        LayerNorm(d_model),
        Dropout(dropout_prob)
    )
end

Flux.@layer DecoderLayer

function (l::DecoderLayer)(x, enc_output; look_ahead_mask=nothing, padding_mask=nothing)
    # x: Decoder 输入 (d_model, target_seq_len, batch_size)
    # enc_output: Encoder 输出 (d_model, source_seq_len, batch_size)
    
    # 1. Masked Self-Attention 子层
    # Query=x, Key=x, Value=x (加上 look_ahead_mask 防止作弊)
    attn1 = l.self_attn(x, x, x; mask=look_ahead_mask)
    x = l.norm1(x + l.dropout(attn1))
    
    # 2. Cross-Attention (Encoder-Decoder Attention) 子层
    # Query = 来自 Decoder 的 x
    # Key, Value = 来自 Encoder 的 output
    attn2 = l.cross_attn(x, enc_output, enc_output; mask=padding_mask)
    x = l.norm2(x + l.dropout(attn2))
    
    # 3. Feed Forward 子层
    ffn_out = l.ffn(x)
    x = l.norm3(x + l.dropout(ffn_out))
    
    return x
end
end

# ╔═╡ 2c42f8c3-dccd-4ea6-88fc-9ac63f6eb83e
begin
# ==========================================
# 9. 完整的 Transformer 解码器模型
# ==========================================
struct TransformerDecoder
embedding::Embedding
pos_encoding::PositionalEncoding
layers::Vector{DecoderLayer}
norm::LayerNorm
end

function TransformerDecoder(; vocab_size::Int, d_model::Int, n_layers::Int, n_head::Int, d_ff::Int, max_len::Int=100, dropout_prob=0.1)
    return TransformerDecoder(
        Embedding(vocab_size, d_model),
        PositionalEncoding(d_model, max_len),
        [DecoderLayer(d_model, n_head, d_ff; dropout_prob=dropout_prob) for _ in 1:n_layers],
        LayerNorm(d_model)
    )
end

Flux.@layer TransformerDecoder

function (m::TransformerDecoder)(x, enc_output; look_ahead_mask=nothing, padding_mask=nothing)
    # x: target input (tgt_seq_len, batch_size) -> 整数索引
    
    # Embedding
    embeds = m.embedding(x) # (d_model, seq_len, batch)
    
    # Positional Encoding
    x_out = m.pos_encoding(embeds)
    
    # 通过 Decoder Layers
    for layer in m.layers
        x_out = layer(x_out, enc_output; look_ahead_mask=look_ahead_mask, padding_mask=padding_mask)
    end
    
    return m.norm(x_out)
end
end

# ╔═╡ 22ae535d-3b91-44eb-b322-eda773be6180
begin
# ==========================================
# 10. 完整的 Seq2Seq Transformer
# ==========================================
struct Seq2SeqTransformer
encoder::TransformerEncoder
decoder::TransformerDecoder
final_projection::Dense # 将 decoder 输出映射回词表大小
end

function Seq2SeqTransformer(; 
    src_vocab_size::Int, 
    tgt_vocab_size::Int, 
    d_model::Int, 
    n_layers::Int, 
    n_head::Int, 
    d_ff::Int, 
    max_len::Int=100, 
    dropout_prob=0.1
)
    encoder = TransformerEncoder(
        vocab_size=src_vocab_size, d_model=d_model, n_layers=n_layers, 
        n_head=n_head, d_ff=d_ff, max_len=max_len, dropout_prob=dropout_prob
    )
    
    decoder = TransformerDecoder(
        vocab_size=tgt_vocab_size, d_model=d_model, n_layers=n_layers, 
        n_head=n_head, d_ff=d_ff, max_len=max_len, dropout_prob=dropout_prob
    )
    
    # 最后的线性层，将维度从 d_model 变换到 tgt_vocab_size
    final_projection = Dense(d_model, tgt_vocab_size)
    
    return Seq2SeqTransformer(encoder, decoder, final_projection)
end

Flux.@layer Seq2SeqTransformer

function (m::Seq2SeqTransformer)(src, tgt; src_mask=nothing, tgt_mask=nothing, cross_mask=nothing)
    # src: (src_len, batch)
    # tgt: (tgt_len, batch) - 通常是 Teacher Forcing 输入 (shifted right)
    
    # 1. 编码
    enc_output = m.encoder(src; mask=src_mask)
    
    # 2. 解码
    # 注意：这里需要生成因果掩码 (Causal Mask)
    tgt_seq_len = size(tgt, 1)
    causal_mask = make_causal_mask(tgt_seq_len)
    
    # 如果传入了外部 mask (如 padding mask)，则叠加
    if tgt_mask !== nothing
        causal_mask = causal_mask .+ tgt_mask
    end
    
    # 解码器前向传播
    dec_output = m.decoder(tgt, enc_output; look_ahead_mask=causal_mask, padding_mask=cross_mask)
    
    # 3. 投影到词汇表
    # dec_output: (d_model, tgt_len, batch)
    logits = m.final_projection(dec_output) 
    # logits: (tgt_vocab_size, tgt_len, batch)
    
    return logits
end
end

# ╔═╡ 50f3b2b4-fa63-4250-b1e6-5fe1311131ce
begin
    # ==========================================
    # 12. 自回归推理 / 贪婪解码 (Greedy Decoding)
    # ==========================================
    
    """
        greedy_decode(model, src, start_symbol, end_symbol; max_len=50)
    
    对单个样本进行自回归解码。
    
    参数:
    - model: 训练好的 Seq2SeqTransformer
    - src: 源序列输入，维度为 (seq_len, 1) 或 (seq_len,)
    - start_symbol: 起始符索引 (<SOS>)
    - end_symbol: 结束符索引 (<EOS>)
    - max_len: 生成的最大长度
    
    返回:
    - result: 生成的整数索引序列
    """
    function greedy_decode(model::Seq2SeqTransformer, src, start_symbol::Int, end_symbol::Int; max_len::Int=50)
        # 1. 确保输入是 (seq_len, batch_size) 格式，这里 batch_size = 1
        if ndims(src) == 1
            src = reshape(src, :, 1)
        end
        
        # 2. 编码器前向传播 (只计算一次)
        # 我们可以传入 src_mask 如果需要的话，这里简化处理
        memory = model.encoder(src) # -> (d_model, src_len, 1)
        
        # 3. 初始化解码器输入 (Start Token)
        #ys = [start_symbol]
        # Flux/Julia 通常处理矩阵，所以保持 (seq_len, batch) 格式
        ys = reshape([start_symbol], 1, 1) 
        
        for i in 1:max_len-1
            # 4. 准备掩码
            # 自回归推理时，我们依然需要掩码来保证 Transformer 结构的正确性，
            # 尽管实际上我们没有未来的 token，但函数接口需要。
            tgt_seq_len = size(ys, 1)
            causal_mask = make_causal_mask(tgt_seq_len)
            
            # 5. 解码器前向传播
            # 注意：这里我们每次都重新计算整个序列的 Attention。
            # 生产级实现通常使用 KV-Caching 来加速，但这需要修改 Attention 层内部结构。
            out = model.decoder(ys, memory; look_ahead_mask=causal_mask)
            
            # 6. 投影到词表空间
            # out shape: (d_model, curr_seq_len, 1)
            # prob shape: (vocab_size, curr_seq_len, 1)
            prob = model.final_projection(out)
            
            # 7. 获取最后一个时间步的预测
            # 我们只需要序列中最后一个 token 的输出
            last_token_logits = prob[:, end, 1] 
            
            # 8. 贪婪选择 (Argmax)
            # 找到概率最大的索引
            next_word = argmax(last_token_logits)
            
            # 9. 拼接到输入序列
            # vcat 用于在第一维 (seq_len) 拼接
            ys = vcat(ys, reshape([next_word], 1, 1))
            
            # 10. 检查是否遇到结束符
            if next_word == end_symbol
                break
            end
        end
        
        # 返回扁平化的结果向量
        return vec(ys)
    end
end

# ╔═╡ 15219309-e8e5-4276-a176-8bf4db385ebd
begin
	@show size(tgt_real)
	@show size(reshape(tgt_real, :))
	tgt_real_onehot0 = Flux.onehotbatch(reshape(tgt_real, :), 1:tgt_vocab)
	@show size(tgt_real_onehot0)
end

# ╔═╡ 3cab419d-0355-43ff-967d-544ab9aa2363
#=╠═╡
begin
# ==========================================
# 11. Seq2Seq 运行测试
# ==========================================
println("\n=== 开始 Seq2Seq Transformer 测试 ===")

# 参数设置
src_vocab = 100
tgt_vocab = 100
d_model = 32
seq_len = 10
batch_size = 4

# 实例化模型
seq2seq = Seq2SeqTransformer(
    src_vocab_size=src_vocab,
    tgt_vocab_size=tgt_vocab,
    d_model=d_model,
    n_layers=2,
    n_head=4,
    d_ff=64
)

# 模拟数据
# src: 输入序列
src_data = rand(1:src_vocab, seq_len, batch_size)
# tgt_input: 解码器输入 (Decoder input, shifted right), e.g., <SOS> w1 w2 ...
tgt_input = rand(1:tgt_vocab, seq_len, batch_size) 
# tgt_real: 真实标签 (Expected output), e.g., w1 w2 ... <EOS>
tgt_real = rand(1:tgt_vocab, seq_len, batch_size)

# 转换为 OneHot 用于 Loss 计算
tgt_real_onehot = Flux.onehotbatch(reshape(tgt_real, :), 1:tgt_vocab) # Flatten for easy loss
println("Target Real shape: ", size(tgt_real_onehot))

println("模型创建成功。")
println("Source shape: ", size(src_data))
println("Target Input shape: ", size(tgt_input))

# --- 前向传播 ---
# 输出形状应该是 (tgt_vocab_size, seq_len, batch_size)
logits = seq2seq(src_data, tgt_input)
println("Logits shape: ", size(logits))

# --- Loss 计算与反向传播 ---
# 我们需要 reshape logits 以匹配 crossentropy 的输入要求 (Classes, Total_Samples)
# Total_Samples = seq_len * batch_size

function compute_loss(m, x_src, x_tgt_in, x_tgt_out_flat)
    pred_logits = m(x_src, x_tgt_in)
    # Flatten: (Vocab, Seq, Batch) -> (Vocab, Seq*Batch)
    pred_flat = reshape(pred_logits, size(pred_logits, 1), :)
    return Flux.logitcrossentropy(pred_flat, x_tgt_out_flat)
end

loss = compute_loss(seq2seq, src_data, tgt_input, tgt_real_onehot)
println("初始 Loss: ", loss)

# 梯度更新测试
opt_state = Flux.setup(Flux.Adam(0.001), seq2seq)
grads = Flux.gradient(m -> compute_loss(m, src_data, tgt_input, tgt_real_onehot), seq2seq)

if !isnothing(grads[1])
    Flux.update!(opt_state, seq2seq, grads[1])
    println("Seq2Seq 梯度更新成功！")
    new_loss = compute_loss(seq2seq, src_data, tgt_input, tgt_real_onehot)
    println("更新后 Loss: ", new_loss)
else
    println("Seq2Seq 梯度计算失败。")
end
end
  ╠═╡ =#

# ╔═╡ 8f6c0dcf-0ed2-4ea1-8b09-e5e389649f67
#=╠═╡
begin
	# ==========================================
	# 13. 基于 RL 的自回归训练 (Policy Gradient) 完善版
	# ==========================================
	using CategoricalArrays # 如果需要可以用 Distributions.Categorical，这里我们手动实现简单的采样
	
	"""
	计算序列的奖励 (Reward)。
	这里为了简单，使用基于 Token 匹配的奖励：
	- 匹配正确: +1.0
	- 匹配错误: -0.0
	"""
	function compute_reward_simple(gen_seq::Vector{Int}, target_seq::Vector{Int})
	    len = min(length(gen_seq), length(target_seq))
	    if len == 0
	        return 0.0f0
	    end
	    matches = sum(gen_seq[1:len] .== target_seq[1:len])
	    return Float32(matches / length(target_seq))
	end
	
	"""
	根据概率分布进行采样
	"""
	function sample_action(probs::AbstractVector)
	    # 累积概率采样
	    c = cumsum(probs)
	    r = rand(Float32)
	    idx = findfirst(x -> x >= r, c)
	    return isnothing(idx) ? length(probs) : idx
	end
	
	"""
	执行一步 RL 训练 (REINFORCE 算法)
	"""
	function train_step_rl!(model::Seq2SeqTransformer, src, tgt_real, opt_state; max_len=20, start_token=1, end_token=2)
	    # 确保 src 是矩阵格式 (seq_len, batch_size=1)
	    if ndims(src) == 1
	        src = reshape(src, :, 1)
	    end
	    tgt_real_vec = vec(tgt_real)
	
	    # ==========================================
	    # 阶段 1：无梯度采样，生成动作轨迹
	    # ==========================================
	    gen_tokens = Int[]
	    
	    # 这一阶段不需要计算梯度
	    Flux.Zygote.ignore() do
	        enc_output = model.encoder(src)
	        ys = reshape([start_token], 1, 1)
	        
	        for i in 1:max_len
	            curr_len = size(ys, 1)
	            mask = make_causal_mask(curr_len)
	            
	            dec_out = model.decoder(ys, enc_output; look_ahead_mask=mask)
	            logits = model.final_projection(dec_out) # (vocab, curr_len, 1)
	            
	            # 获取最后一步并转为概率
	            last_logits = logits[:, end, 1]
	            probs = softmax(last_logits)
	            
	            # 采样动作 (增加探索性，不能只用 argmax)
	            next_token = sample_action(probs)
	            push!(gen_tokens, next_token)
	            
	            ys = vcat(ys, reshape([next_token], 1, 1))
	            
	            if next_token == end_token
	                break
	            end
	        end
	    end
	
	    # ==========================================
	    # 阶段 2：计算 Reward
	    # ==========================================
	    reward = compute_reward_simple(gen_tokens, tgt_real_vec)
	    # 减去 Baseline 以减少方差（这里简单设为 0.5）
	    advantage = Float32(reward - 0.5f0)
	
	    # ==========================================
	    # 阶段 3：有梯度计算 Loss 并更新
	    # ==========================================
	    # 如果没有生成任何内容，直接返回
	    if isempty(gen_tokens)
	        return 0.0f0
	    end
	
	    # 构建 decoder 的完整输入: [start_token, gen_token_1, gen_token_2, ...]
	    # 注意去掉最后一个生成的 token 以匹配 shifted-right 格式
	    dec_input_seq = vcat([start_token], gen_tokens[1:end-1])
	    dec_input = reshape(dec_input_seq, :, 1)
	
	    loss_val, grads = Flux.withgradient(model) do m
	        # 1. 前向传播计算整条轨迹的 logits
	        enc_out = m.encoder(src)
	        curr_len = size(dec_input, 1)
	        mask = make_causal_mask(curr_len)
	        
	        dec_out = m.decoder(dec_input, enc_out; look_ahead_mask=mask)
	        logits = m.final_projection(dec_out) # (vocab, curr_len, 1)
	        
	        # 2. 提取所选动作的 log 概率
	        # logits shape: (vocab, seq_len)
	        logits_flat = dropdims(logits, dims=3) 
	        log_probs_all = logsoftmax(logits_flat, dims=1)
	        
	        # 收集每一步我们实际采样的那个 token 的 log_prob
	        total_log_prob = 0.0f0
	        for t in 1:length(gen_tokens)
	            action = gen_tokens[t]
	            total_log_prob += log_probs_all[action, t]
	        end
	        
	        # 3. REINFORCE Loss = - log_prob * advantage
	        return -(total_log_prob * advantage)
	    end
	
	    # 更新模型参数
	    Flux.update!(opt_state, model, grads[1])
	
	    return loss_val
	end
	
	# === 测试 RL 训练 ===
	println("\n=== 测试 RL Policy Gradient 训练 ===")
	# 假设已经定义了 seq2seq 模型和 opt_state (从前面第11节继承)
	rl_opt_state = Flux.setup(Flux.Adam(1e-4), seq2seq)
	
	sample_src = rand(3:20, 5, 1) # 源句子
	sample_tgt_real = rand(3:20, 6, 1) # 期望生成的目标句子
	
	println("目标序列: ", vec(sample_tgt_real))
	
	# 运行几步 RL 看 Loss 变化
	for step in 1:5
	    rl_loss = train_step_rl!(seq2seq, sample_src, sample_tgt_real, rl_opt_state; max_len=10)
	    println("RL Step $step - Loss: $rl_loss")
	end
end
  ╠═╡ =#

# ╔═╡ ebb04223-4de5-4bc3-b129-8b5b6893967d
# ╠═╡ disabled = true
#=╠═╡
begin
    println("\n=== 自回归解码测试 ===")
    
    # 假设我们已经有了一个训练好的 seq2seq 模型
    # 这里定义特殊 token 的索引
    SOS_TOKEN = 1  # 假设 1 是 Start of Sentence
    EOS_TOKEN = 2  # 假设 2 是 End of Sentence
    
    # 创建一个简单的单样本输入
    # 假设源序列长度为 5
    sample_src = rand(3:100, 5) # 避开特殊 token
    println("输入序列: ", sample_src)
    
    # 执行生成
    # 注意：由于模型未训练，输出是随机的
    generated_seq = greedy_decode(
        seq2seq,         # 之前实例化的模型
        sample_src, 
        SOS_TOKEN, 
        EOS_TOKEN; 
        max_len=15
    )
    
    println("生成序列: ", generated_seq)
    
    println("测试完成。")
end
  ╠═╡ =#

# ╔═╡ cf43cc45-6356-44ab-9e7f-d4d04d6feab5
# ╠═╡ disabled = true
#=╠═╡
begin
	# ==========================================
	# 6. 运行测试
	# ==========================================
	
	# 超参数配置
	vocab_size = 1000
	d_model = 64
	n_layers = 2
	n_head = 4
	d_ff = 256
	seq_len = 20
	batch_size = 8
	num_classes = 5
	
	# 实例化模型
	encoder_model = TransformerEncoder(
	    vocab_size=vocab_size,
	    d_model=d_model,
	    n_layers=n_layers,
	    n_head=n_head,
	    d_ff=d_ff,
	    max_len=100
	)
	
	# 包装成一个分类器
	model = TransformerClassifier(
	    encoder_model,
	    Dense(d_model, num_classes)
	)
	
	# 模拟输入数据 (整数索引)
	# 维度: (seq_len, batch_size) - Flux Embedding 默认接受这种输入
	input_data = rand(1:vocab_size, seq_len, batch_size)
	target_labels = rand(1:num_classes, batch_size) # 目标类别
	target_onehot = Flux.onehotbatch(target_labels, 1:num_classes)
	@show size(input_data), size(target_labels), size(target_onehot)
	
	println("模型结构创建成功。")
	println("输入数据维度: ", size(input_data))
	
	# --- 前向传播测试 ---
	output = model(input_data)
	println("输出维度 (Classes, Batch): ", size(output))
	
	# --- 训练循环示例 ---
	loss_fn(x, y) = Flux.logitcrossentropy(model(x), y)
	optimizer = Flux.setup(Flux.Adam(0.001), model)
	
	println("\n开始一次梯度更新...")
	
	# 计算梯度
	grads = Flux.gradient(m -> Flux.logitcrossentropy(m(input_data), target_onehot), model)
	
	# 验证梯度是否存在
	if !isnothing(grads[1])
	    println("梯度计算成功。")
	    # 更新权重
	    Flux.update!(optimizer, model, grads[1])
	    println("权重更新完成。")
	else
	    println("梯度计算失败。")
	end
	
	# 再次计算 Loss 验证下降
	final_loss = loss_fn(input_data, target_onehot)
	println("当前 Loss: ", final_loss)
end
  ╠═╡ =#

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
CategoricalArrays = "324d7699-5711-5eae-9e2f-1d82baa6b597"
Flux = "587475ba-b771-5e3f-ad9e-33799f191a9c"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
NNlib = "872c559c-99b0-510c-b3b7-b6c96a88d5cd"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[compat]
CategoricalArrays = "~1.0.2"
Flux = "~0.16.7"
NNlib = "~0.9.32"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.12.4"
manifest_format = "2.0"
project_hash = "550d6f73933f162fc06650a8ae9b455228596bb5"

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
git-tree-sha1 = "856ecd7cebb68e5fc87abecd2326ad59f0f911f3"
uuid = "7d9f7c33-5ae7-4f3b-8dc6-eff91059b697"
version = "0.1.43"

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
git-tree-sha1 = "7e35fca2bdfba44d797c53dfe63a51fabf39bfc0"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "4.4.0"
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
git-tree-sha1 = "29bb0eb6f578a587a49da16564705968667f5fa8"
uuid = "a9b6321e-bd34-4604-b9c9-b65b8de01458"
version = "1.1.2"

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
git-tree-sha1 = "a49f9342fc60c2a2aaa4e0934f06755464fcf438"
uuid = "198e06fe-97b7-11e9-32a5-e1d131e6ad66"
version = "0.4.6"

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

[[deps.CategoricalArrays]]
deps = ["Compat", "DataAPI", "Future", "Missings", "Printf", "Requires", "Statistics", "Unicode"]
git-tree-sha1 = "73acb4ed51b1855e1b5ce5c610334363a98d13f1"
uuid = "324d7699-5711-5eae-9e2f-1d82baa6b597"
version = "1.0.2"

    [deps.CategoricalArrays.extensions]
    CategoricalArraysArrowExt = "Arrow"
    CategoricalArraysJSONExt = "JSON"
    CategoricalArraysRecipesBaseExt = "RecipesBase"
    CategoricalArraysSentinelArraysExt = "SentinelArrays"
    CategoricalArraysStatsBaseExt = "StatsBase"
    CategoricalArraysStructTypesExt = "StructTypes"

    [deps.CategoricalArrays.weakdeps]
    Arrow = "69666777-d1a9-59fb-9406-91d4454c9d45"
    JSON = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    SentinelArrays = "91c51154-3ec4-41a3-a24f-3f23e20d615c"
    StatsBase = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
    StructTypes = "856f2bd8-1eba-4b0a-8007-ebc267875bd4"

[[deps.ChainRules]]
deps = ["Adapt", "ChainRulesCore", "Compat", "Distributed", "GPUArraysCore", "IrrationalConstants", "LinearAlgebra", "Random", "RealDot", "SparseArrays", "SparseInverseSubset", "Statistics", "StructArrays", "SuiteSparse"]
git-tree-sha1 = "3b704353e517a957323bd3ac70fa7b669b5f48d4"
uuid = "082447d4-558c-5d27-93f4-14fc19e9eca2"
version = "1.72.6"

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
git-tree-sha1 = "e357641bb3e0638d353c4b29ea0e40ea644066a6"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.3"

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
git-tree-sha1 = "820f06722a87d9544f42679182eb0850690f9b45"
uuid = "f151be2c-9106-41f4-ab19-57ee4f262869"
version = "0.8.17"
weakdeps = ["Adapt"]

    [deps.EnzymeCore.extensions]
    AdaptExt = "Adapt"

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
git-tree-sha1 = "5bfcd42851cf2f1b303f51525a54dc5e98d408a3"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.15.0"

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStatisticsExt = "Statistics"

    [deps.FillArrays.weakdeps]
    PDMats = "90014a1f-27ba-587c-ab20-58faa44d9150"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.Flux]]
deps = ["Adapt", "ChainRulesCore", "Compat", "EnzymeCore", "Functors", "LinearAlgebra", "MLCore", "MLDataDevices", "MLUtils", "MacroTools", "NNlib", "OneHotArrays", "Optimisers", "Preferences", "ProgressLogging", "Random", "Reexport", "Setfield", "SparseArrays", "SpecialFunctions", "Statistics", "Zygote"]
git-tree-sha1 = "efa66783e2ad06bfd4c148cb34648e24c99f7626"
uuid = "587475ba-b771-5e3f-ad9e-33799f191a9c"
version = "0.16.7"

    [deps.Flux.extensions]
    FluxAMDGPUExt = "AMDGPU"
    FluxCUDAExt = "CUDA"
    FluxCUDAcuDNNExt = ["CUDA", "cuDNN"]
    FluxEnzymeExt = "Enzyme"
    FluxMPIExt = "MPI"
    FluxMPINCCLExt = ["CUDA", "MPI", "NCCL"]

    [deps.Flux.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"
    MPI = "da04e1cc-30fd-572f-bb4f-1f8673147195"
    NCCL = "3fe64909-d7a1-4096-9b7d-7a0f12cf0f6b"
    cuDNN = "02a925ec-e4fe-4b08-9a7e-0d78e3d38ccd"

[[deps.ForwardDiff]]
deps = ["CommonSubexpressions", "DiffResults", "DiffRules", "LinearAlgebra", "LogExpFunctions", "NaNMath", "Preferences", "Printf", "Random", "SpecialFunctions"]
git-tree-sha1 = "cd33c7538e68650bd0ddbb3f5bd50a4a0fa95b50"
uuid = "f6369f11-7733-5829-9624-2563aa707210"
version = "1.3.0"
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
git-tree-sha1 = "b5a371fcd1d989d844a4354127365611ae1e305f"
uuid = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
version = "0.9.39"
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
git-tree-sha1 = "d080e82120cc82114b4437780e03773d86d01c45"
uuid = "7e8f7934-dd98-4c1a-8fe8-92b47a384d40"
version = "1.16.0"

    [deps.MLDataDevices.extensions]
    MLDataDevicesAMDGPUExt = "AMDGPU"
    MLDataDevicesCUDAExt = "CUDA"
    MLDataDevicesChainRulesCoreExt = "ChainRulesCore"
    MLDataDevicesChainRulesExt = "ChainRules"
    MLDataDevicesComponentArraysExt = "ComponentArrays"
    MLDataDevicesFillArraysExt = "FillArrays"
    MLDataDevicesGPUArraysExt = "GPUArrays"
    MLDataDevicesMLUtilsExt = "MLUtils"
    MLDataDevicesMetalExt = ["GPUArrays", "Metal"]
    MLDataDevicesOneHotArraysExt = "OneHotArrays"
    MLDataDevicesOpenCLExt = ["GPUArrays", "OpenCL"]
    MLDataDevicesReactantExt = "Reactant"
    MLDataDevicesRecursiveArrayToolsExt = "RecursiveArrayTools"
    MLDataDevicesReverseDiffExt = "ReverseDiff"
    MLDataDevicesSparseArraysExt = "SparseArrays"
    MLDataDevicesTrackerExt = "Tracker"
    MLDataDevicesZygoteExt = "Zygote"
    MLDataDevicescuDNNExt = ["CUDA", "cuDNN"]
    MLDataDevicesoneAPIExt = ["GPUArrays", "oneAPI"]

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
git-tree-sha1 = "5aa36f7049a63a1528fe8f7c3f2113413ffd4e1f"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.2.1"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "0f27480397253da18fe2c12a4ba4eb9eb208bf3d"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.0"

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
git-tree-sha1 = "1d36ef11a9aaf1e8b74dacc6a731dd1de8fd493d"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.3.0"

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
git-tree-sha1 = "ed647f161e8b3f2973f24979ec074e8d084f1bee"
uuid = "431bcebd-1456-4ced-9d72-93c2757fff0b"
version = "1.0.0"

[[deps.ScopedValues]]
deps = ["HashArrayMappedTries", "Logging"]
git-tree-sha1 = "c3b2323466378a2ba15bea4b2f73b081e022f473"
uuid = "7e506255-f358-4e82-b7e4-beb19740aa63"
version = "1.5.0"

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
git-tree-sha1 = "f2685b435df2613e25fc10ad8c26dddb8640f547"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.6.1"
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
git-tree-sha1 = "b8693004b385c842357406e3af647701fe783f98"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.15"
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
deps = ["AliasTables", "DataAPI", "DataStructures", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "be5733d4a2b03341bdcab91cea6caa7e31ced14b"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.9"

[[deps.StructArrays]]
deps = ["ConstructionBase", "DataAPI", "Tables"]
git-tree-sha1 = "a2c37d815bf00575332b7bd0389f771cb7987214"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.7.2"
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
git-tree-sha1 = "b13c4edda90890e5b04ba24e20a310fbe6f249ff"
uuid = "013be700-e6cd-48c3-b4a1-df204f14c38f"
version = "0.3.0"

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
# ╠═8e5dc43c-a9b8-4938-8f1a-6111cc3e9a8b
# ╠═3327c95a-d2a2-4d8c-88af-31c15f9c2aec
# ╠═d712395d-f5c0-4115-896d-4dc81b255e38
# ╠═a34ccd36-7ec1-44ef-8edf-ade21b026b87
# ╠═a7d90ef1-d71a-4805-b04c-a58cfcf8a4af
# ╠═1c545262-deff-11f0-35ee-3f5d38c2bc69
# ╠═a8a01c64-4d1f-4ab9-b50c-9142abf7d711
# ╠═d01b7b63-afc0-45a8-96f3-3e525ce8286b
# ╠═275ead05-e3e0-47a2-8be0-15b2c9edafed
# ╠═2c42f8c3-dccd-4ea6-88fc-9ac63f6eb83e
# ╠═22ae535d-3b91-44eb-b322-eda773be6180
# ╠═50f3b2b4-fa63-4250-b1e6-5fe1311131ce
# ╠═3cab419d-0355-43ff-967d-544ab9aa2363
# ╠═15219309-e8e5-4276-a176-8bf4db385ebd
# ╠═ebb04223-4de5-4bc3-b129-8b5b6893967d
# ╠═8f6c0dcf-0ed2-4ea1-8b09-e5e389649f67
# ╠═cf43cc45-6356-44ab-9e7f-d4d04d6feab5
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
