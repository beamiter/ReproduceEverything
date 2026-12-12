module JuliaFunTransformers

using Flux
using Random: AbstractRNG, default_rng
using NNlib: batched_mul, batched_transpose, gelu, logsoftmax, softmax

export TransformerConfig,
    MultiHeadAttentionBlock,
    TransformerEncoder,
    TransformerDecoder,
    Seq2SeqTransformer,
    TransformerClassifier,
    causal_mask,
    key_padding_mask,
    combine_masks,
    seq2seq_batch,
    teacher_forcing_inputs,
    sequence_crossentropy,
    supervised_loss,
    token_accuracy,
    token_f1,
    sequence_exact_match,
    sequence_perplexity,
    parameter_count,
    train_step!,
    init_decode_cache,
    decode_step!,
    reset_decode_cache!,
    greedy_decode,
    greedy_decode_batch,
    beam_search_decode,
    beam_search_decode_batch

"""
Configuration shared by the encoder and decoder.

The implementation uses pre-layer normalization, GELU feed-forward blocks,
sinusoidal positions, and independent attention/residual dropout.
`position_gain` scales the fixed encoder and decoder position tables once
at construction. Its default of 1 keeps the original encoding.
`rotary=true` rotates projected queries and keys at each position. Set
`position_gain=0` to omit the additive table.
`relative_bias_radius=r` adds trainable head-specific logits indexed by
key minus query position, clipped to [-r,r]. Zero disables the bias.
"""
struct TransformerConfig
    d_model::Int
    n_heads::Int
    n_layers::Int
    d_ff::Int
    max_len::Int
    dropout::Float32
    attention_dropout::Float32
    position_gain::Float32
    rotary::Bool
    relative_bias_radius::Int

    function TransformerConfig(
        d_model::Int,
        n_heads::Int,
        n_layers::Int,
        d_ff::Int,
        max_len::Int,
        dropout::Real,
        attention_dropout::Real,
        position_gain::Real = 1.0,
        rotary::Bool = false,
        relative_bias_radius::Int = 0,
    )
        d_model > 0 || throw(ArgumentError("d_model must be positive"))
        n_heads > 0 || throw(ArgumentError("n_heads must be positive"))
        d_model % n_heads == 0 ||
            throw(ArgumentError("d_model ($d_model) must be divisible by n_heads ($n_heads)"))
        n_layers > 0 || throw(ArgumentError("n_layers must be positive"))
        rotary && isodd(d_model ÷ n_heads) &&
            throw(ArgumentError("rotary attention needs an even head dimension"))
        0 <= relative_bias_radius <= (typemax(Int)-1)÷2 ||
            throw(ArgumentError("relative_bias_radius must allow 2r+1 position buckets"))
        d_ff > 0 || throw(ArgumentError("d_ff must be positive"))
        max_len > 0 || throw(ArgumentError("max_len must be positive"))
        0 <= dropout < 1 || throw(ArgumentError("dropout must be in [0, 1)"))
        0 <= attention_dropout < 1 || throw(ArgumentError("attention_dropout must be in [0, 1)"))
        gain = Float32(position_gain)
        isfinite(gain) && gain >= 0 && position_gain >= 0 ||
            throw(ArgumentError("position_gain must be finite and nonnegative in Float32"))
        new(d_model, n_heads, n_layers, d_ff, max_len, Float32(dropout), Float32(attention_dropout), gain, rotary, relative_bias_radius)
    end
end

function TransformerConfig(;
    d_model::Int = 256,
    n_heads::Int = 8,
    n_layers::Int = 4,
    d_ff::Int = 4d_model,
    max_len::Int = 512,
    dropout::Real = 0.1,
    attention_dropout::Real = dropout,
    position_gain::Real = 1.0,
    rotary::Bool = false,
    relative_bias_radius::Int = 0,
)
    return TransformerConfig(d_model, n_heads, n_layers, d_ff, max_len, dropout, attention_dropout, position_gain, rotary, relative_bias_radius)
end

struct SinusoidalPositionEncoding{A<:AbstractMatrix}
    table::A
end

function SinusoidalPositionEncoding(d_model::Int, max_len::Int)
    d_model > 0 || throw(ArgumentError("d_model must be positive"))
    max_len > 0 || throw(ArgumentError("max_len must be positive"))

    table = Matrix{Float32}(undef, d_model, max_len)
    for position = 0:(max_len-1), dimension = 0:(d_model-1)
        frequency = exp(-log(10000.0f0) * (2 * (dimension ÷ 2)) / d_model)
        angle = Float32(position) * frequency
        table[dimension+1, position+1] = iseven(dimension) ? sin(angle) : cos(angle)
    end
    return SinusoidalPositionEncoding(table)
end

Flux.@layer SinusoidalPositionEncoding trainable=()

function (encoding::SinusoidalPositionEncoding)(x; offset::Int = 0)
    ndims(x) == 3 ||
        throw(DimensionMismatch("position encoding expects (d_model, sequence, batch)"))
    offset >= 0 || throw(ArgumentError("position offset must be nonnegative"))
    size(x, 1) == size(encoding.table, 1) ||
        throw(DimensionMismatch("input embedding dimension does not match the position encoding"))
    stop = offset + size(x, 2)
    stop <= size(encoding.table, 2) || throw(
        DimensionMismatch(
            "sequence ending at position $stop exceeds max_len $(size(encoding.table, 2))",
        ),
    )
    positions = reshape(encoding.table[:, (offset+1):stop], size(x, 1), size(x, 2), 1)
    return x .+ positions
end

struct TokenEmbedding{E,P,D}
    token::E
    position::P
    dropout::D
    scale::Float32
end

function TokenEmbedding(vocab_size::Int, config::TransformerConfig)
    vocab_size > 0 || throw(ArgumentError("vocab_size must be positive"))
    position = SinusoidalPositionEncoding(config.d_model, config.max_len)
    position.table .*= config.position_gain
    return TokenEmbedding(
        Flux.Embedding(vocab_size, config.d_model),
        position,
        Flux.Dropout(config.dropout),
        sqrt(Float32(config.d_model)),
    )
end

Flux.@layer TokenEmbedding

function (embedding::TokenEmbedding)(tokens; offset::Int=0)
    ndims(tokens) == 2 || throw(DimensionMismatch("tokens must have shape (sequence, batch)"))
    x = embedding.token(tokens) .* embedding.scale
    return embedding.dropout(embedding.position(x; offset))
end

function _token_matrix(tokens, label::AbstractString)
    if ndims(tokens) == 1
        tokens = reshape(tokens, :, 1)
    end
    ndims(tokens) == 2 || throw(DimensionMismatch("$label must have shape (sequence, batch)"))
    size(tokens, 1) > 0 || throw(DimensionMismatch("$label sequence cannot be empty"))
    size(tokens, 2) > 0 || throw(DimensionMismatch("$label batch cannot be empty"))
    return tokens
end

"""
Return a Boolean attention mask with shape `(key, query, 1)`.

`true` means that the key/query pair is blocked. The orientation matches the
attention score tensor used by this module: rows are keys and columns are
queries.
"""
function causal_mask(sequence_length::Int; like = nothing)
    sequence_length > 0 || throw(ArgumentError("sequence_length must be positive"))
    key_positions = reshape(Base.OneTo(sequence_length), sequence_length, 1, 1)
    query_positions = reshape(Base.OneTo(sequence_length), 1, sequence_length, 1)
    mask = key_positions .> query_positions
    return like === nothing ? mask : Flux.get_device(like)(mask)
end

"""
Create a Boolean key-padding mask with shape `(key, 1, batch)`.
"""
function key_padding_mask(tokens, pad_id::Integer)
    tokens = _token_matrix(tokens, "padding-mask tokens")
    return reshape(tokens .== pad_id, size(tokens, 1), 1, size(tokens, 2))
end

"""Combine Boolean masks using broadcasting; `nothing` entries are ignored."""
function combine_masks(masks...)
    result = nothing
    for mask in masks
        mask === nothing && continue
        eltype(mask) <: Bool || throw(ArgumentError("combine_masks accepts Boolean masks only"))
        result = result === nothing ? mask : result .| mask
    end
    return result
end

include("rotary.jl")

struct MultiHeadAttentionBlock{Q,K,V,O,D,R,B}
    query_projection::Q
    key_projection::K
    value_projection::V
    output_projection::O
    attention_dropout::D
    n_heads::Int
    head_dim::Int
    rotation::R
    relative_bias::B
end

# The original projection-injection constructor remains usable.
MultiHeadAttentionBlock(q,k,v,o,dropout,n_heads::Int,head_dim::Int) =
    MultiHeadAttentionBlock(q,k,v,o,dropout,n_heads,head_dim,nothing,nothing)
MultiHeadAttentionBlock(q,k,v,o,dropout,n_heads::Int,head_dim::Int,rotation) =
    MultiHeadAttentionBlock(q,k,v,o,dropout,n_heads,head_dim,rotation,nothing)

function MultiHeadAttentionBlock(d_model::Int, n_heads::Int;
                                 attention_dropout::Real = 0.0, rotation=nothing,
                                 relative_bias_radius::Int=0)
    d_model > 0 || throw(ArgumentError("d_model must be positive"))
    n_heads > 0 || throw(ArgumentError("n_heads must be positive"))
    d_model % n_heads == 0 ||
        throw(ArgumentError("d_model ($d_model) must be divisible by n_heads ($n_heads)"))
    0 <= attention_dropout < 1 || throw(ArgumentError("attention_dropout must be in [0, 1)"))
    if rotation !== nothing
        rotation isa SinusoidalPositionEncoding && size(rotation.table,1)==d_model÷n_heads &&
            iseven(d_model÷n_heads) || throw(ArgumentError("rotary table must match an even head dimension"))
    end
    0 <= relative_bias_radius <= (typemax(Int)-1)÷2 ||
        throw(ArgumentError("relative_bias_radius must allow 2r+1 position buckets"))
    bias = iszero(relative_bias_radius) ? nothing : zeros(Float32,2relative_bias_radius+1,n_heads)
    return MultiHeadAttentionBlock(
        Flux.Dense(d_model, d_model),
        Flux.Dense(d_model, d_model),
        Flux.Dense(d_model, d_model),
        Flux.Dense(d_model, d_model),
        Flux.Dropout(attention_dropout),
        n_heads,
        d_model ÷ n_heads,
        rotation,
        bias,
    )
end

Flux.@layer MultiHeadAttentionBlock

function _split_heads(x, n_heads::Int, head_dim::Int)
    sequence_length = size(x, 2)
    batch_size = size(x, 3)
    split = reshape(x, head_dim, n_heads, sequence_length, batch_size)
    return reshape(
        permutedims(split, (1, 3, 2, 4)),
        head_dim,
        sequence_length,
        n_heads * batch_size,
    )
end

function _merge_heads(x, n_heads::Int, batch_size::Int)
    head_dim, sequence_length, _ = size(x)
    split = reshape(x, head_dim, sequence_length, n_heads, batch_size)
    return reshape(
        permutedims(split, (1, 3, 2, 4)),
        head_dim * n_heads,
        sequence_length,
        batch_size,
    )
end

function _mask_for_scores(mask, key_length::Int, query_length::Int, n_heads::Int, batch_size::Int)
    if ndims(mask) == 2
        size(mask) == (key_length, query_length) || throw(
            DimensionMismatch("2-D attention mask must have shape ($key_length, $query_length)"),
        )
        return reshape(mask, key_length, query_length, 1, 1)
    elseif ndims(mask) == 3
        size(mask, 1) == key_length ||
            throw(DimensionMismatch("attention mask key dimension must be $key_length"))
        size(mask, 2) in (1, query_length) ||
            throw(DimensionMismatch("attention mask query dimension must be 1 or $query_length"))
        size(mask, 3) in (1, batch_size) ||
            throw(DimensionMismatch("attention mask batch dimension must be 1 or $batch_size"))
        return reshape(mask, key_length, size(mask, 2), 1, size(mask, 3))
    elseif ndims(mask) == 4
        size(mask, 1) == key_length ||
            throw(DimensionMismatch("attention mask key dimension must be $key_length"))
        size(mask, 2) in (1, query_length) ||
            throw(DimensionMismatch("attention mask query dimension must be 1 or $query_length"))
        size(mask, 3) in (1, n_heads) ||
            throw(DimensionMismatch("attention mask head dimension must be 1 or $n_heads"))
        size(mask, 4) in (1, batch_size) ||
            throw(DimensionMismatch("attention mask batch dimension must be 1 or $batch_size"))
        return mask
    end
    throw(DimensionMismatch("attention mask must have 2, 3, or 4 dimensions"))
end

# Preserve small differences when both terms have a large common offset.
# Quarter scaling leaves room for a sum and a subtraction. TwoSum recovers
# the low part of each sum, which we add after subtracting the shared peak.
function _additive_logits(::Type{S}, scores, shaped, blocked, inactive) where S
    raw = ifelse.(blocked, zero(S), S.(scores) .+ S.(shaped))
    cutoff = inv(sqrt(eps(S)))
    any(x -> abs(x) > cutoff, raw) || return raw
    a = ifelse.(blocked, zero(S), S.(scores) ./ S(4))
    b = ifelse.(blocked, zero(S), S.(shaped) ./ S(4))
    all(isfinite, a) && all(isfinite, b) || return raw
    high = a .+ b
    part = high .- a
    low = (a .- (high .- part)) .+ (b .- part)
    peak = maximum(ifelse.(blocked, -floatmax(S), high); dims=1)
    center = ifelse.(inactive, zero(S), peak)
    return ((high .- center) .+ low) .* S(4)
end

# Additive masks can use -Inf as a hard block. The softmax of a column of
# -Inf is undefined. Give those columns a finite input and remove their
# output before dropout so the softmax pullback is finite too.
function _additive_attention_weights(scores, shaped)
    T = promote_type(eltype(scores), eltype(shaped))
    S = T === Float16 ? Float32 : T
    blocked = shaped .== -Inf
    inactive = all(blocked; dims=1)
    biased = _additive_logits(S, scores, shaped, blocked, inactive)
    logits = ifelse.(inactive, zero(S), ifelse.(blocked, S(-Inf), biased))
    weights = softmax(logits; dims=1)
    return ifelse.(blocked, zero(T), T.(weights))
end

function _attention_weights(scores, mask, n_heads::Int, batch_size::Int)
    mask === nothing && return softmax(scores; dims=1)
    shaped = _mask_for_scores(mask, size(scores, 1), size(scores, 2), n_heads, batch_size)
    eltype(shaped) <: Bool || return _additive_attention_weights(scores, shaped)
    # A finite sentinel alone gives uniform attention to a fully blocked
    # query. Explicitly zero the blocked keys and normalize only active ones.
    masked = ifelse.(shaped, -floatmax(eltype(scores)), scores)
    weights = ifelse.(shaped, zero(eltype(scores)), softmax(masked; dims=1))
    totals = sum(weights; dims=1)
    return weights ./ ifelse.(totals .> 0, totals, one(eltype(weights)))
end

function (attention::MultiHeadAttentionBlock)(query, key, value; mask = nothing)
    for (name, tensor) in (("query", query), ("key", key), ("value", value))
        ndims(tensor) == 3 ||
            throw(DimensionMismatch("$name must have shape (d_model, sequence, batch)"))
    end
    d_model = attention.n_heads * attention.head_dim
    all(size(tensor, 1) == d_model for tensor in (query, key, value)) ||
        throw(DimensionMismatch("query, key, and value must use d_model=$d_model"))
    size(key, 2) == size(value, 2) ||
        throw(DimensionMismatch("key and value sequence lengths must match"))
    all(size(tensor, 3) == size(query, 3) for tensor in (key, value)) ||
        throw(DimensionMismatch("query, key, and value batch sizes must match"))

    k = _key_heads(attention, key)
    v = _split_heads(attention.value_projection(value), attention.n_heads, attention.head_dim)

    return _attend_projected(attention, query, permutedims(k, (2, 1, 3)), v, mask)
end

_relative_scores(scores,::Nothing,offset) = scores

# A single learned table per attention block, shared across examples.
# The cache always starts at key position zero. Chunked queries start at
# the current prefix length, including in source cross-attention.
function _relative_scores(scores,bias::AbstractMatrix,offset::Int)
    keys,queries,heads,batch = size(scores)
    isodd(size(bias,1)) && size(bias,2)==heads ||
        throw(DimensionMismatch("relative bias must have shape (2r+1, heads)"))
    0 <= offset <= typemax(Int)-queries || throw(ArgumentError("invalid query offset"))
    radius = size(bias,1) ÷ 2
    k = reshape(Base.OneTo(keys),keys,1)
    q = reshape((offset+1):(offset+queries),1,queries)
    buckets = clamp.(k .- q,-radius,radius) .+ (radius+1)
    indices = Flux.get_device(scores)(buckets)
    return scores .+ reshape(bias[indices,:],keys,queries,heads,1)
end

function _attend_projected(attention, query, transposed_keys, v, mask, offset=0)
    batch_size = size(query, 3)
    query_length = size(query, 2)
    key_length = size(v, 2)
    q = _split_heads(attention.query_projection(query), attention.n_heads, attention.head_dim)
    q = _rotary_heads(q, attention.rotation, offset)
    scale = sqrt(convert(eltype(q), attention.head_dim))
    scores = batched_mul(transposed_keys, q) ./ scale
    scores = reshape(scores, key_length, query_length, attention.n_heads, batch_size)
    scores = _relative_scores(scores, attention.relative_bias, offset)
    weights = _attention_weights(scores, mask, attention.n_heads, batch_size)
    weights = attention.attention_dropout(weights)
    weights = reshape(weights, key_length, query_length, attention.n_heads * batch_size)

    attended = batched_mul(v, weights)
    merged = _merge_heads(attended, attention.n_heads, batch_size)
    return attention.output_projection(merged)
end

function _feed_forward(d_model::Int, d_ff::Int, dropout::Real)
    return Flux.Chain(
        Flux.Dense(d_model, d_ff, gelu),
        Flux.Dropout(dropout),
        Flux.Dense(d_ff, d_model),
    )
end

struct EncoderLayer{A,F,N1,N2,D}
    self_attention::A
    feed_forward::F
    attention_norm::N1
    feed_forward_norm::N2
    residual_dropout::D
end

function EncoderLayer(config::TransformerConfig, rotation=_rotary_table(config))
    return EncoderLayer(
        MultiHeadAttentionBlock(
            config.d_model,
            config.n_heads;
            attention_dropout = config.attention_dropout,
            rotation,
            relative_bias_radius = config.relative_bias_radius,
        ),
        _feed_forward(config.d_model, config.d_ff, config.dropout),
        Flux.LayerNorm(config.d_model),
        Flux.LayerNorm(config.d_model),
        Flux.Dropout(config.dropout),
    )
end

Flux.@layer EncoderLayer

function (layer::EncoderLayer)(x; mask = nothing)
    normalized = layer.attention_norm(x)
    x =
        x + layer.residual_dropout(
            layer.self_attention(normalized, normalized, normalized; mask = mask),
        )
    return x + layer.residual_dropout(layer.feed_forward(layer.feed_forward_norm(x)))
end

struct DecoderLayer{S,C,F,N1,N2,N3,D}
    self_attention::S
    cross_attention::C
    feed_forward::F
    self_attention_norm::N1
    cross_attention_norm::N2
    feed_forward_norm::N3
    residual_dropout::D
end

function DecoderLayer(config::TransformerConfig, rotation=_rotary_table(config))
    attention() = MultiHeadAttentionBlock(
        config.d_model,
        config.n_heads;
        attention_dropout = config.attention_dropout,
        rotation,
        relative_bias_radius = config.relative_bias_radius,
    )
    return DecoderLayer(
        attention(),
        attention(),
        _feed_forward(config.d_model, config.d_ff, config.dropout),
        Flux.LayerNorm(config.d_model),
        Flux.LayerNorm(config.d_model),
        Flux.LayerNorm(config.d_model),
        Flux.Dropout(config.dropout),
    )
end

Flux.@layer DecoderLayer

function (layer::DecoderLayer)(x, memory; self_mask = nothing, memory_mask = nothing)
    normalized = layer.self_attention_norm(x)
    x =
        x + layer.residual_dropout(
            layer.self_attention(normalized, normalized, normalized; mask = self_mask),
        )
    x =
        x + layer.residual_dropout(
            layer.cross_attention(
                layer.cross_attention_norm(x),
                memory,
                memory;
                mask = memory_mask,
            ),
        )
    return x + layer.residual_dropout(layer.feed_forward(layer.feed_forward_norm(x)))
end

struct TransformerEncoder{E,L,N}
    embedding::E
    layers::L
    final_norm::N
end

function TransformerEncoder(vocab_size::Int, config::TransformerConfig)
    rotation = _rotary_table(config)
    return TransformerEncoder(
        TokenEmbedding(vocab_size, config),
        [EncoderLayer(config, rotation) for _ = 1:config.n_layers],
        Flux.LayerNorm(config.d_model),
    )
end

Flux.@layer TransformerEncoder

function (encoder::TransformerEncoder)(tokens; mask = nothing)
    tokens = _token_matrix(tokens, "encoder tokens")
    x = encoder.embedding(tokens)
    for layer in encoder.layers
        x = layer(x; mask = mask)
    end
    return encoder.final_norm(x)
end

struct TransformerDecoder{E,L,N}
    embedding::E
    layers::L
    final_norm::N
end

function TransformerDecoder(vocab_size::Int, config::TransformerConfig)
    rotation = _rotary_table(config)
    return TransformerDecoder(
        TokenEmbedding(vocab_size, config),
        [DecoderLayer(config, rotation) for _ = 1:config.n_layers],
        Flux.LayerNorm(config.d_model),
    )
end

Flux.@layer TransformerDecoder

function (decoder::TransformerDecoder)(tokens, memory; self_mask = nothing, memory_mask = nothing)
    tokens = _token_matrix(tokens, "decoder tokens")
    ndims(memory) == 3 ||
        throw(DimensionMismatch("encoder memory must have shape (d_model, sequence, batch)"))
    size(tokens, 2) == size(memory, 3) ||
        throw(DimensionMismatch("decoder tokens and encoder memory must have equal batch sizes"))
    x = decoder.embedding(tokens)
    for layer in decoder.layers
        x = layer(x, memory; self_mask = self_mask, memory_mask = memory_mask)
    end
    return decoder.final_norm(x)
end

struct Seq2SeqTransformer{E,D,P}
    encoder::E
    decoder::D
    output_projection::P
    src_pad_id::Int
    tgt_pad_id::Int
    bos_id::Int
    eos_id::Int
    src_vocab_size::Int
    tgt_vocab_size::Int
end

function Seq2SeqTransformer(;
    src_vocab_size::Int,
    tgt_vocab_size::Int,
    config::TransformerConfig = TransformerConfig(),
    src_pad_id::Int = 1,
    tgt_pad_id::Int = 1,
    bos_id::Int = 2,
    eos_id::Int = 3,
)
    src_vocab_size > 0 || throw(ArgumentError("src_vocab_size must be positive"))
    tgt_vocab_size > 0 || throw(ArgumentError("tgt_vocab_size must be positive"))
    1 <= src_pad_id <= src_vocab_size ||
        throw(ArgumentError("src_pad_id must be in the source vocabulary"))
    all(1 .<= (tgt_pad_id, bos_id, eos_id) .<= tgt_vocab_size) ||
        throw(ArgumentError("target special-token ids must be in the target vocabulary"))
    length(Set((tgt_pad_id, bos_id, eos_id))) == 3 ||
        throw(ArgumentError("tgt_pad_id, bos_id, and eos_id must be distinct"))
    return Seq2SeqTransformer(
        TransformerEncoder(src_vocab_size, config),
        TransformerDecoder(tgt_vocab_size, config),
        Flux.Dense(config.d_model, tgt_vocab_size),
        src_pad_id,
        tgt_pad_id,
        bos_id,
        eos_id,
        src_vocab_size,
        tgt_vocab_size,
    )
end

Flux.@layer Seq2SeqTransformer trainable=(encoder, decoder, output_projection)

function _source_mask(model::Seq2SeqTransformer, src)
    return key_padding_mask(src, model.src_pad_id)
end

function _target_mask(model::Seq2SeqTransformer, target)
    return combine_masks(
        causal_mask(size(target, 1); like = target),
        key_padding_mask(target, model.tgt_pad_id),
    )
end

function _decoder_hidden(model::Seq2SeqTransformer, src, target_input)
    src = _token_matrix(src, "source tokens")
    target_input = _token_matrix(target_input, "target-input tokens")
    size(src, 2) == size(target_input, 2) ||
        throw(DimensionMismatch("source and target batch sizes must match"))

    source_mask = _source_mask(model, src)
    memory = model.encoder(src; mask = source_mask)
    return model.decoder(
        target_input,
        memory;
        self_mask = _target_mask(model, target_input),
        memory_mask = source_mask,
    )
end

function (model::Seq2SeqTransformer)(src, target_input)
    return model.output_projection(_decoder_hidden(model, src, target_input))
end

struct TransformerClassifier{E,H}
    encoder::E
    head::H
    pad_id::Int
end

function TransformerClassifier(;
    vocab_size::Int,
    n_classes::Int,
    config::TransformerConfig = TransformerConfig(),
    pad_id::Int = 1,
)
    n_classes > 1 || throw(ArgumentError("n_classes must be greater than one"))
    1 <= pad_id <= vocab_size || throw(ArgumentError("pad_id must be in the vocabulary"))
    return TransformerClassifier(
        TransformerEncoder(vocab_size, config),
        Flux.Dense(config.d_model, n_classes),
        pad_id,
    )
end

Flux.@layer TransformerClassifier trainable=(encoder, head)

function (model::TransformerClassifier)(tokens)
    tokens = _token_matrix(tokens, "classifier tokens")
    valid = tokens .!= model.pad_id
    any(valid; dims = 1) |> all ||
        throw(ArgumentError("every classifier sample must contain at least one non-padding token"))
    encoded = model.encoder(tokens; mask = key_padding_mask(tokens, model.pad_id))
    weights = reshape(valid, 1, size(valid, 1), size(valid, 2))
    counts = reshape(sum(valid; dims = 1), 1, size(valid, 2))
    pooled = dropdims(sum(encoded .* weights; dims = 2); dims = 2) ./ counts
    return model.head(pooled)
end

"""Shift target tokens right and prepend `bos_id` for teacher forcing."""
function teacher_forcing_inputs(targets, bos_id::Integer)
    targets = _token_matrix(targets, "target tokens")
    bos_row = zero.(targets[1:1, :]) .+ bos_id
    return size(targets, 1) == 1 ? bos_row : vcat(bos_row, targets[1:(end-1), :])
end

include("sequence_batch.jl")
include("sequence_loss.jl")

function token_accuracy(logits, targets; pad_id::Integer)
    targets = _sequence_targets(logits, targets, pad_id, "accuracy targets")
    predictions = dropdims(argmax(logits; dims = 1); dims = 1)
    predictions = getindex.(predictions, 1)
    valid = targets .!= pad_id
    count(valid) > 0 || throw(ArgumentError("targets contain only padding"))
    return sum((predictions .== targets) .& valid) / count(valid)
end

"""
    token_f1(logits, targets; pad_id) -> NamedTuple

Padding-aware micro token precision / recall / F1.  True positives are
non-pad positions where `argmax` matches the target; precision denominates
non-pad predictions at non-pad target positions, recall denominates non-pad
targets.  Positions under target padding are ignored, as in
[`token_accuracy`](@ref), so the result does not depend on batch padding.
"""
function token_f1(logits, targets; pad_id::Integer)
    targets = _sequence_targets(logits, targets, pad_id, "f1 targets")
    predictions = dropdims(argmax(logits; dims = 1); dims = 1)
    predictions = getindex.(predictions, 1)
    target_valid = targets .!= pad_id
    # Predictions under target padding were never trained by the masked loss;
    # counting them as false positives made precision depend on padding length.
    pred_valid = (predictions .!= pad_id) .& target_valid
    tp = sum((predictions .== targets) .& target_valid)
    n_pred = count(pred_valid)
    n_tgt = count(target_valid)
    n_tgt > 0 || throw(ArgumentError("targets contain only padding"))
    n_pred > 0 || throw(ArgumentError("predictions contain only padding"))
    precision = tp / n_pred
    recall = tp / n_tgt
    f1 = (precision + recall) > 0 ? 2 * precision * recall / (precision + recall) : 0.0
    return (; precision, recall, f1)
end

"""
    sequence_exact_match(logits, targets; pad_id) -> Real

Fraction of batch sequences whose every non-pad token matches `argmax` of the
logits (stricter than [`token_accuracy`](@ref)).
"""
function sequence_exact_match(logits, targets; pad_id::Integer)
    targets = _sequence_targets(logits, targets, pad_id, "exact-match targets")
    predictions = dropdims(argmax(logits; dims = 1); dims = 1)
    predictions = getindex.(predictions, 1)
    B = size(targets, 2)
    hits = 0
    @inbounds for b = 1:B
        ok = true
        has_token = false
        for t = 1:size(targets, 1)
            targets[t, b] == pad_id && continue
            has_token = true
            if predictions[t, b] != targets[t, b]
                ok = false
                break
            end
        end
        has_token || throw(ArgumentError("sequence $b contains only padding"))
        hits += Int(ok)
    end
    return hits / B
end

"""
`exp(sequence_crossentropy(...))` — padding-aware perplexity on the same
token set as the training loss.
"""
function sequence_perplexity(logits, targets; pad_id::Integer, label_smoothing::Real = 0.0)
    return exp(
        sequence_crossentropy(
            logits,
            targets;
            pad_id = pad_id,
            label_smoothing = label_smoothing,
        ),
    )
end

"""Total number of scalar parameters in a Flux model (via `Flux.trainables`)."""
function parameter_count(model)
    return sum(length, Flux.trainables(model); init = 0)
end

function train_step!(
    model::Seq2SeqTransformer,
    optimizer_state,
    src,
    targets;
    label_smoothing::Real = 0.0,
)
    Flux.trainmode!(model)
    loss, gradients = Flux.withgradient(model) do current_model
        supervised_loss(current_model, src, targets; label_smoothing = label_smoothing)
    end
    isfinite(loss) || throw(ErrorException("training produced a non-finite loss"))
    all(g -> all(isfinite, g), Flux.trainables(gradients[1])) ||
        throw(ErrorException("training produced a non-finite gradient"))
    Flux.update!(optimizer_state, model, gradients[1])
    return loss
end

function _next_token_logits(model::Seq2SeqTransformer, generated, memory, source_mask)
    decoded = model.decoder(
        generated,
        memory;
        self_mask = _target_mask(model, generated),
        memory_mask = source_mask,
    )
    # Only the last position predicts the next token; projecting every position
    # costs vocab × d_model × length work per generated token.
    return model.output_projection(decoded[:, end, 1])
end

include("decode_cache.jl")

function _generation_options(model; max_new_tokens::Int=64, temperature::Real=0.0,
                             top_k::Integer=0, top_p::Real=1.0, min_p::Real=0.0,
                             repetition_penalty::Real=1.0, frequency_penalty::Real=0.0,
                             presence_penalty::Real=0.0)
    limit = size(model.decoder.embedding.position.table, 2)
    1 <= max_new_tokens <= limit ||
        throw(ArgumentError("max_new_tokens must be in 1:decoder max_len"))
    temperature >= 0 || throw(ArgumentError("temperature must be nonnegative"))
    top_k >= 0 || throw(ArgumentError("top_k must be nonnegative"))
    0 < top_p <= 1 || throw(ArgumentError("top_p must be in (0, 1]"))
    0 <= min_p <= 1 || throw(ArgumentError("min_p must be in [0, 1]"))
    penalty, freq, presence = Float32.((repetition_penalty, frequency_penalty, presence_penalty))
    isfinite(penalty) && penalty > 0 ||
        throw(ArgumentError("repetition_penalty must be finite and positive in Float32"))
    isfinite(freq) && isfinite(presence) ||
        throw(ArgumentError("frequency and presence penalties must be finite in Float32"))
    return (; max_new_tokens, temperature, top_k=Int(top_k), top_p=Float32(top_p),
            min_p=Float32(min_p), penalty, freq, presence)
end

# Share filtering and sampling between singleton, batched and reference paths.
function _choose_token!(scores, model, history, options, rng)
    scores[model.tgt_pad_id] = -Inf
    scores[model.bos_id] = -Inf
    options.penalty == 1 || _apply_repetition_penalty!(scores, history, options.penalty)
    iszero(options.freq) || _apply_frequency_penalty!(scores, history, options.freq)
    iszero(options.presence) || _apply_presence_penalty!(scores, history, options.presence)
    if options.temperature == 0 || !isfinite(options.temperature)
        index = argmax(scores)
        scores[index] > -Inf || throw(ArgumentError("no eligible target token"))
        return index
    end
    return _sample_logits(scores; temperature=options.temperature, rng, top_k=options.top_k,
                          top_p=options.top_p, min_p=options.min_p)
end

"""
    greedy_decode(model, src; max_new_tokens=64, temperature=0, rng=default_rng(),
                  top_k=0, top_p=1, min_p=0, repetition_penalty=1,
                  frequency_penalty=0, presence_penalty=0, use_cache=true)

Decode one source. The result includes BOS and, if generated, EOS. The model
switches to test mode. Call `Flux.trainmode!` before further training.
The built-in decoder uses a KV cache by default. Set `use_cache=false` for
full-prefix decoding. Use [`greedy_decode_batch`](@ref) for multiple sources.
"""
function greedy_decode(model::Seq2SeqTransformer, src; rng::AbstractRNG=default_rng(),
                       use_cache::Bool=model.decoder isa TransformerDecoder, kwargs...)
    src = _token_matrix(src, "greedy-decode source")
    size(src, 2) == 1 || throw(ArgumentError("greedy_decode supports batch size one"))
    options = _generation_options(model; kwargs...)
    state = _decode_state(model, src, options.max_new_tokens, use_cache)
    generated = eltype(src)[model.bos_id]
    sizehint!(generated, options.max_new_tokens + 1)
    for _ in 1:options.max_new_tokens
        scores = Array(_decode_scores!(state, model, 1, generated))
        token = _choose_token!(scores, model, generated, options, rng)
        push!(generated, token)
        token == model.eos_id && break
    end
    return generated
end

"""
    greedy_decode_batch(model, src; rng=default_rng(), use_cache=true, kwargs...)

Encode a `(source_length, batch)` matrix once and generate one vector per
column in input order. Each vector includes BOS and stops at its own EOS or
the token limit. Finished columns are removed from subsequent decoder passes.

Options match [`greedy_decode`](@ref). A single RNG draws in step-major order
over active columns. Supply a vector of independent RNGs, one per input, for
sampling streams that do not depend on when other columns finish.
"""
function greedy_decode_batch(model::Seq2SeqTransformer, src;
                             rng=default_rng(), use_cache::Bool=model.decoder isa TransformerDecoder,
                             kwargs...)
    src = _token_matrix(src, "batched source")
    batch = size(src, 2)
    if !(rng isa AbstractRNG)
        rng isa AbstractVector && length(rng) == batch && all(r -> r isa AbstractRNG, rng) ||
            throw(ArgumentError("rng must be an RNG or one RNG per source"))
        Base.require_one_based_indexing(rng)
    end
    options = _generation_options(model; kwargs...)
    limit = options.max_new_tokens
    state = use_cache ? init_decode_cache(model, src; max_len=limit) :
                        _decode_state(model, src, limit, false)
    # Histories stay in original column order. Only the projection buffers
    # and the live-to-original index map shrink on EOS.
    history = Matrix{Int}(undef, limit + 1, batch)
    history[1, :] .= model.bos_id
    lengths = fill(limit + 1, batch)
    active = collect(1:batch)
    for step in 1:limit
        scores = Array(_batch_scores!(state, model, @view history[1:step, active]))
        size(scores) == (model.tgt_vocab_size, length(active)) ||
            throw(DimensionMismatch("decoder must return one score column per live source"))
        for (slot, column) in enumerate(active)
            stream = rng isa AbstractRNG ? rng : rng[column]
            token = _choose_token!(@view(scores[:, slot]), model, @view(history[1:step, column]),
                                   options, stream)
            history[step+1, column] = token
            token == model.eos_id && (lengths[column] = step+1)
        end
        step == limit && break
        keep = findall(col -> lengths[col] > step+1, active)
        isempty(keep) && break
        if length(keep) < length(active)
            state = _retain_columns!(state, keep)
            active = active[keep]
        end
    end
    return [history[1:lengths[i], i] for i in 1:batch]
end

"""
HuggingFace-style repetition penalty: for each token already in `generated`,
shrink positive logits (`/penalty`) and amplify negative logits (`*penalty`).
"""
function _apply_repetition_penalty!(scores::AbstractVector, generated, penalty::Float32)
    penalty == 1 && return scores
    seen = Set{Int}(Int(t) for t in vec(generated))
    @inbounds for token in seen
        1 <= token <= length(scores) || continue
        s = scores[token]
        scores[token] = s > 0 ? s / penalty : s * penalty
    end
    return scores
end

"""
OpenAI/HF-style frequency penalty: subtract `penalty * count(token)` from each
logit for tokens already present in `generated` (count includes multiples).
"""
function _apply_frequency_penalty!(scores::AbstractVector, generated, penalty::Float32)
    penalty == 0 && return scores
    counts = Dict{Int,Int}()
    @inbounds for t in vec(generated)
        tok = Int(t)
        counts[tok] = get(counts, tok, 0) + 1
    end
    @inbounds for (token, c) in counts
        1 <= token <= length(scores) || continue
        scores[token] -= penalty * Float32(c)
    end
    return scores
end

"""
OpenAI/HF-style presence penalty: subtract `penalty` once from each logit for
tokens that appear at least once in `generated` (count-independent).
"""
function _apply_presence_penalty!(scores::AbstractVector, generated, penalty::Float32)
    penalty == 0 && return scores
    seen = Set{Int}(Int(t) for t in vec(generated))
    @inbounds for token in seen
        1 <= token <= length(scores) || continue
        scores[token] -= penalty
    end
    return scores
end

"""
Sample one token index from logits with temperature, optional top-k, nucleus
(top-p), and min-p filtering.  Filters apply in order: temperature → top-k →
top-p → min-p → categorical draw.

`min_p` (Nguyen et al. 2024-style) drops tokens with probability below
`min_p * max(p)` after the temperature / nucleus stages, then renormalizes.
`min_p = 0` disables the filter.
"""
function _sample_logits(
    scores::AbstractVector;
    temperature::Real,
    rng::AbstractRNG = default_rng(),
    top_k::Int,
    top_p::Float32 = 1.0f0,
    min_p::Float32 = 0.0f0,
)
    # Shift before temperature scaling. Scaling large finite logits first can
    # turn distinct scores into +Inf and silently flatten their distribution.
    logits = Float64.(scores)
    peak = maximum(logits)
    if peak == Inf
        # Preserve softmax's limiting distribution over tied positive infinities.
        logits = ifelse.(logits .== Inf, 0.0, -Inf)
    else
        isfinite(peak) || throw(ArgumentError("sampling requires an eligible non-NaN logit"))
        logits = (logits .- peak) ./ temperature
    end
    if top_k > 0 && top_k < length(logits)
        keep = partialsortperm(logits, 1:top_k; rev = true)
        mask = fill(true, length(logits))
        mask[keep] .= false
        logits[mask] .= -Inf32
    end
    probs = softmax(logits)
    if top_p < 1
        order = sortperm(probs; rev = true)
        cumulative = cumsum(probs[order])
        keep_count = max(1, something(findfirst(>=(top_p), cumulative), length(order)))
        keep = order[1:keep_count]
        filtered = zeros(eltype(probs), length(probs))
        @inbounds for i in keep
            filtered[i] = probs[i]
        end
        total = sum(filtered)
        total > 0 || return argmax(scores)
        probs = filtered ./ total
    end
    if min_p > 0
        thresh = min_p * maximum(probs)
        filtered = ifelse.(probs .>= thresh, probs, zero(eltype(probs)))
        # Always keep the mode so the distribution cannot collapse to empty.
        filtered[argmax(probs)] = probs[argmax(probs)]
        total = sum(filtered)
        total > 0 || return argmax(scores)
        probs = filtered ./ total
    end
    u = rand(rng, Float32)
    cdf = zero(eltype(probs))
    last_positive = firstindex(probs)
    @inbounds for i in eachindex(probs)
        probs[i] > 0 && (last_positive = i)
        cdf += probs[i]
        cdf > u && return i
    end
    return last_positive
end
function _length_penalty(length_without_bos::Int, alpha::Real)
    return ((5 + length_without_bos) / 6)^alpha
end

include("beam_decode.jl")

end # module
