module JuliaFunTransformers

using Flux
using NNlib: batched_mul, gelu, logsoftmax, softmax

export TransformerConfig,
    MultiHeadAttentionBlock,
    TransformerEncoder,
    TransformerDecoder,
    Seq2SeqTransformer,
    TransformerClassifier,
    causal_mask,
    key_padding_mask,
    combine_masks,
    teacher_forcing_inputs,
    sequence_crossentropy,
    supervised_loss,
    token_accuracy,
    token_f1,
    sequence_exact_match,
    sequence_perplexity,
    parameter_count,
    train_step!,
    greedy_decode,
    beam_search_decode

"""
Configuration shared by the encoder and decoder.

The implementation uses pre-layer normalization, GELU feed-forward blocks,
sinusoidal positions, and independent attention/residual dropout.
"""
struct TransformerConfig
    d_model::Int
    n_heads::Int
    n_layers::Int
    d_ff::Int
    max_len::Int
    dropout::Float32
    attention_dropout::Float32

    function TransformerConfig(
        d_model::Int,
        n_heads::Int,
        n_layers::Int,
        d_ff::Int,
        max_len::Int,
        dropout::Real,
        attention_dropout::Real,
    )
        d_model > 0 || throw(ArgumentError("d_model must be positive"))
        n_heads > 0 || throw(ArgumentError("n_heads must be positive"))
        d_model % n_heads == 0 ||
            throw(ArgumentError("d_model ($d_model) must be divisible by n_heads ($n_heads)"))
        n_layers > 0 || throw(ArgumentError("n_layers must be positive"))
        d_ff > 0 || throw(ArgumentError("d_ff must be positive"))
        max_len > 0 || throw(ArgumentError("max_len must be positive"))
        0 <= dropout < 1 || throw(ArgumentError("dropout must be in [0, 1)"))
        0 <= attention_dropout < 1 || throw(ArgumentError("attention_dropout must be in [0, 1)"))
        new(d_model, n_heads, n_layers, d_ff, max_len, Float32(dropout), Float32(attention_dropout))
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
)
    return TransformerConfig(d_model, n_heads, n_layers, d_ff, max_len, dropout, attention_dropout)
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
    return TokenEmbedding(
        Flux.Embedding(vocab_size, config.d_model),
        SinusoidalPositionEncoding(config.d_model, config.max_len),
        Flux.Dropout(config.dropout),
        sqrt(Float32(config.d_model)),
    )
end

Flux.@layer TokenEmbedding

function (embedding::TokenEmbedding)(tokens)
    ndims(tokens) == 2 || throw(DimensionMismatch("tokens must have shape (sequence, batch)"))
    x = embedding.token(tokens) .* embedding.scale
    return embedding.dropout(embedding.position(x))
end

function _token_matrix(tokens, label::AbstractString)
    if ndims(tokens) == 1
        return reshape(tokens, :, 1)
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

struct MultiHeadAttentionBlock{Q,K,V,O,D}
    query_projection::Q
    key_projection::K
    value_projection::V
    output_projection::O
    attention_dropout::D
    n_heads::Int
    head_dim::Int
end

function MultiHeadAttentionBlock(d_model::Int, n_heads::Int; attention_dropout::Real = 0.0)
    d_model > 0 || throw(ArgumentError("d_model must be positive"))
    n_heads > 0 || throw(ArgumentError("n_heads must be positive"))
    d_model % n_heads == 0 ||
        throw(ArgumentError("d_model ($d_model) must be divisible by n_heads ($n_heads)"))
    0 <= attention_dropout < 1 || throw(ArgumentError("attention_dropout must be in [0, 1)"))
    return MultiHeadAttentionBlock(
        Flux.Dense(d_model, d_model),
        Flux.Dense(d_model, d_model),
        Flux.Dense(d_model, d_model),
        Flux.Dense(d_model, d_model),
        Flux.Dropout(attention_dropout),
        n_heads,
        d_model ÷ n_heads,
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

function _apply_attention_mask(scores, mask, n_heads::Int, batch_size::Int)
    mask === nothing && return scores
    shaped = _mask_for_scores(mask, size(scores, 1), size(scores, 2), n_heads, batch_size)
    if eltype(shaped) <: Bool
        return ifelse.(shaped, -floatmax(eltype(scores)), scores)
    end
    return scores .+ shaped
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

    batch_size = size(query, 3)
    query_length = size(query, 2)
    key_length = size(key, 2)

    q = _split_heads(attention.query_projection(query), attention.n_heads, attention.head_dim)
    k = _split_heads(attention.key_projection(key), attention.n_heads, attention.head_dim)
    v = _split_heads(attention.value_projection(value), attention.n_heads, attention.head_dim)

    scale = sqrt(convert(eltype(q), attention.head_dim))
    scores = batched_mul(permutedims(k, (2, 1, 3)), q) ./ scale
    scores = reshape(scores, key_length, query_length, attention.n_heads, batch_size)
    scores = _apply_attention_mask(scores, mask, attention.n_heads, batch_size)
    weights = attention.attention_dropout(softmax(scores; dims = 1))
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

function EncoderLayer(config::TransformerConfig)
    return EncoderLayer(
        MultiHeadAttentionBlock(
            config.d_model,
            config.n_heads;
            attention_dropout = config.attention_dropout,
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

function DecoderLayer(config::TransformerConfig)
    attention() = MultiHeadAttentionBlock(
        config.d_model,
        config.n_heads;
        attention_dropout = config.attention_dropout,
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
    return TransformerEncoder(
        TokenEmbedding(vocab_size, config),
        [EncoderLayer(config) for _ = 1:config.n_layers],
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
    return TransformerDecoder(
        TokenEmbedding(vocab_size, config),
        [DecoderLayer(config) for _ = 1:config.n_layers],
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

function (model::Seq2SeqTransformer)(src, target_input)
    src = _token_matrix(src, "source tokens")
    target_input = _token_matrix(target_input, "target-input tokens")
    size(src, 2) == size(target_input, 2) ||
        throw(DimensionMismatch("source and target batch sizes must match"))

    source_mask = _source_mask(model, src)
    memory = model.encoder(src; mask = source_mask)
    decoded = model.decoder(
        target_input,
        memory;
        self_mask = _target_mask(model, target_input),
        memory_mask = source_mask,
    )
    return model.output_projection(decoded)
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

"""
Padding-aware token cross entropy for logits shaped `(vocab, sequence, batch)`.
"""
function sequence_crossentropy(logits, targets; pad_id::Integer, label_smoothing::Real = 0.0)
    ndims(logits) == 3 ||
        throw(DimensionMismatch("logits must have shape (vocabulary, sequence, batch)"))
    targets = _token_matrix(targets, "loss targets")
    size(logits, 2) == size(targets, 1) ||
        throw(DimensionMismatch("logit and target sequence lengths must match"))
    size(logits, 3) == size(targets, 2) ||
        throw(DimensionMismatch("logit and target batch sizes must match"))
    1 <= pad_id <= size(logits, 1) || throw(ArgumentError("pad_id must be in the logit vocabulary"))
    0 <= label_smoothing < 1 || throw(ArgumentError("label_smoothing must be in [0, 1)"))

    flat_targets = vec(targets)
    valid = flat_targets .!= pad_id
    valid_count = count(valid)
    valid_count > 0 || throw(ArgumentError("targets contain only padding"))

    log_probabilities = logsoftmax(reshape(logits, size(logits, 1), :); dims = 1)
    indices = CartesianIndex.(flat_targets, Base.OneTo(length(flat_targets)))
    negative_log_likelihood = .-log_probabilities[indices]

    smoothing = convert(eltype(logits), label_smoothing)
    losses = if iszero(label_smoothing)
        negative_log_likelihood
    else
        uniform_loss = vec(-sum(log_probabilities; dims = 1) ./ size(logits, 1))
        (one(smoothing) - smoothing) .* negative_log_likelihood .+ smoothing .* uniform_loss
    end
    return sum(losses .* valid) / valid_count
end

function supervised_loss(model::Seq2SeqTransformer, src, targets; label_smoothing::Real = 0.0)
    targets = _token_matrix(targets, "supervised targets")
    inputs = teacher_forcing_inputs(targets, model.bos_id)
    logits = model(src, inputs)
    return sequence_crossentropy(
        logits,
        targets;
        pad_id = model.tgt_pad_id,
        label_smoothing = label_smoothing,
    )
end

function token_accuracy(logits, targets; pad_id::Integer)
    targets = _token_matrix(targets, "accuracy targets")
    size(logits, 2) == size(targets, 1) ||
        throw(DimensionMismatch("logit and target sequence lengths must match"))
    size(logits, 3) == size(targets, 2) ||
        throw(DimensionMismatch("logit and target batch sizes must match"))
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
    targets = _token_matrix(targets, "f1 targets")
    size(logits, 2) == size(targets, 1) ||
        throw(DimensionMismatch("logit and target sequence lengths must match"))
    size(logits, 3) == size(targets, 2) ||
        throw(DimensionMismatch("logit and target batch sizes must match"))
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
    targets = _token_matrix(targets, "exact-match targets")
    size(logits, 2) == size(targets, 1) ||
        throw(DimensionMismatch("logit and target sequence lengths must match"))
    size(logits, 3) == size(targets, 2) ||
        throw(DimensionMismatch("logit and target batch sizes must match"))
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

function _append_token(tokens, token::Integer)
    row = similar(tokens, eltype(tokens), 1, 1)
    row .= token
    return vcat(tokens, row)
end

"""
Greedy autoregressive decoding for one source sample.

The returned vector includes BOS and, if generated, EOS. Calling this function
switches the model to test mode; call `Flux.trainmode!` before further training.
"""
function greedy_decode(
    model::Seq2SeqTransformer,
    src;
    max_new_tokens::Int = 64,
    temperature::Real = 0.0,
    top_k::Integer = 0,
    top_p::Real = 1.0,
    min_p::Real = 0.0,
    repetition_penalty::Real = 1.0,
    frequency_penalty::Real = 0.0,
    presence_penalty::Real = 0.0,
)
    max_new_tokens > 0 || throw(ArgumentError("max_new_tokens must be positive"))
    temperature >= 0 || throw(ArgumentError("temperature must be nonnegative"))
    top_k = Int(top_k)
    top_k < 0 && throw(ArgumentError("top_k must be nonnegative"))
    (0 < top_p <= 1 && isfinite(top_p)) || throw(ArgumentError("top_p must be in (0, 1]"))
    (0 <= min_p <= 1 && isfinite(min_p)) || throw(ArgumentError("min_p must be in [0, 1]"))
    repetition_penalty > 0 && isfinite(repetition_penalty) ||
        throw(ArgumentError("repetition_penalty must be finite and positive"))
    isfinite(frequency_penalty) || throw(ArgumentError("frequency_penalty must be finite"))
    isfinite(presence_penalty) || throw(ArgumentError("presence_penalty must be finite"))
    src = _token_matrix(src, "greedy-decode source")
    size(src, 2) == 1 || throw(ArgumentError("greedy_decode supports batch size one"))
    # The decoder sees at most BOS plus max_new_tokens - 1 generated tokens, the
    # same length as a teacher-forced target of max_new_tokens tokens.
    max_new_tokens <= size(model.decoder.embedding.position.table, 2) ||
        throw(ArgumentError("requested generation exceeds the decoder max_len"))

    Flux.testmode!(model)
    source_mask = _source_mask(model, src)
    memory = model.encoder(src; mask = source_mask)
    generated = similar(src, eltype(src), 1, 1)
    generated .= model.bos_id
    penalty = Float32(repetition_penalty)
    freq_pen = Float32(frequency_penalty)
    pres_pen = Float32(presence_penalty)

    for _ = 1:max_new_tokens
        scores = Array(_next_token_logits(model, generated, memory, source_mask))
        scores[model.tgt_pad_id] = -Inf
        scores[model.bos_id] = -Inf
        if penalty != 1
            _apply_repetition_penalty!(scores, generated, penalty)
        end
        if freq_pen != 0
            _apply_frequency_penalty!(scores, generated, freq_pen)
        end
        if pres_pen != 0
            _apply_presence_penalty!(scores, generated, pres_pen)
        end
        next_token = if temperature == 0 || !isfinite(temperature)
            argmax(scores)
        else
            _sample_logits(
                scores;
                temperature = temperature,
                top_k = top_k,
                top_p = Float32(top_p),
                min_p = Float32(min_p),
            )
        end
        generated = _append_token(generated, next_token)
        next_token == model.eos_id && break
    end
    return vec(Array(generated))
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
    # Sample without depending on Random.jl RNG state being imported at call site.
    u = rand(Float32)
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

"""
Beam-search decoding for one source sample.

Returns `(tokens, score)` for the best length-normalized hypothesis among the
final beams and every finished hypothesis that was kept in the beam; `tokens`
includes BOS and possibly EOS.
"""
function beam_search_decode(
    model::Seq2SeqTransformer,
    src;
    beam_size::Int = 4,
    max_new_tokens::Int = 64,
    length_penalty::Real = 0.6,
)
    beam_size > 0 || throw(ArgumentError("beam_size must be positive"))
    max_new_tokens > 0 || throw(ArgumentError("max_new_tokens must be positive"))
    length_penalty >= 0 || throw(ArgumentError("length_penalty must be nonnegative"))
    src = _token_matrix(src, "beam-search source")
    size(src, 2) == 1 || throw(ArgumentError("beam_search_decode supports batch size one"))
    max_new_tokens <= size(model.decoder.embedding.position.table, 2) ||
        throw(ArgumentError("requested generation exceeds the decoder max_len"))

    Flux.testmode!(model)
    source_mask = _source_mask(model, src)
    memory = model.encoder(src; mask = source_mask)
    initial = similar(src, eltype(src), 1, 1)
    initial .= model.bos_id
    beams = [(tokens = initial, log_probability = 0.0f0, finished = false)]
    score(beam) = beam.log_probability / _length_penalty(size(beam.tokens, 1) - 1, length_penalty)
    # Finished hypotheses compete for beam slots, so live candidates can evict one
    # and then decay below it; keep the best finished hypothesis ever retained.
    best_finished = nothing

    for _ = 1:max_new_tokens
        candidates = typeof(beams)()
        for beam in beams
            if beam.finished
                push!(candidates, beam)
                continue
            end

            scores = Array(
                logsoftmax(_next_token_logits(model, beam.tokens, memory, source_mask); dims = 1),
            )
            scores[model.tgt_pad_id] = -Inf
            scores[model.bos_id] = -Inf
            candidate_count = min(beam_size, length(scores) - 2)
            for token in partialsortperm(scores, 1:candidate_count; rev = true)
                push!(
                    candidates,
                    (
                        tokens = _append_token(beam.tokens, token),
                        log_probability = beam.log_probability + scores[token],
                        finished = token == model.eos_id,
                    ),
                )
            end
        end

        keep = partialsortperm(
            eachindex(candidates),
            1:min(beam_size, length(candidates));
            by = index -> score(candidates[index]),
            rev = true,
        )
        beams = candidates[keep]
        for beam in beams
            beam.finished || continue
            if best_finished === nothing || score(beam) > score(best_finished)
                best_finished = beam
            end
        end
        all(beam -> beam.finished, beams) && break
    end

    best = beams[argmax(score.(beams))]
    if best_finished !== nothing && score(best_finished) > score(best)
        best = best_finished
    end
    return vec(Array(best.tokens)), score(best)
end

end # module
