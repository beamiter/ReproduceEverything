"""
    init_decode_cache(model, src; max_len=size(model.decoder.embedding.position.table, 2))

Encode a source vector or a (length, batch) matrix and prepare a private cache. This switches
the model to test mode. Keep its parameters and mode unchanged while using the
cache. Start a new cache after training or for a different source.

Each decoder layer projects the source once. Target keys and values occupy
preallocated arrays of length `max_len`. Use `copy(cache)` to fork a prefix
or `reset_decode_cache!(cache)` to restart with the same source.
"""
function init_decode_cache(model::Seq2SeqTransformer, src;
                           max_len::Int=size(model.decoder.embedding.position.table, 2))
    model.decoder isa TransformerDecoder ||
        throw(ArgumentError("incremental decoding requires a TransformerDecoder"))
    src = _token_matrix(src, "incremental source")
    batch = size(src, 2)
    1 <= max_len <= size(model.decoder.embedding.position.table, 2) ||
        throw(ArgumentError("cache capacity must be in 1:decoder max_len"))
    Flux.testmode!(model)
    source_mask = _source_mask(model, src)
    memory = model.encoder(src; mask=source_mask)
    layers = map(model.decoder.layers) do layer
        cross = layer.cross_attention
        key = _split_heads(cross.key_projection(memory), cross.n_heads, cross.head_dim)
        value = _split_heads(cross.value_projection(memory), cross.n_heads, cross.head_dim)
        attn = layer.self_attention
        dims = (attn.head_dim, max_len, attn.n_heads * batch)
        (; key, value, self_key=similar(key, dims), self_value=similar(value, dims))
    end
    return DecodeCache(model, layers, source_mask, similar(src, Bool, max_len, 1, batch),
                       similar(src, Int, 1, batch), 0)
end

# Inference state belongs to the decode call, never to a Flux layer or checkpoint.
mutable struct DecodeCache{M,L,S,P,T}
    model::M
    layers::L
    source_mask::S
    padding::P
    token::T
    position::Int
end

"""Restart the target sequence while keeping the same source projections."""
function reset_decode_cache!(cache::DecodeCache)
    cache.position = 0
    return cache
end

# Only the live prefix can be read. Cross-attention projections and the source
# mask are shared, while every branch owns its mutable target storage.
function _copy_prefix!(dest::DecodeCache, src::DecodeCache)
    n = src.position
    for (out, input) in zip(dest.layers, src.layers)
        @views copyto!(out.self_key[:, 1:n, :], input.self_key[:, 1:n, :])
        @views copyto!(out.self_value[:, 1:n, :], input.self_value[:, 1:n, :])
    end
    @views copyto!(dest.padding[1:n, :, :], src.padding[1:n, :, :])
    dest.position = n
    return dest
end

function Base.copy(cache::DecodeCache)
    layers = map(cache.layers) do l
        (; key=l.key, value=l.value, self_key=similar(l.self_key), self_value=similar(l.self_value))
    end
    branch = DecodeCache(cache.model, layers, cache.source_mask, similar(cache.padding),
                         similar(cache.token), 0)
    return _copy_prefix!(branch, cache)
end

"""
    decode_step!(cache, token)
    decode_step!(cache, tokens::AbstractVector)
    decode_step!(cache, tokens::AbstractMatrix)

Consume one target token or a nonempty chunk (usually BOS first). Return raw
next-token logits after the last supplied token, on the model's device.
The caller chooses the next token and when to stop. Padding keys are blocked
exactly as in teacher forcing. A chunk is processed in one decoder pass.
For multiple sources pass a matrix with one column per source and a shared
number of new positions. A matrix returns (vocabulary, batch) scores, even
for one source. Scalar and vector inputs are for one source and return a vector.
"""
function decode_step!(cache::DecodeCache, token::Integer)
    size(cache.token, 2) == 1 || throw(DimensionMismatch("use a target matrix for multiple sources"))
    1 <= token <= cache.model.tgt_vocab_size || throw(ArgumentError("target token outside vocabulary"))
    cache.position < size(cache.padding, 1) || throw(ArgumentError("decoder cache is full"))
    cache.token .= token
    return _advance_cache!(cache, cache.token)
end

function decode_step!(cache::DecodeCache, tokens::AbstractVector{<:Integer})
    size(cache.token, 2) == 1 || throw(DimensionMismatch("use a target matrix for multiple sources"))
    return vec(decode_step!(cache, reshape(tokens, :, 1)))
end

function decode_step!(cache::DecodeCache, tokens::AbstractMatrix{<:Integer})
    n, batch = size(tokens)
    batch == size(cache.token, 2) || throw(DimensionMismatch("target and source batch sizes must match"))
    n > 0 || throw(ArgumentError("target chunk cannot be empty"))
    n <= size(cache.padding, 1) - cache.position || throw(ArgumentError("target chunk exceeds capacity"))
    vocab = cache.model.tgt_vocab_size
    all(t -> 1 <= t <= vocab, tokens) || throw(ArgumentError("target token outside vocabulary"))
    input = n == 1 ? cache.token : similar(cache.token, n, batch)
    copyto!(input, tokens)
    return reshape(_advance_cache!(cache, input), :, batch)
end

function _advance_cache!(cache, input)
    model = cache.model
    n, batch = size(input)
    stop = cache.position + n
    positions = (cache.position + 1):stop
    @views cache.padding[positions, 1, :] .= input .== model.tgt_pad_id
    mask = @view cache.padding[1:stop, :, :]
    if n > 1
        # Earlier chunks are visible to all new queries. Within this chunk,
        # each query can only see its own position and those before it.
        future = reshape(Base.OneTo(stop), stop, 1, 1) .> reshape(positions, 1, n, 1)
        mask = mask .| Flux.get_device(input)(future)
    end
    x = model.decoder.embedding(input; offset=cache.position)
    for (layer, kv) in zip(model.decoder.layers, cache.layers)
        attn = layer.self_attention
        norm = layer.self_attention_norm(x)
        @views kv.self_key[:, positions, :] .= _split_heads(
            attn.key_projection(norm), attn.n_heads, attn.head_dim)
        @views kv.self_value[:, positions, :] .= _split_heads(
            attn.value_projection(norm), attn.n_heads, attn.head_dim)
        # The unused tail may contain a discarded beam. Never attend to it.
        keys = @view kv.self_key[:, 1:stop, :]
        values = @view kv.self_value[:, 1:stop, :]
        update = _attend_projected(attn, norm, batched_transpose(keys), values, mask)
        x = x + layer.residual_dropout(update)
        update = _attend_projected(layer.cross_attention, layer.cross_attention_norm(x),
                                   batched_transpose(kv.key), kv.value, cache.source_mask)
        x = x + layer.residual_dropout(update)
        x = x + layer.residual_dropout(layer.feed_forward(layer.feed_forward_norm(x)))
    end
    last_hidden = @view x[:, end:end, :]
    normalized = model.decoder.final_norm(last_hidden)
    logits = model.output_projection(batch == 1 ? vec(normalized) : reshape(normalized, :, batch))
    cache.position = stop
    return logits
end

# The full-prefix path stays available for custom decoders and comparisons.
function _decode_state(model, src, capacity, use_cache)
    if use_cache
        return [init_decode_cache(model, src; max_len=capacity)]
    end
    Flux.testmode!(model)
    source_mask = _source_mask(model, src)
    memory = model.encoder(src; mask=source_mask)
    return (; memory, source_mask, device=Flux.get_device(src))
end

_decode_scores!(pool::Vector{<:DecodeCache}, model, slot, tokens) =
    decode_step!(pool[slot], last(tokens))
_decode_scores!(state::NamedTuple, model, slot, tokens) =
    _next_token_logits(model, reshape(state.device(tokens), :, 1), state.memory, state.source_mask)

# Slots name each surviving child's parent. The first child keeps the original
# state. Additional children reuse storage from dropped beams, or grow the
# pool if the number of live hypotheses has increased. Finished beams use 0.
function _fork_beams!(pool::Vector{<:DecodeCache}, slots)
    first_child = zeros(Int, length(pool))
    for (i, slot) in enumerate(slots)
        slot == 0 && continue
        first_child[slot] == 0 && (first_child[slot] = i)
    end
    free = findall(iszero, first_child)
    for (i, slot) in enumerate(slots)
        (slot == 0 || first_child[slot] == i) && continue
        if isempty(free)
            push!(pool, copy(pool[slot]))
            slots[i] = length(pool)
        else
            slots[i] = pop!(free)
            _copy_prefix!(pool[slots[i]], pool[slot])
        end
    end
    return slots
end
_fork_beams!(::NamedTuple, slots) = slots

function _batch_scores!(cache::DecodeCache, model, history)
    # These tokens were selected from the target vocabulary on the host.
    # Only transfer the current row, regardless of the prefix length.
    copyto!(cache.token, history[end:end, :])
    return reshape(_advance_cache!(cache, cache.token), :, size(history, 2))
end

function _batch_scores!(state::NamedTuple, model, history)
    target = state.device(Matrix(history))
    decoded = model.decoder(target, state.memory; self_mask=_target_mask(model, target),
                            memory_mask=state.source_mask)
    return model.output_projection(decoded[:, end, :])
end

# The batch loop owns this state exclusively. Its keep list is strictly
# increasing, so moving whole head groups to the left never overwrites a
# later source. Only the live prefix of the preallocated target is copied.
function _pack_heads!(data, heads, keep, live=size(data, 2))
    for (to, from) in enumerate(keep)
        from == to && continue
        dest = (to-1)*heads+1:to*heads
        src = (from-1)*heads+1:from*heads
        @views copyto!(data[:, 1:live, dest], data[:, 1:live, src])
    end
    return @view data[:, :, 1:length(keep)*heads]
end

function _retain_columns!(cache::DecodeCache, keep)
    batch = size(cache.token, 2)
    layers = map(cache.layers) do layer
        heads = size(layer.key, 3) ÷ batch
        key = _pack_heads!(layer.key, heads, keep)
        value = _pack_heads!(layer.value, heads, keep)
        self_key = _pack_heads!(layer.self_key, heads, keep, cache.position)
        self_value = _pack_heads!(layer.self_value, heads, keep, cache.position)
        (; key, value, self_key, self_value)
    end
    src = _pack_heads!(cache.source_mask, 1, keep)
    pad = _pack_heads!(cache.padding, 1, keep)
    return DecodeCache(cache.model, layers, src, pad, similar(cache.token, 1, length(keep)), cache.position)
end

function _retain_columns!(state::NamedTuple, keep)
    return (; memory=state.memory[:, :, keep], source_mask=state.source_mask[:, :, keep],
            device=state.device)
end
