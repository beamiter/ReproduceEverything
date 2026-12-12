# Each hypothesis has a source-local ranking but a global live decoder slot.
# Slot zero means that EOS was emitted. A finished prefix needs no more KV.
struct _Beam{T}
    tokens::Vector{T}
    # Long sequences may have a finite cumulative score outside Float32.
    logp::Float64
    slot::Int
end

_beam_score(b::_Beam, alpha) = b.logp / _length_penalty(length(b.tokens)-1, alpha)

function _check_beam_options(model, beam_size, max_new_tokens, length_penalty)
    beam_size > 0 || throw(ArgumentError("beam_size must be positive"))
    max_new_tokens > 0 || throw(ArgumentError("max_new_tokens must be positive"))
    isfinite(length_penalty) && length_penalty >= 0 ||
        throw(ArgumentError("length_penalty must be finite and nonnegative"))
    max_new_tokens <= size(model.decoder.embedding.position.table, 2) ||
        throw(ArgumentError("requested generation exceeds the decoder max_len"))
end

# Subtracting opposite finite Float32 logits can overflow before the
# Float64 cumulative score sees them. Widen only on that exceptional path.
function _beam_logprobs(logits)
    scores = Array(logsoftmax(logits; dims=1))
    if eltype(scores) <: Union{Float16,Float32} && any(==(-Inf), scores)
        raw = Array(logits)
        if any(i -> scores[i] == -Inf && isfinite(raw[i]), eachindex(scores))
            return logsoftmax(Float64.(raw); dims=1)
        end
    end
    return scores
end

# Log probabilities cannot increase along a path. Even giving a live beam
# the largest possible length penalty, its descendants cannot beat a strictly
# better finished result. Never stop on equality, to preserve tie ordering.
function _finished_dominates(beams, best, limit, alpha)
    best === nothing && return false
    threshold = _beam_score(best, alpha)
    penalty = _length_penalty(limit, alpha)
    return all(b -> iszero(b.slot) || b.logp / penalty < threshold, beams)
end

# For a small beam, keep just its best tokens in stable descending order.
# A full vocabulary-sized permutation per hypothesis dominates allocations
# on large output layers. Use partial sorting for wide beams.
function _beam_tokens(scores, count)
    if count > 16
        indices = partialsortperm(scores, 1:count; rev=true)
        return filter(i -> isfinite(scores[i]), indices)
    end
    selected = Int[]
    sizehint!(selected, count)
    for i in eachindex(scores)
        x = scores[i]
        isfinite(x) || continue
        if length(selected) < count
            push!(selected, i)
        elseif !isless(scores[last(selected)], x)
            continue
        end
        k = length(selected)
        while k > 1 && isless(scores[selected[k-1]], x)
            selected[k] = selected[k-1]
            k -= 1
        end
        selected[k] = i
    end
    return selected
end

# Share candidate order, filtering, length normalization and finished-beam
# retention between the serial reference and the packed batch. Scores are
# log probabilities over the original vocabulary before excluding PAD/BOS.
function _prune_beams(get_scores, model, beams, best_finished, width, alpha)
    candidates = Tuple{Int,Int,Float64}[]
    for (i, beam) in enumerate(beams)
        if iszero(beam.slot)
            push!(candidates, (i, 0, beam.logp))
            continue
        end
        scores = get_scores(beam)
        scores[model.tgt_pad_id] = -Inf
        scores[model.bos_id] = -Inf
        count = min(width, length(scores) - 2)
        for token in _beam_tokens(scores, count)
            push!(candidates, (i, token, beam.logp + scores[token]))
        end
    end
    if isempty(candidates)
        best_finished === nothing && throw(ArgumentError("no eligible target token"))
        return [best_finished], best_finished
    end

    function candidate_score(index)
        parent, token, logp = candidates[index]
        # BOS is never counted. Token 0 denotes an already finished beam.
        len = length(beams[parent].tokens) - iszero(token)
        return logp / _length_penalty(len, alpha)
    end
    keep = partialsortperm(eachindex(candidates), 1:min(width, length(candidates));
                           by=candidate_score, rev=true)
    survivors = typeof(beams)()
    for index in keep
        parent, token, logp = candidates[index]
        old = beams[parent]
        tokens = iszero(token) ? old.tokens : push!(copy(old.tokens), token)
        slot = token == model.eos_id ? 0 : old.slot
        beam = _Beam(tokens, logp, slot)
        push!(survivors, beam)
        if iszero(slot) && (best_finished === nothing ||
                            _beam_score(beam, alpha) > _beam_score(best_finished, alpha))
            best_finished = beam
        end
    end
    return survivors, best_finished
end

function _beam_result(beams, best_finished, alpha)
    best = beams[argmax([_beam_score(b, alpha) for b in beams])]
    if best_finished !== nothing && _beam_score(best_finished, alpha) > _beam_score(best, alpha)
        best = best_finished
    end
    return best.tokens, _beam_score(best, alpha)
end

"""
    beam_search_decode(model, src; beam_size=4, max_new_tokens=64, length_penalty=0.6)

Beam-search decoding for one source sample. Returns `(tokens, score)` for the
best length-normalized hypothesis among the final beams and every finished
hypothesis retained during search. Tokens include BOS and possibly EOS.
Set `use_cache=false` for full-prefix decoding. For several inputs, use
[`beam_search_decode_batch`](@ref).
"""
function beam_search_decode(model::Seq2SeqTransformer, src; beam_size::Int=4,
                            max_new_tokens::Int=64, length_penalty::Real=0.6,
                            use_cache::Bool=model.decoder isa TransformerDecoder)
    _check_beam_options(model, beam_size, max_new_tokens, length_penalty)
    src = _token_matrix(src, "beam-search source")
    size(src, 2) == 1 || throw(ArgumentError("beam_search_decode supports batch size one"))
    state = _decode_state(model, src, max_new_tokens, use_cache)
    beams = [_Beam(eltype(src)[model.bos_id], 0.0, 1)]
    best_finished = nothing
    for step in 1:max_new_tokens
        beams, best_finished = _prune_beams(model, beams, best_finished, beam_size, length_penalty) do b
            logits = _decode_scores!(state, model, b.slot, b.tokens)
            _beam_logprobs(logits)
        end
        step == max_new_tokens && break
        _finished_dominates(beams, best_finished, max_new_tokens, length_penalty) && break
        slots = [b.slot for b in beams]
        _fork_beams!(state, slots)
        for (i, b) in enumerate(beams)
            beams[i] = _Beam(b.tokens, b.logp, slots[i])
        end
    end
    return _beam_result(beams, best_finished, length_penalty)
end

# Alternate two target buffers so source slots remain readable when siblings
# duplicate a parent or two children swap slots. Grow only as live width grows.
function _beam_buffer(cache, width)
    batch = size(cache.token, 2)
    layers = map(cache.layers) do layer
        k = layer.self_key
        dims = (size(k, 1), size(k, 2), (size(k, 3) ÷ batch) * width)
        (self_key=similar(k, dims), self_value=similar(layer.self_value, dims))
    end
    return (; layers, padding=similar(cache.padding, size(cache.padding, 1), 1, width))
end

function _gather_prefix!(out, input, heads, parents, n)
    for (to, from) in enumerate(parents)
        dest = (to-1)*heads+1:to*heads
        src = (from-1)*heads+1:from*heads
        @views copyto!(out[:, 1:n, dest], input[:, 1:n, src])
    end
    return @view out[:, :, 1:length(parents)*heads]
end

# Source columns are grouped by original input. Their projected keys and
# values stay in place when only the ranking within a source changes.
function _gather_beams(cache::DecodeCache, spare, parents, same_sources)
    width = length(parents)
    batch = size(cache.token, 2)
    if width == batch && parents == Base.OneTo(batch)
        return cache, spare
    end
    if spare === nothing || size(spare.padding, 3) < width
        spare = _beam_buffer(cache, width)
    end
    layers = map(cache.layers, spare.layers) do current, dest
        heads = size(current.self_key, 3) ÷ batch
        k = _gather_prefix!(dest.self_key, current.self_key, heads, parents, cache.position)
        v = _gather_prefix!(dest.self_value, current.self_value, heads, parents, cache.position)
        if same_sources
            key, value = current.key, current.value
        else
            cross_heads = size(current.key, 3) ÷ batch
            dims = (size(current.key, 1), size(current.key, 2), cross_heads * width)
            key = _gather_prefix!(similar(current.key, dims), current.key, cross_heads,
                                  parents, size(current.key, 2))
            value = _gather_prefix!(similar(current.value, dims), current.value, cross_heads,
                                    parents, size(current.value, 2))
        end
        (; key, value, self_key=k, self_value=v)
    end
    for (to, from) in enumerate(parents)
        @views copyto!(spare.padding[1:cache.position, :, to], cache.padding[1:cache.position, :, from])
    end
    pad = @view spare.padding[:, :, 1:width]
    source = same_sources ? cache.source_mask : cache.source_mask[:, :, parents]
    next = DecodeCache(cache.model, layers, source, pad, similar(cache.token, 1, width), cache.position)
    return next, cache
end

function _gather_beams(state::NamedTuple, spare, parents, same_sources)
    same_sources && return state, spare
    return (; memory=state.memory[:, :, parents], source_mask=state.source_mask[:, :, parents],
            device=state.device), spare
end

function _live_scores(cache::DecodeCache, model, live)
    row = reshape([last(tokens) for tokens in live], 1, :)
    copyto!(cache.token, row)
    return reshape(_advance_cache!(cache, cache.token), :, length(live))
end
_live_scores(state::NamedTuple, model, live) = _batch_scores!(state, model, reduce(hcat, live))

"""
    beam_search_decode_batch(model, src; beam_size=4, max_new_tokens=64, length_penalty=0.6)

Return one `(tokens, score)` pair per source column, in input order. Each
source has its own beam budget and best finished result. All live hypotheses
are scored together. A source drops out once its best finished score strictly
exceeds every live descendant's upper bound. Finished hypotheses never re-enter
the decoder.
Built-in decoders use a KV cache by default. Set `use_cache=false` to run
full-prefix decoding. The decoder must support a batch of target prefixes.
"""
function beam_search_decode_batch(model::Seq2SeqTransformer, src; beam_size::Int=4,
                                  max_new_tokens::Int=64, length_penalty::Real=0.6,
                                  use_cache::Bool=model.decoder isa TransformerDecoder)
    _check_beam_options(model, beam_size, max_new_tokens, length_penalty)
    src = _token_matrix(src, "batched beam-search source")
    batch = size(src, 2)
    state = use_cache ? init_decode_cache(model, src; max_len=max_new_tokens) :
                        _decode_state(model, src, max_new_tokens, false)
    groups = [[_Beam(Int[model.bos_id], 0.0, i)] for i in 1:batch]
    finished = Union{Nothing,_Beam{Int}}[nothing for _ in 1:batch]
    live = [only(group).tokens for group in groups]
    owners = collect(1:batch)
    spare = nothing
    for step in 1:max_new_tokens
        logits = _live_scores(state, model, live)
        size(logits) == (model.tgt_vocab_size, length(live)) ||
            throw(DimensionMismatch("decoder must score each live hypothesis"))
        scores = _beam_logprobs(logits)
        parents, next_owners = Int[], Int[]
        empty!(live)
        for (i, group) in enumerate(groups)
            all(b -> iszero(b.slot), group) && continue
            kept, finished[i] = _prune_beams(model, group, finished[i], beam_size, length_penalty) do b
                @view scores[:, b.slot]
            end
            if _finished_dominates(kept, finished[i], max_new_tokens, length_penalty)
                filter!(b -> iszero(b.slot), kept)
                isempty(kept) && push!(kept, finished[i])
            end
            for (j, beam) in enumerate(kept)
                iszero(beam.slot) && continue
                push!(live, beam.tokens)
                push!(parents, beam.slot)
                push!(next_owners, i)
                kept[j] = _Beam(beam.tokens, beam.logp, length(live))
            end
            groups[i] = kept
        end
        (isempty(live) || step == max_new_tokens) && break
        state, spare = _gather_beams(state, spare, parents, owners == next_owners)
        owners = next_owners
    end
    return [_beam_result(groups[i], finished[i], length_penalty) for i in 1:batch]
end
