using Random: AbstractRNG, default_rng

# A min-heap of the best (temperature-scaled logit, -token ID) pairs.
# Its root is the next candidate to discard, including on exact ties.
function _sift_sample!(heap, i)
    entry = heap[i]
    while 2i <= length(heap)
        c = 2i
        if c < length(heap) && isless(heap[c+1], heap[c])
            c += 1
        end
        isless(heap[c], entry) || break
        heap[i] = heap[c]
        i = c
    end
    heap[i] = entry
end

function _sample_candidates(scores, temperature, k)
    peak = Float64(maximum(scores))
    peak > -Inf || throw(ArgumentError("sampling requires an eligible non-NaN logit"))
    heap = Tuple{Float64,Int}[]
    sizehint!(heap, k)
    for i in eachindex(scores)
        raw = Float64(scores[i])
        x = peak == Inf ? (raw == Inf ? 0.0 : -Inf) : (raw-peak)/temperature
        x == -Inf && continue
        entry = (x, -i)
        if length(heap) < k
            push!(heap, entry)
            if length(heap) == k
                for j in (k ÷ 2):-1:1
                    _sift_sample!(heap, j)
                end
            end
        elseif isless(heap[1], entry)
            heap[1] = entry
            _sift_sample!(heap, 1)
        end
    end
    # Keep original vocabulary order for nucleus ties and the categorical CDF.
    sort!(heap; by=last, rev=true)
    return first.(heap), [-last(item) for item in heap]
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
    if 0 < top_k <= min(256, length(scores) ÷ 4) &&
            scores isa StridedVector{<:Union{Float16,Float32,Float64}} &&
            temperature isa Union{Float16,Float32,Float64,Int} && isfinite(temperature) && temperature > 0
        logits, tokens = _sample_candidates(scores, Float64(temperature), top_k)
        return tokens[_draw_filtered(logits, top_p, min_p, rng)]
    end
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
    return _draw_filtered(logits, top_p, min_p, rng)
end

function _draw_filtered(logits, top_p, min_p, rng)
    # The shift has already put the peak at zero. Its exponential is one,
    # even for very small temperatures, so the sum is finite and positive.
    probs = exp.(logits)
    probs ./= sum(probs)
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
        total > 0 || return argmax(logits)
        probs = filtered ./ total
    end
    if min_p > 0
        thresh = min_p * maximum(probs)
        filtered = ifelse.(probs .>= thresh, probs, zero(eltype(probs)))
        # Always keep the mode so the distribution cannot collapse to empty.
        filtered[argmax(probs)] = probs[argmax(probs)]
        total = sum(filtered)
        total > 0 || return argmax(logits)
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
