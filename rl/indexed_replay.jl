# A subtree with peak priority p stores its two child masses in units of
# p^alpha. Each nonempty node has total mass in [1, number of leaves].
# Rebuild from both children after edits, so a previously negligible child
# recovers its full precision when the dominant priority is removed.
struct _PriorityNode
    peak::Float32
    left::Float64
    right::Float64
end
const _EMPTY_PRIORITY = _PriorityNode(0, 0, 0)

function _child_mass(node, peak, alpha)
    iszero(node.peak) && return 0.
    total = node.left + node.right
    node.peak == peak && return total
    return total * (Float64(node.peak) / peak)^Float64(alpha)
end

function _parent_node(left, right, alpha)
    peak = max(left.peak, right.peak)
    return _PriorityNode(peak, _child_mass(left, peak, alpha), _child_mass(right, peak, alpha))
end

"""
    IndexedReplayBuffer{T}(capacity; alpha=0.6, epsilon=1f-5, rng=Random.default_rng())

Prioritized replay with an incremental, dynamically growing priority tree.
Supports `push!(buffer, item; priority=...)`, `prefill!`, `sample_batch`
and `update_priorities!` like [`PrioritizedReplayBuffer`](@ref). Sampling is
with replacement. Returned indices refer to physical slots and must be
updated before those slots are overwritten. A new item without a specified
priority takes the largest current priority, or one in an empty buffer.

Insertion costs O(log N) amortized, sampling and priority changes O(log N)
per entry. The tree uses O(N) storage. Treat the backing data and tree as
internal, and reuse the same implementation when reproducing a run.
Floating-point rounding at a probability boundary may differ from the CDF.
"""
mutable struct IndexedReplayBuffer{T,R<:AbstractRNG}
    const storage::Vector{T}
    const capacity::Int
    next_index::Int
    const alpha::Float32
    const epsilon::Float32
    const rng::R
    tree::Vector{_PriorityNode}
end

function IndexedReplayBuffer{T}(capacity::Integer; alpha::Real=0.6, epsilon::Real=1f-5,
                                rng::AbstractRNG=Random.default_rng()) where {T}
    capacity, alpha, epsilon = _replay_settings(capacity, alpha, epsilon)
    return IndexedReplayBuffer(T[], capacity, 1, alpha, epsilon, rng, [_EMPTY_PRIORITY])
end

Base.length(buffer::IndexedReplayBuffer) = length(buffer.storage)
Base.isempty(buffer::IndexedReplayBuffer) = isempty(buffer.storage)

# One-based heap, with slot 1 stored at the first leaf.
_first_leaf(buffer) = (length(buffer.tree) + 1) ÷ 2

function _grow_tree!(buffer)
    base = _first_leaf(buffer)
    expanded = fill(_EMPTY_PRIORITY, 4base - 1)
    # The complete old tree becomes the left branch. Copy each level once.
    width = 1
    while width <= base
        copyto!(expanded, 2width, buffer.tree, width, width)
        width *= 2
    end
    expanded[1] = _parent_node(expanded[2], expanded[3], buffer.alpha)
    buffer.tree = expanded
end

function _set_priority!(buffer, slot, priority)
    i = _first_leaf(buffer) + slot - 1
    tree = buffer.tree
    tree[i] = _PriorityNode(priority, 1, 0)
    while i > 1
        i ÷= 2
        tree[i] = _parent_node(tree[2i], tree[2i+1], buffer.alpha)
    end
end

function Base.push!(buffer::IndexedReplayBuffer{T}, item::T;
                    priority::Union{Nothing,Real}=nothing) where {T}
    value = if priority === nothing
        isempty(buffer) ? 1f0 : buffer.tree[1].peak
    else
        _replay_priority(priority, buffer.epsilon)
    end
    slot = buffer.next_index
    if length(buffer) < buffer.capacity
        length(buffer) == _first_leaf(buffer) && _grow_tree!(buffer)
        push!(buffer.storage, item)
    else
        buffer.storage[slot] = item
    end
    _set_priority!(buffer, slot, value)
    buffer.next_index = slot == buffer.capacity ? 1 : slot + 1
    return buffer
end

function update_priorities!(buffer::IndexedReplayBuffer, indices, td_errors)
    updates = _priority_updates(buffer.storage, buffer.epsilon, indices, td_errors)
    for (slot, value) in updates
        _set_priority!(buffer, slot, value)
    end
    return buffer
end

function _draw_slot(buffer)
    u = rand(buffer.rng)
    i = 1
    base = _first_leaf(buffer)
    while i < base
        node = buffer.tree[i]
        mass = u * (node.left + node.right)
        # Rescale the single uniform draw within the selected child. The
        # right endpoint belongs to the next interval, even for exact ties.
        if mass < node.left || iszero(node.right)
            u = mass / node.left
            i = 2i
        else
            u = (mass - node.left) / node.right
            i = 2i + 1
        end
        u = min(u, prevfloat(1.))
    end
    return i - base + 1
end

function sample_batch(buffer::IndexedReplayBuffer{T}, batch_size::Integer; beta::Real=0.4) where {T}
    batch_size = _positive_integer("batch_size", batch_size)
    batch_size <= length(buffer) || throw(ArgumentError("not enough replay samples"))
    beta = _probability("beta", beta)
    return _fill_replay_batch!(Vector{T}(undef,batch_size), Vector{Int}(undef,batch_size),
                               Vector{Float32}(undef,batch_size), buffer, beta)
end

"""
    sample_batch!(samples::Vector{T}, indices::Vector{Int}, weights::Vector{Float32}, buffer; beta=0.4)

Draw into three preallocated, equally sized vectors. The size must be positive
and no larger than the number of stored items. Returns the same three vectors.
Uses the same random draws and batch-normalized weights as `sample_batch`.
Output vectors must not alias each other or the buffer storage. Validation
errors leave the outputs and random generator unchanged.
"""
function sample_batch!(samples::Vector{T}, indices::Vector{Int}, weights::Vector{Float32},
                       buffer::IndexedReplayBuffer{T}; beta::Real=0.4) where {T}
    n = _positive_integer("batch_size", length(samples))
    length(indices) == length(weights) == n || throw(DimensionMismatch("replay outputs must have equal lengths"))
    n <= length(buffer) || throw(ArgumentError("not enough replay samples"))
    beta = _probability("beta", beta)
    (Base.mightalias(samples, buffer.storage) || Base.mightalias(indices, buffer.storage) ||
     Base.mightalias(weights, buffer.storage)) && throw(ArgumentError("output aliases replay storage"))
    (Base.mightalias(samples, indices) || Base.mightalias(samples, weights) ||
     Base.mightalias(indices, weights)) && throw(ArgumentError("replay outputs must not alias"))
    return _fill_replay_batch!(samples, indices, weights, buffer, beta)
end

function _fill_replay_batch!(samples, indices, weights, buffer, beta)
    n = length(samples)
    base = _first_leaf(buffer)
    pmin = Inf
    for j in 1:n
        slot = _draw_slot(buffer)
        indices[j] = slot
        samples[j] = buffer.storage[slot]
        pmin = min(pmin, Float64(buffer.tree[base+slot-1].peak))
    end
    exponent = Float64(buffer.alpha) * beta
    for j in 1:n
        priority = Float64(buffer.tree[base+indices[j]-1].peak)
        weights[j] = Float32((pmin / priority)^exponent)
    end
    return samples, indices, weights
end
