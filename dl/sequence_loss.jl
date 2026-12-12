function _checked_targets(targets, pad_id, vocab, label)
    targets = _token_matrix(targets, label)
    !(pad_id isa Bool) && 1 <= pad_id <= vocab ||
        throw(ArgumentError("pad_id must be in the logit vocabulary"))
    eltype(targets) <: Integer && !(eltype(targets) <: Bool) &&
        all((targets .>= 1) .& (targets .<= vocab)) ||
        throw(ArgumentError("$label must be integer IDs in 1:$vocab"))
    return targets
end

function _sequence_targets(logits, targets, pad_id, label)
    ndims(logits) == 3 ||
        throw(DimensionMismatch("logits must have shape (vocabulary, sequence, batch)"))
    targets = _checked_targets(targets, pad_id, size(logits, 1), label)
    size(logits)[2:3] == size(targets) ||
        throw(DimensionMismatch("logit and target sequence and batch sizes must match"))
    return targets
end

# Drop padding before applying any nonlinear operation to its logits.
# Indexing sends zero gradients to omitted columns, even for NaN padding.
function _active_columns(values, targets, pad_id)
    labels = vec(targets)
    valid = labels .!= pad_id
    n = count(valid)
    n > 0 || throw(ArgumentError("targets contain only padding"))
    x = reshape(values, size(values, 1), :)
    n == length(labels) && return x, labels
    keep = findall(valid)
    return x[:,keep], labels[keep]
end

# With finite, very large logits even the difference between two scores
# can overflow. Compute the partition term separately, scale the remaining
# nonnegative gaps before subtraction, and divide before summing.
function _wide_sequence_loss(x, indices, smoothing)
    peak = maximum(x; dims=1)
    log_z = log.(sum(exp.(x .- peak); dims=1))
    gaps = peak ./ 4 .- x ./ 4
    n = size(x, 2)
    target = sum(gaps[indices] ./ n)
    uniform = sum(gaps ./ length(gaps))
    return sum(log_z) / n + 4 * ((one(smoothing)-smoothing)*target + smoothing*uniform)
end

function _token_loss(x, labels, label_smoothing)
    0 <= label_smoothing < 1 || throw(ArgumentError("label_smoothing must be in [0, 1)"))
    n = length(labels)
    T = promote_type(Float32, float(eltype(x)))
    scores = eltype(x) === T ? x : T.(x)
    logp = logsoftmax(scores; dims=1)
    indices = CartesianIndex.(labels, Base.OneTo(n))
    nll = .-logp[indices]
    smoothing = T(label_smoothing)
    losses = if iszero(smoothing)
        nll
    else
        uniform = vec(-sum(logp; dims=1) ./ size(logp, 1))
        (one(smoothing)-smoothing) .* nll .+ smoothing .* uniform
    end
    loss = sum(losses)/n
    if !isfinite(loss) && all(isfinite, scores)
        return _wide_sequence_loss(scores, indices, smoothing)
    end
    return loss
end

"""
Padding-aware token cross entropy for logits shaped (vocab, sequence, batch).
Ignore padded positions before the softmax, including in the backward pass.
Float16 scores are promoted to Float32 before normalization and reduction.
"""
function sequence_crossentropy(logits, targets; pad_id::Integer, label_smoothing::Real = 0.0)
    targets = _sequence_targets(logits, targets, pad_id, "loss targets")
    scores, labels = _active_columns(logits, targets, pad_id)
    return _token_loss(scores, labels, label_smoothing)
end

"""
    supervised_loss(model, src, targets; label_smoothing=0)

Teacher-forced cross entropy averaged over non-padding target tokens. For
the built-in Dense output layer, project only the active hidden columns.
Custom sequence projections retain the full (width, sequence, batch) input.
"""
function supervised_loss(model::Seq2SeqTransformer, src, targets; label_smoothing::Real = 0.0)
    targets = _checked_targets(targets, model.tgt_pad_id, model.tgt_vocab_size, "supervised targets")
    inputs = teacher_forcing_inputs(targets, model.bos_id)
    if model.output_projection isa Flux.Dense
        hidden = _decoder_hidden(model, src, inputs)
        size(hidden)[2:3] == size(targets) ||
            throw(DimensionMismatch("decoder and target sequence and batch sizes must match"))
        columns, labels = _active_columns(hidden, targets, model.tgt_pad_id)
        scores = model.output_projection(columns)
        size(scores) == (model.tgt_vocab_size, length(labels)) ||
            throw(DimensionMismatch("projection must provide one vocabulary column per target"))
        return _token_loss(scores, labels, label_smoothing)
    end
    return sequence_crossentropy(model(src, inputs), targets; pad_id=model.tgt_pad_id, label_smoothing)
end
