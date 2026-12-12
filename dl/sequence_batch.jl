# Raw sequences are small CPU vectors. Form the two padded matrices once,
# then let the caller move them to the device used by the model.
function _sequence_lengths(sequences, vocab, forbidden, label, minimum)
    lengths = Int[]
    for (i, tokens) in enumerate(sequences)
        tokens isa AbstractVector && length(tokens) >= minimum ||
            throw(ArgumentError("$label sequence $i must be a vector with at least $minimum tokens"))
        all(x -> x isa Integer && !(x isa Bool) && 1 <= x <= vocab && x ∉ forbidden, tokens) ||
            throw(ArgumentError("$label sequence $i contains a reserved or invalid token"))
        push!(lengths, length(tokens))
    end
    return lengths
end

function _right_pad(sequences, width, pad, stop)
    output = fill(pad, width, length(sequences))
    for (column, tokens) in enumerate(sequences)
        for (row, token) in enumerate(tokens)
            output[row,column] = token
        end
        stop === nothing || (output[length(tokens)+1,column] = stop)
    end
    return output
end

"""
    seq2seq_batch(model, sources, targets; source_eos_id=nothing, pad_to=nothing)

Build a right-padded CPU batch from two lists of raw integer token vectors.
All sources must be nonempty. Targets may be empty. Target EOS is appended
once and BOS is left to `teacher_forcing_inputs`. The source vocabulary is
independent, so append a source end marker only when explicitly requested.

Returns `source` and `targets` matrices with examples in columns, plus
`source_lengths` and `target_lengths` including any end markers. By default
each side uses its own longest sequence. Pass `pad_to=(source_rows,target_rows)`
to request fixed widths. Truncation and reserved tokens are rejected.
"""
function seq2seq_batch(model::Seq2SeqTransformer, sources::AbstractVector,
                       targets::AbstractVector; source_eos_id=nothing, pad_to=nothing)
    length(sources) == length(targets) ||
        throw(DimensionMismatch("sources and targets must have the same batch size"))
    isempty(sources) && throw(ArgumentError("need at least one sequence pair"))
    if source_eos_id !== nothing
        source_eos_id isa Integer && !(source_eos_id isa Bool) &&
            1 <= source_eos_id <= model.src_vocab_size && source_eos_id != model.src_pad_id ||
            throw(ArgumentError("source_eos_id must be a non-padding source ID"))
    end
    excluded = source_eos_id === nothing ? (model.src_pad_id,) : (model.src_pad_id,source_eos_id)
    source_lengths = _sequence_lengths(sources, model.src_vocab_size, excluded, "source", 1)
    source_eos_id !== nothing && (source_lengths .+= 1)
    forbidden = (model.tgt_pad_id, model.bos_id, model.eos_id)
    target_lengths = _sequence_lengths(targets, model.tgt_vocab_size, forbidden, "target", 0) .+ 1
    required = (maximum(source_lengths), maximum(target_lengths))
    rows = pad_to === nothing ? required : pad_to
    rows isa Tuple && length(rows) == 2 &&
        all(x -> x isa Integer && !(x isa Bool), rows) ||
        throw(ArgumentError("pad_to must be a pair of integer widths"))
    capacities = (size(model.encoder.embedding.position.table, 2),
                  size(model.decoder.embedding.position.table, 2))
    all(i -> required[i] <= rows[i] <= capacities[i], 1:2) ||
        throw(ArgumentError("batch needs at least $required rows with model capacities $capacities"))
    return (source=_right_pad(sources,Int(rows[1]),model.src_pad_id,source_eos_id),
            targets=_right_pad(targets,Int(rows[2]),model.tgt_pad_id,model.eos_id),
            source_lengths=source_lengths, target_lengths=target_lengths)
end
