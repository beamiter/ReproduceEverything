# Only the two release graphs are supported. Compute offsets from the trusted
# template, never from an arbitrary ONNX file.
function _onnx_spans(bytes, parent, field)
    io = IOBuffer(bytes)
    seek(io,first(parent)-1)
    spans = UnitRange{Int}[]
    while position(io) < last(parent)
        tag = _varint(io)
        if (tag & 7) == 0
            _varint(io)
        elseif (tag & 7) == 2
            n = _varint(io)
            tag >> 3 == field && push!(spans,position(io)+1:position(io)+n)
            skip(io,n)
        else
            error("unexpected field in RPL template")
        end
    end
    return spans
end

function _export_template(path)
    bytes = read(path)
    threshold = get(_STUDENT_RELEASES,bytes2hex(SHA.sha256(bytes)),nothing)
    isnothing(threshold) && throw(ArgumentError("expected an official RPL ONNX template"))
    graph = only(_onnx_spans(bytes,eachindex(bytes),7))
    initializers = _onnx_spans(bytes,graph,5)
    spans = [only(_onnx_spans(bytes,t,9)) for t in initializers]
    return (; bytes,threshold,spans)
end

function _write_raw!(bytes,spans,params)
    raw = reinterpret(UInt8,params)
    offset = 1
    for span in spans
        copyto!(bytes,first(span),raw,offset,length(span))
        offset += length(span)
    end
end

function _pack_weights!(raw,indices,parameters)
    for k in keys(indices)
        _pack_weights!(raw,indices[k],parameters[k])
    end
end

function _pack_weights!(raw,indices::AbstractArray,parameters)
    size(parameters) == size(indices) || throw(DimensionMismatch("wrong student tensor shape"))
    for i in eachindex(indices)
        raw[Int(indices[i])] = parameters[i]
    end
end

"""
    export_student(path, student, template)

Export a trained student using the release ONNX graph matching its velocity
threshold. All initializer values are replaced. Graph metadata, including
upstream training identifiers, describes the template and is left unchanged.
Use a new path and keep the original template for `load_export`.
"""
function export_student(path::AbstractString,student::Student,template::AbstractString)
    (ispath(path) || islink(path)) && throw(ArgumentError("choose a fresh output path"))
    (; bytes,threshold,spans) = _export_template(template)
    student.threshold == threshold || throw(ArgumentError("template velocity threshold differs"))
    # Invert the loader's exact permutations by decoding a sequence of indices.
    # All 1,348,797 positions in the release graph are exact Float32 integers.
    n = sum(length,spans) ÷ sizeof(Float32)
    n <= maxintfloat(Float32) || error("too many RPL parameters")
    raw = Float32.(1:n)
    _write_raw!(bytes,spans,raw)
    indices = _student_params(bytes)
    typeof(student.params) == typeof(indices) || throw(ArgumentError("incompatible student architecture"))
    fill!(raw,NaN32)
    _pack_weights!(raw,indices,student.params)
    all(isfinite,raw) || throw(ArgumentError("nonfinite or missing student weights"))
    _write_raw!(bytes,spans,raw)
    parent = dirname(abspath(path))
    mkpath(parent)
    mktempdir(parent) do tmp
        file = joinpath(tmp,"student.onnx")
        write(file,bytes)
        mv(file,path)
    end
    return path
end

"""Read a local RPL export only if all non-parameter bytes match the official template."""
function load_export(path::AbstractString,template::AbstractString)
    (; bytes,threshold,spans) = _export_template(template)
    filesize(path) == length(bytes) || throw(ArgumentError("unexpected ONNX size"))
    candidate = read(path)
    for span in spans
        weights = reinterpret(Float32,view(candidate,span))
        all(isfinite,weights) || throw(ArgumentError("nonfinite student weights"))
        copyto!(bytes,first(span),candidate,first(span),length(span))
    end
    bytes == candidate || throw(ArgumentError("ONNX graph or metadata differs from template"))
    return Student(_student_params(bytes),threshold)
end

"""Find the matching release template under an RPL checkout and validate a local export."""
function load_export(path::AbstractString; root::AbstractString)
    files = checkpoint_paths(root)
    # The two official graphs have different byte lengths. Size only locates
    # a template. The explicit-template loader still checks its hash and graph.
    n = filesize(path)
    templates = filter(p -> isfile(p) && filesize(p) == n,(files.holosoma,files.original))
    length(templates) == 1 || throw(ArgumentError("expected one matching RPL template under $root"))
    return load_export(path,only(templates))
end
