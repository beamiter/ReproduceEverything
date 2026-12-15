# Extracted from the original streaming checkpoint reader. The predictor and
# actor consume Float32 arrays only. Read tensors on demand, retaining header
# and shard validation without the language-model or accelerator stack.
const _SAFETENSORS_MAX_HEADER_BYTES = 100_000_000
const _SAFETENSORS_DTYPES = Dict("BF16" => 2, "F32" => 4, "U8" => 1, "F8_E4M3" => 1)

function _json_object(path::AbstractString)
    isfile(path) || throw(ArgumentError("JSON file does not exist: $path"))
    value = try
        JSON3.read(read(path, String))
    catch err
        throw(ArgumentError("invalid JSON in $path: $(sprint(showerror, err))"))
    end
    value isa JSON3.Object || throw(ArgumentError("JSON root must be an object: $path"))
    return value
end

function _json_required(object, name::AbstractString, path::AbstractString)
    haskey(object, name) || throw(ArgumentError("missing required field `$name` in $path"))
    return object[name]
end

function _checked_element_count(shape::Vector{Int}, name::AbstractString)
    count = 1
    for dim in shape
        dim >= 0 || throw(ArgumentError("negative dimension in safetensors tensor `$name`"))
        count = try
            Base.Checked.checked_mul(count, dim)
        catch
            throw(ArgumentError("shape product overflows for safetensors tensor `$name`"))
        end
    end
    return count
end

function _semantic_array(values::AbstractVector, shape::Vector{Int})
    isempty(shape) && return reshape(values, ())
    length(shape) == 1 && return reshape(values, shape[1])
    stored = reshape(values, Tuple(reverse(shape)))
    return permutedims(stored, Tuple(reverse(1:length(shape))))
end

function _safetensors_entries(path::AbstractString)
    file_bytes = filesize(path)
    file_bytes >= 8 || throw(ArgumentError("safetensors file is shorter than 8 bytes: $path"))

    return open(path, "r") do io
        header_length_u64 = ltoh(read(io, UInt64))
        header_length_u64 <= UInt64(typemax(Int)) || throw(ArgumentError(
            "safetensors header length does not fit in Int: $path",
        ))
        header_length = Int(header_length_u64)
        2 <= header_length <= _SAFETENSORS_MAX_HEADER_BYTES || throw(ArgumentError(
            "invalid safetensors header length $header_length in $path",
        ))
        8 + header_length <= file_bytes || throw(ArgumentError(
            "safetensors header exceeds file size: $path",
        ))

        header_bytes = read(io, header_length)
        length(header_bytes) == header_length || throw(ArgumentError(
            "truncated safetensors header: $path",
        ))
        header = try
            JSON3.read(String(header_bytes))
        catch err
            throw(ArgumentError(
                "invalid safetensors JSON header in $path: $(sprint(showerror, err))",
            ))
        end
        header isa JSON3.Object || throw(ArgumentError(
            "safetensors header root must be an object: $path",
        ))

        entries = NamedTuple[]
        seen_names = Set{String}()
        for raw_name in keys(header)
            name = String(raw_name)
            name == "__metadata__" && continue
            name in seen_names && throw(ArgumentError(
                "duplicate safetensors tensor name `$name` in $path",
            ))
            push!(seen_names, name)
            info = header[raw_name]
            info isa JSON3.Object || throw(ArgumentError(
                "metadata for safetensors tensor `$name` must be an object",
            ))

            dtype_raw = _json_required(info, "dtype", path)
            dtype_raw isa AbstractString || throw(ArgumentError(
                "dtype for safetensors tensor `$name` must be a string",
            ))
            dtype = String(dtype_raw)
            haskey(_SAFETENSORS_DTYPES, dtype) || throw(ArgumentError(
                "unsupported safetensors dtype `$dtype` for tensor `$name`",
            ))

            shape_raw = _json_required(info, "shape", path)
            shape_raw isa JSON3.Array || throw(ArgumentError(
                "shape for safetensors tensor `$name` must be an array",
            ))
            all(dim -> dim isa Integer && !(dim isa Bool) && 0 <= dim <= typemax(Int), shape_raw) || throw(ArgumentError(
                "shape for safetensors tensor `$name` must contain integers",
            ))
            shape = Int[dim for dim in shape_raw]
            element_count = _checked_element_count(shape, name)

            offsets = _json_required(info, "data_offsets", path)
            offsets isa JSON3.Array && length(offsets) == 2 || throw(ArgumentError(
                "data_offsets for safetensors tensor `$name` must have length two",
            ))
            all(offset -> offset isa Integer && !(offset isa Bool) && 0 <= offset <= typemax(Int), offsets) || throw(ArgumentError(
                "data_offsets for safetensors tensor `$name` must contain integers",
            ))
            data_start, data_stop = Int(offsets[1]), Int(offsets[2])
            0 <= data_start <= data_stop || throw(ArgumentError(
                "invalid data_offsets for safetensors tensor `$name`",
            ))
            expected_bytes = try
                Base.Checked.checked_mul(element_count, _SAFETENSORS_DTYPES[dtype])
            catch
                throw(ArgumentError("byte length overflows for safetensors tensor `$name`"))
            end
            data_stop - data_start == expected_bytes || throw(ArgumentError(
                "byte length does not match dtype/shape for safetensors tensor `$name`",
            ))
            push!(entries, (; name, dtype, shape, data_start, data_stop))
        end

        data_bytes = file_bytes - 8 - header_length
        cursor = 0
        for entry in sort(entries; by=entry -> (entry.data_start, entry.data_stop))
            entry.data_start == cursor || throw(ArgumentError(
                "safetensors data offsets contain a gap or overlap before `$(entry.name)`",
            ))
            entry.data_stop <= data_bytes || throw(ArgumentError(
                "safetensors tensor `$(entry.name)` exceeds file size",
            ))
            cursor = entry.data_stop
        end
        cursor == data_bytes || throw(ArgumentError(
            "safetensors data section contains unindexed bytes: $path",
        ))
        return entries, 8 + header_length
    end
end

function _safe_shard_path(root::AbstractString, shard::AbstractString)
    isabspath(shard) && throw(ArgumentError("safetensors shard path must be relative"))
    path = normpath(joinpath(root, shard))
    relative = relpath(path, root)
    (relative == ".." || startswith(relative, "..$(Base.Filesystem.path_separator)")) &&
        throw(ArgumentError("safetensors shard path escapes the model directory"))
    return path
end

struct _SafetensorsTensorLocation
    path::String
    data_base::Int
    dtype::String
    shape::Vector{Int}
    data_start::Int
    data_stop::Int
end

"""
    SafetensorsReader

Header-only index over one `.safetensors` file, a
`model.safetensors.index.json`, or a model directory containing either form.
Tensor bytes stay on disk until `read_safetensors_tensor` is called.
"""
struct SafetensorsReader
    source::String
    locations::Dict{String,_SafetensorsTensorLocation}
end

Base.haskey(reader::SafetensorsReader, name::AbstractString) =
    haskey(reader.locations, String(name))
Base.keys(reader::SafetensorsReader) = keys(reader.locations)

function _index_safetensors_file!(
    locations::Dict{String,_SafetensorsTensorLocation},
    path::AbstractString;
    weight_map=nothing,
    shard=nothing,
)
    entries, data_base = _safetensors_entries(path)
    for entry in entries
        haskey(locations, entry.name) && throw(ArgumentError(
            "duplicate tensor `$(entry.name)` across safetensors shards",
        ))
        if weight_map !== nothing && get(weight_map, entry.name, nothing) != shard
            throw(ArgumentError(
                "tensor `$(entry.name)` is stored in `$shard` but the index assigns a different shard",
            ))
        end
        locations[entry.name] = _SafetensorsTensorLocation(
            abspath(path),
            data_base,
            entry.dtype,
            entry.shape,
            entry.data_start,
            entry.data_stop,
        )
    end
    return locations
end

"""
    open_safetensors_reader(path)

Build a `SafetensorsReader` from safetensors headers without reading tensor
data. Validate all tensor boundaries and shard assignments before reading weights.
"""
function open_safetensors_reader(path::AbstractString)
    resolved = if isdir(path)
        single = joinpath(path, "model.safetensors")
        index = joinpath(path, "model.safetensors.index.json")
        if isfile(single)
            single
        elseif isfile(index)
            index
        else
            throw(ArgumentError(
                "model directory contains neither model.safetensors nor model.safetensors.index.json: $path",
            ))
        end
    else
        path
    end

    locations = Dict{String,_SafetensorsTensorLocation}()
    if endswith(resolved, ".index.json")
        index = _json_object(resolved)
        weight_map_raw = _json_required(index, "weight_map", resolved)
        weight_map_raw isa JSON3.Object || throw(ArgumentError(
            "safetensors index `weight_map` must be an object: $resolved",
        ))
        weight_map = Dict{String,String}()
        for raw_name in keys(weight_map_raw)
            name = String(raw_name)
            haskey(weight_map, name) && throw(ArgumentError(
                "duplicate tensor `$name` in safetensors index",
            ))
            shard_raw = weight_map_raw[raw_name]
            shard_raw isa AbstractString || throw(ArgumentError(
                "safetensors shard name for `$name` must be a string",
            ))
            weight_map[name] = String(shard_raw)
        end
        isempty(weight_map) && throw(ArgumentError(
            "safetensors index weight_map is empty",
        ))

        root = dirname(abspath(resolved))
        for shard in sort!(unique!(collect(values(weight_map))))
            shard_path = _safe_shard_path(root, shard)
            isfile(shard_path) || throw(ArgumentError(
                "safetensors shard does not exist: $shard_path",
            ))
            _index_safetensors_file!(locations, shard_path; weight_map, shard)
        end
        length(locations) == length(weight_map) || throw(ArgumentError(
            "safetensors index contains missing or unindexed tensors",
        ))
    else
        isfile(resolved) || throw(ArgumentError(
            "safetensors file does not exist: $resolved",
        ))
        _index_safetensors_file!(locations, resolved)
    end
    return SafetensorsReader(abspath(resolved), locations)
end

"""Decode a row-major F32 or BF16 checkpoint tensor into a Julia Float32 array."""
function read_safetensors_tensor(reader::SafetensorsReader, name::AbstractString)
    location = get(reader.locations, name, nothing)
    isnothing(location) && throw(ArgumentError("missing safetensors tensor `$name`"))
    count = location.data_stop - location.data_start
    raw = open(location.path, "r") do io
        seek(io, location.data_base + location.data_start)
        read(io, count)
    end
    length(raw) == count || throw(ArgumentError("truncated safetensors tensor `$name`"))
    values = if location.dtype == "F32"
        reinterpret(Float32, ltoh.(reinterpret(UInt32, raw)))
    elseif location.dtype == "BF16"
        [reinterpret(Float32, UInt32(ltoh(bits)) << 16) for bits in reinterpret(UInt16, raw)]
    else
        throw(ArgumentError("unsupported weight dtype `$(location.dtype)` for `$name`"))
    end
    return _semantic_array(values, location.shape)
end
