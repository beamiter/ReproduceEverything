# Holosoma's 50 Hz NPZ interchange format. Accept only the little-endian,
# C-contiguous arrays produced by NumPy, with no Python or pickle evaluator.
const _NUMPY_TYPES = Dict("<f8"=>Float64, "<f4"=>Float32, "<i8"=>Int64, "<i4"=>Int32)

function _npy(bytes::Vector{UInt8})
    length(bytes) >= 10 && bytes[1:6] == UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59] ||
        throw(ArgumentError("invalid NPY signature"))
    version = bytes[7]
    version in (1,2,3) && bytes[8] == 0 || throw(ArgumentError("unsupported NPY version"))
    header = version == 1 ? 10 : 12
    length(bytes) >= header || throw(ArgumentError("truncated NPY header"))
    stop = header + sum(Int(bytes[i]) << (8*(i-9)) for i in 9:header)
    stop <= length(bytes) || throw(ArgumentError("truncated NPY header"))
    # Match the entire dictionary. Shape and dtype determine the exact payload size.
    info = match(r"^\{\s*'descr':\s*'([^']+)',\s*'fortran_order':\s*False,\s*'shape':\s*\(([\d, ]*)\),?\s*\}\s*$",
                 String(bytes[header+1:stop]))
    isnothing(info) && throw(ArgumentError("expected a C-contiguous NumPy array"))
    dtype,dims = info.captures
    shape = parse.(Int,split(rstrip(strip(dims),','),','))
    1 <= length(shape) <= 3 && all(>(0),shape) || throw(ArgumentError("invalid NPY dimensions"))
    count = foldl(Base.checked_mul,shape)
    raw = @view bytes[stop+1:end]
    if occursin(r"^<U[1-9][0-9]*$",dtype)
        width = parse(Int,dtype[3:end])
        length(shape)==1 && width<=256 && Base.checked_mul(count,4width) == length(raw) ||
            throw(ArgumentError("invalid Unicode name array"))
        names = String[]
        for row in eachcol(reshape(reinterpret(UInt32,raw),width,count))
            n = something(findfirst(iszero,row),width+1)-1
            all(iszero,row[n+1:end]) && n > 0 && all(x->0x20<=x<=0x7e,row[1:n]) ||
                throw(ArgumentError("invalid robot name"))
            push!(names,String(UInt8.(row[1:n])))
        end
        return names
    end
    T = get(_NUMPY_TYPES,dtype,nothing)
    isnothing(T) && throw(ArgumentError("unsupported NPY dtype $dtype"))
    Base.checked_mul(count,sizeof(T)) == length(raw) || throw(ArgumentError("invalid NPY data size"))
    # C-order time-major data are Julia column-major with axes reversed.
    reshape(reinterpret(T,raw),reverse(shape)...)
end

function _read_motion(path,names)
    Base.ENDIAN_BOM == 0x04030201 || error("little-endian host required")
    archive = ZipArchives.ZipReader(read(path))
    entries = ZipArchives.zip_names(archive)
    function array(key)
        ids = findall(==(key*".npy"),entries)
        length(ids)==1 || throw(ArgumentError("missing or duplicate array: $key"))
        i = only(ids)
        ZipArchives.zip_uncompressed_size(archive,i) <= 256*1024^2 ||
            throw(ArgumentError("oversized NPZ array: $key"))
        _npy(ZipArchives.zip_readentry(archive,i))
    end
    fps = array("fps")
    size(fps)==(1,) && only(fps) == 50 || throw(ArgumentError("expected a 50 Hz motion"))
    joints,bodies = array("joint_names"),array("body_names")
    joints isa Vector{String} && length(joints)==29 && Set(joints)==Set(names) ||
        throw(ArgumentError("motion joint names do not match G1"))
    bodies isa Vector{String} && allunique(bodies) && "torso_link" in bodies ||
        throw(ArgumentError("require unique body names including torso_link"))
    order = [something(findfirst(==(name),joints)) for name in names]
    torso = findfirst(==("torso_link"),bodies)
    pos,vel = array("joint_pos"),array("joint_vel")
    xyz,quat = array("body_pos_w"),array("body_quat_w")
    frames = size(pos,2)
    frames >= 2 && size(pos)==(36,frames) && size(vel)==(35,frames) &&
        size(xyz)==(3,length(bodies),frames) && size(quat)==(4,length(bodies),frames) ||
        throw(DimensionMismatch("inconsistent free-base G1 motion arrays"))
    all(a->eltype(a)<:AbstractFloat && all(isfinite,a),(pos,vel,xyz,quat)) ||
        throw(ArgumentError("expected finite floating-point motion arrays"))
    # The reference is torso_link in world coordinates. NPZ uses wxyz, ONNX uses xyzw.
    clip = Float32[pos[7 .+ order,:]; vel[6 .+ order,:]; xyz[:,torso,:]; quat[[2,3,4,1],torso,:]]
    all(isfinite,clip) && all(q->abs(norm(q)-1) < 1f-3, eachcol(@view clip[62:65,:])) ||
        throw(ArgumentError("invalid reference values or non-unit torso quaternion"))
    clip
end

"""Digest of the canonical 65×T Float32 reference. Independent of NPZ compression and ordering."""
motion_sha256(p::Policy) = tracking(p) ? bytes2hex(sha256(reinterpret(UInt8,vec(p.clip)))) : nothing

# Rebuild the five WBT Constant tensors and their enclosing protobuf length
# prefixes. Initializers and all unrelated graph fields stay byte-for-byte intact.
function _encode_uint(n::Integer)
    out = UInt8[]
    while n >= 128
        push!(out,0x80 | (n & 0x7f))
        n >>= 7
    end
    push!(out,n)
end
function _rewrite(f,data,field)
    out = IOBuffer()
    start = 1
    for span in _ranges(data,field)
        replacement = f(data[span])
        # Leave the original field tag in place.
        stop = first(span)-length(_encode_uint(length(span)))-1
        write(out,@view(data[start:stop]))
        write(out,_encode_uint(length(replacement)),replacement)
        start = last(span)+1
    end
    write(out,@view(data[start:end]))
    take!(out)
end
function _motion_graph(bytes,clip)
    frames = size(clip,2)
    size(clip,1)==65 && frames>=2 && all(isfinite,clip) || throw(ArgumentError("invalid motion"))
    rows = (1:29,30:58,59:61,62:65)
    seen = Set{Int}()
    model = _rewrite(bytes,7) do graph
        _rewrite(graph,1) do node
            String(_field(node,4))=="Constant" || return node
            id = match(r"^/Constant_([1-5])_output_0$",String(_field(node,2)))
            isnothing(id) && return node
            i = parse(Int,id[1])
            push!(seen,i)
            _rewrite(node,5) do attribute
                _rewrite(attribute,5) do tensor
                    if i==1
                        # Time index is cast to Int64, then clipped to T-1 before Gather.
                        return _rewrite(_ -> reinterpret(UInt8,Int64[frames-1]),tensor,9)
                    end
                    part = clip[rows[i-1],:]
                    raw = reinterpret(UInt8,vec(part))
                    # TensorProto.dims (unpacked), data_type=FLOAT, raw_data.
                    vcat(0x08,_encode_uint(frames),0x08,_encode_uint(size(part,1)),
                         0x10,0x01,0x4a,_encode_uint(length(raw)),raw)
                end
            end
        end
    end
    length(seen)==5 || error("missing motion constants")
    model
end
