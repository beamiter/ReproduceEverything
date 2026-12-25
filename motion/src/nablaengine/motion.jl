# Read only the NPY fields used by the G1 tracker. Headers are data, never
# Python expressions. ZipArchives verifies entry lengths and CRCs in memory.
import ZipArchives as ZA

const _NPY_TYPES = Dict("f2"=>Float16, "f4"=>Float32, "f8"=>Float64,
    "i1"=>Int8, "i2"=>Int16, "i4"=>Int32, "i8"=>Int64,
    "u1"=>UInt8, "u2"=>UInt16, "u4"=>UInt32, "u8"=>UInt64)

function _npy_header(io)
    read(io,6) == UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59] || throw(ArgumentError("invalid NPY magic"))
    major,minor = read(io,UInt8),read(io,UInt8)
    major in 1:3 && minor == 0 || throw(ArgumentError("unsupported NPY version"))
    n = Int(major == 1 ? ltoh(read(io,UInt16)) : ltoh(read(io,UInt32)))
    0 < n <= min(65536,bytesavailable(io)) || throw(ArgumentError("invalid NPY header size"))
    header = String(read(io,n))
    isascii(header) && endswith(header,"\n") || throw(ArgumentError("invalid NPY header"))
    # Standard numpy.lib.format header. Reject structured and object dtypes.
    m = match(r"^\{\s*'descr'\s*:\s*'([<>|=])([fiuSU])([0-9]+)'\s*,\s*'fortran_order'\s*:\s*(True|False)\s*,\s*'shape'\s*:\s*\(\s*((?:[0-9]+\s*,\s*){0,3}[0-9]*)\)\s*,?\s*\}\s*$",header)
    isnothing(m) && throw(ArgumentError("unsupported motion array header or dtype"))
    endian, kind, width, fortran, shape = m.captures
    dims = Tuple(parse(Int,strip(s)) for s in split(shape,',';keepempty=false) if !isempty(strip(s)))
    all(>(0),dims) && length(dims) <= 3 || throw(ArgumentError("invalid motion dimensions"))
    return (; endian,kind,width=parse(Int,width),column_major=fortran=="True",dims)
end

function _read_array(bytes::Vector{UInt8})
    io = IOBuffer(bytes)
    (;endian,kind,width,column_major,dims) = _npy_header(io)
    0 < width <= bytesavailable(io) || throw(ArgumentError("invalid NPY element size"))
    count = foldl(Base.checked_mul,dims;init=1)
    payload = Base.checked_mul(Base.checked_mul(width,count), kind == "U" ? 4 : 1)
    payload == bytesavailable(io) || throw(ArgumentError("NPY shape does not match payload"))
    toh = endian == ">" ? ntoh : endian == "<" ? ltoh : identity
    if kind in ("S","U")
        length(dims) == 1 || throw(ArgumentError("expected a vector of names"))
        return map(1:count) do _
            data = kind == "S" ? read(io,width) : toh.(read!(io,Vector{UInt32}(undef,width)))
            last = findlast(!iszero,data)
            isnothing(last) && throw(ArgumentError("empty name in motion file"))
            name = kind == "S" ? String(data[1:last]) : transcode(String,data[1:last])
            isvalid(name) && !occursin('\0',name) || throw(ArgumentError("invalid name in motion file"))
            name
        end
    end
    T = get(_NPY_TYPES,kind*string(width),nothing)
    isnothing(T) && throw(ArgumentError("unsupported motion number type"))
    data = toh.(read!(io,Vector{T}(undef,count)))
    if column_major || length(dims) <= 1
        return reshape(data,dims)
    end
    return permutedims(reshape(data,reverse(dims)),reverse(ntuple(identity,length(dims))))
end

function _read_motion(path,env,joint_order)
    isfile(path) || throw(ArgumentError("motion file not found: $path"))
    archive = ZA.ZipReader(read(path))
    entries = ZA.zip_names(archive)
    allunique(entries) || throw(ArgumentError("duplicate NPZ entries"))
    has(key) = key*".npy" in entries
    function field(key)
        has(key) || throw(ArgumentError("missing motion field $key"))
        return _read_array(ZA.zip_readentry(archive,key*".npy"))
    end
    fps = only(field("fps"))
    fps isa Real && isfinite(fps) && fps > 0 && abs(fps-inv(Float64(env.task.dt))) <= 1e-3 ||
        throw(ArgumentError("motion fps must match the control frequency"))
    names = has("joint_names") ? field("joint_names") : joint_order
    names !== nothing && length(names) == env.task.joints && Set(names) == Set(env.joint_names) ||
        throw(ArgumentError("provide all joint names or supply an explicit joint_order for unnamed data"))
    order = [findfirst(==(name),names)::Int for name in env.joint_names]
    q, dq = field("joint_pos"), field("joint_vel")
    frames = size(q,1)
    size(q) == size(dq) == (frames,env.task.joints) && frames >= 2 ||
        throw(DimensionMismatch("expected frames × joints matrices with at least two frames"))
    explicit = has("root_pos_w")
    if !explicit && has("body_names")
        first(field("body_names")) in ("pelvis","root","base_link") ||
            throw(ArgumentError("the first body must be the floating root"))
    end
    function root(key,width)
        a = field((explicit ? "root_" : "body_")*key)
        if !explicit
            ndims(a)==3 || throw(DimensionMismatch("expected frames × bodies × $width"))
            a = view(a,:,1,:)
        end
        size(a) == (frames,width) || throw(DimensionMismatch("invalid root $key"))
        return permutedims(a)
    end
    quat = Float64.(root("quat_w",4))
    for col in eachcol(quat)
        radius = norm(col)
        isfinite(radius) && radius >= 1e-6 || throw(ArgumentError("invalid root quaternion"))
        col ./= radius
    end
    x = Float32.(vcat(root("pos_w",3),quat,permutedims(q[:,order]),
        root("lin_vel_w",3),root("ang_vel_w",3),permutedims(dq[:,order])))
    all(isfinite,x) || throw(ArgumentError("nonfinite motion values"))
    return x
end

"""
    SuperMimic.load_motion(path, env::NablaEngine.Env; joint_order=nothing, python=nothing)

Read named mjlab NPZ motion data in Julia. For unnamed archives provide
the source column names explicitly. Passing a Python executable selects
the original NumPy decoder for compatibility checks.
"""
function SM.load_motion(path::AbstractString, env::Env; python=nothing, joint_order=nothing)
    isnothing(python) && return _read_motion(path,env,joint_order)
    return SM._load_motion(path,env.task,env.joint_names; python,joint_order)
end

function _write_array(io, name, dtype, shape, data)
    ZA.zip_newfile(io,name*".npy";compress=true)
    h = "{'descr': '$dtype', 'fortran_order': False, 'shape': $shape, }"
    h *= repeat(" ",mod(-11-ncodeunits(h),64))*"\n"
    write(io,"\x93NUMPY\x01\x00",htol(UInt16(ncodeunits(h))),h,data)
end

"""
    save_motion(path, env, clip)

Write a state × frames matrix as a named, compressed NPZ in model order.
Positions and world velocities use SI units, root quaternions use wxyz.
The file can be loaded by Julia or NumPy. Existing files are preserved.
"""
function save_motion(path::AbstractString,env::Env,clip::AbstractMatrix)
    n, frames = env.task.joints,size(clip,2)
    size(clip,1) == SM.state_dim(env.task) && frames >= 2 ||
        throw(DimensionMismatch("invalid state dimension or too few frames"))
    x = Matrix{Float32}(clip)
    all(isfinite,x) || throw(ArgumentError("nonfinite motion values"))
    for q in eachcol(view(x,4:7,:))
        isapprox(norm(q),1;atol=1e-5) || throw(ArgumentError("expected unit root quaternions"))
    end
    names = env.joint_names
    all(s -> isvalid(s) && !occursin('\0',s),names) || throw(ArgumentError("invalid joint names"))
    width = maximum(ncodeunits,names)
    labels = zeros(UInt8,width,n)
    for (j,name) in pairs(names)
        labels[1:ncodeunits(name),j] .= codeunits(name)
    end
    (ispath(path) || islink(path)) && throw(ArgumentError("choose a fresh output file"))
    dir = dirname(abspath(path))
    mkpath(dir)
    mktempdir(dir) do tmp
        file = joinpath(tmp,"clip.npz")
        ZA.ZipWriter(file) do io
            hz = inv(Float64(env.task.dt))
            # Restore an exact integer sampling rate when converting that
            # rate back to a Float32 timestep reproduces the model's dt.
            nominal = round(hz)
            fps = nominal > 0 && inv(Float32(nominal)) == env.task.dt ? nominal : hz
            _write_array(io,"fps","<f8",(),htol(fps))
            _write_array(io,"joint_names","|S$width",(n,),labels)
            for (name,rows) in (("root_pos_w",1:3),("root_quat_w",4:7),("joint_pos",8:7+n),
                ("root_lin_vel_w",8+n:10+n),("root_ang_vel_w",11+n:13+n),("joint_vel",14+n:13+2n))
                _write_array(io,name,"<f4",(frames,length(rows)),htol.(x[rows,:]))
            end
        end
        mv(file,path)
    end
    return path
end
