export from_mujoco, to_mujoco, load_motion, load_store, state_row, reference_state, DT

const DT = 0.02

function _quatmat(u)
    n = norm(u)
    n > 1e-12 && isfinite(n) || throw(ArgumentError("invalid quaternion"))
    w, x, y, z = u ./ n
    [1-2(y*y+z*z) 2(x*y-w*z) 2(x*z+w*y)
     2(x*y+w*z) 1-2(x*x+z*z) 2(y*z-w*x)
     2(x*z-w*y) 2(y*z+w*x) 1-2(x*x+y*y)]
end

function _quaternion(R)
    a,b,c = R[1,1],R[2,2],R[3,3]
    x,y,z = R[3,2]-R[2,3],R[1,3]-R[3,1],R[2,1]-R[1,2]
    xy,xz,yz = R[1,2]+R[2,1],R[1,3]+R[3,1],R[2,3]+R[3,2]
    if a+b+c > 0
        normalize([1+a+b+c,x,y,z])
    elseif a >= max(b,c)
        normalize([x,1+a-b-c,xy,xz])
    elseif b >= c
        normalize([y,xy,1+b-a-c,yz])
    else
        normalize([z,xz,yz,1+c-a-b])
    end
end

"""MuJoCo free joint qpos and qvel → pelvis state with world-frame angular velocity."""
function from_mujoco(input)
    length(input) == 71 || throw(DimensionMismatch("expected 36 qpos + 35 qvel"))
    x = Vector{Float64}(input)
    all(isfinite,x) || throw(ArgumentError("nonfinite state"))
    R = _quatmat(x[4:7])
    (; p=x[1:3], R, v=x[37:39], w=R*x[40:42], q=x[8:36], qd=x[43:71])
end

to_mujoco(s) = [s.p; _quaternion(s.R); s.q; s.v; s.R'*s.w; s.qd]
state_row(s) = [s.p; vec(permutedims(s.R)); s.v; s.w; s.q; s.qd]

"""Decode one 76-value row of MimicNow's prepared 50 Hz motion store."""
function reference_state(row)
    length(row) == 76 || throw(DimensionMismatch("expected 76 motion columns"))
    x = Vector{Float64}(row)
    all(isfinite,x) || throw(ArgumentError("nonfinite motion"))
    R = permutedims(reshape(x[4:12],3,3))
    norm(R'R-I) < 1e-4 && det(R) > 0 || throw(ArgumentError("not a rotation"))
    (; p=x[1:3], R, v=x[13:15], w=x[16:18], q=x[19:47], qd=x[48:76])
end

export MotionStore

"""Metadata for a prepared 50 Hz library. Only the requested clip enters memory."""
struct MotionStore
    path::String
    names::Vector{String}
    starts::Vector{Int}
    lengths::Vector{Int}
end
Base.length(store::MotionStore) = length(store.names)
function MotionStore(directory::AbstractString)
    meta = JSON3.read(read(joinpath(directory,"library.json"),String))
    names = [String(m.name) for m in meta.motions]
    lengths = [Int(m.resampled_frames) for m in meta.motions]
    starts = cumsum(lengths) - lengths
    !isempty(lengths) && all(>=(2),lengths) && sum(lengths)==meta.num_frames ||
        throw(ArgumentError("inconsistent motion lengths"))
    get(meta,:control_fps,50)==50 && get(meta,:state_width,76)==76 &&
        get(meta,:motion_count,length(names))==length(names) ||
        throw(ArgumentError("expected 50 Hz, 76 columns and a consistent clip count"))
    for (m,start,len) in zip(meta.motions,starts,lengths)
        get(m,:start,start)==start && get(m,:end_inclusive,start+len-1)==start+len-1 ||
            throw(ArgumentError("noncontiguous clip in library"))
    end
    MotionStore(abspath(directory,"states.npy"),names,starts,lengths)
end

"""Read one clip by name or 1-based index. Seek directly to its rows in the C-order store."""
load_store(directory::AbstractString,clip) = MotionStore(directory)[clip]
function Base.getindex(store::MotionStore,clip)
    id = clip isa Integer ? clip : findfirst(==(clip),store.names)
    isnothing(id) && throw(ArgumentError("unknown clip: $clip"))
    checkbounds(store.names,id)
    n = last(store.starts)+last(store.lengths)
    open(store.path) do io
        hdr = NPZ.readheader(io)
        hdr isa NPZ.Header{Float32} && !hdr.fortran_order && hdr.shape == (n,76) ||
            throw(ArgumentError("expected a C-order float32 array of shape ($n,76)"))
        offset = position(io)
        filesize(io) == offset+304n || throw(ArgumentError("motion store size mismatch"))
        seek(io,offset+304store.starts[id])
        buf = read!(io,Matrix{Float32}(undef,76,store.lengths[id]))
        [reference_state(hdr.descr.(row)) for row in eachcol(buf)]
    end
end

# NPZ.jl has no Unicode dtype. Decode only the fixed-width NumPy strings written by Holosoma.
function _joint_names(io)
    read(io,8) == [0x93;codeunits("NUMPY");0x01;0x00] || error("unsupported joint_names header")
    header = String(read(io,ltoh(read(io,UInt16))))
    m = match(r"'descr': '<U(\d+)'",header)
    isnothing(m) && error("expected UTF-32 little-endian joint_names")
    width = parse(Int,m[1])
    1 <= width <= 256 || error("invalid SDK joint name width")
    codes = ltoh.(read!(io,Matrix{UInt32}(undef,width,29)))
    eof(io) || error("expected 29 joint names")
    [join(Char.(filter(!iszero,r))) for r in eachcol(codes)]
end

function _archive(path)
    z = ZipFile.Reader(path)
    try
        names = only(filter(f->f.name=="joint_names.npy",z.files))
        _joint_names(names) == collect(G1_JOINT_NAMES) || error("expected G1 SDK joint order")
        a = npzread(z,["joint_pos","joint_vel","fps"])
        only(a["fps"]) == 50 || error("expected 50 Hz")
        x,v = a["joint_pos"],a["joint_vel"]
        size(x,2) == 36 && size(v) == (size(x,1),35) || error("expected free base qpos and qvel")
        [from_mujoco([x[i,:];v[i,:]]) for i in axes(x,1)]
    finally
        close(z)
    end
end

"""Read a Holosoma rollout JSONL, G1 NPZ, a numeric 76-column NPY, or a prepared clip directory."""
function load_motion(path; clip=1)
    frames = if isdir(path)
        load_store(path,clip)
    elseif endswith(path,".jsonl")
        [from_mujoco(JSON3.read(line).x) for line in eachline(path)]
    elseif endswith(path,".npz")
        _archive(path)
    elseif endswith(path,".npy")
        [reference_state(row) for row in eachrow(npzread(path))]
    else
        throw(ArgumentError("unknown motion format: $path"))
    end
    length(frames) >= 2 || throw(ArgumentError("at least two frames required"))
    frames
end
