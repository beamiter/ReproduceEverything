# Official Parkour16 and PHP5 NPZ recordings. Only joint_names needs a
# non-numeric NPY decoder. It is a fixed-width Unicode vector, never pickle.
function _clip_names(data)
    io = IOBuffer(data)
    read(io,6) == UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59] ||
        throw(ArgumentError("invalid joint_names NPY"))
    major, minor = read(io,UInt8), read(io,UInt8)
    major in 1:3 && minor == 0 || throw(ArgumentError("unsupported NPY version"))
    n = major == 1 ? ltoh(read(io,UInt16)) : ltoh(read(io,UInt32))
    n <= bytesavailable(io) || throw(ArgumentError("truncated NPY header"))
    header = String(read(io,n))
    m = match(r"'descr'\s*:\s*'<U(\d+)'",header)
    !isnothing(m) && occursin(r"'shape'\s*:\s*\(\s*29\s*,\s*\)",header) ||
        throw(ArgumentError("expected 29 little-endian Unicode joint names"))
    width = parse(Int,only(m.captures))
    0 < width <= 256 && bytesavailable(io) == 29*4*width ||
        throw(ArgumentError("invalid joint_names payload"))
    names = map(1:29) do _
        codes = ltoh.(read!(io,Vector{UInt32}(undef,width)))
        last = findlast(!iszero,codes)
        isnothing(last) && throw(ArgumentError("empty joint name"))
        transcode(String,codes[1:last])
    end
    allunique(names) || throw(ArgumentError("duplicate joint names"))
    return names
end

function _clip_array(archive,key)
    buf = ZipArchives.zip_readentry(archive,key*".npy")
    data = NPZ.npzreadarray(IOBuffer(buf))
    data isa AbstractArray{<:Real} && all(isfinite,data) ||
        throw(ArgumentError("invalid numeric field $key"))
    return data
end

function _clip_matrix(archive,key,width,n)
    data = _clip_array(archive,key)
    size(data) == (n,width) || throw(DimensionMismatch("expected $key with shape ($n,$width)"))
    return permutedims(data)
end

# The evaluator joins visits interrupted by no more than "gap" empty
# frames. Include every box visited within the span, including repeats.
function _clip_obstacles(positions,boxes,gap)
    n = size(positions,2)
    path(i) = SVector(positions[1,i],positions[2,i])
    half = max(gap÷2,1)
    function obstacle(a,b,visited)
        after = min(n,b+1)
        heading = path(min(n,after+half)) - path(max(1,after-half))
        norm(heading) < 1e-3 && (heading = path(after)-path(a))
        return (first=a-1,last=b-1,boxes=findall(visited) .- 1,
                exit=path(after),heading=heading/max(norm(heading),1e-6))
    end
    result = NamedTuple[]
    visited = falses(length(boxes))
    a = b = 0
    for i in 1:n, j in eachindex(boxes)
        _over_box(positions[1,i],positions[2,i],boxes[j]) || continue
        if b > 0 && i-b > gap+1
            push!(result,obstacle(a,b,visited))
            fill!(visited,false)
            a = 0
        end
        a == 0 && (a=i)
        visited[j] = true
        b = i
    end
    b > 0 && push!(result,obstacle(a,b,visited))
    return result
end

function _clip_route(positions,directions)
    n = size(positions,2)
    path_mm = zeros(Int,2n)
    heading_e4 = zeros(Int,n)
    commands = NTuple{2,Int}[]
    px = py = ph = 0
    for t in 1:n
        x, y = round(Int,1000*positions[1,t]), round(Int,1000*positions[2,t])
        w, qx, qy, qz = @view positions[4:7,t]
        yaw = atan(2*(w*qz+qx*qy),1-2*(qy*qy+qz*qz))
        heading = round(Int,10000*yaw)
        path_mm[2t-1],path_mm[2t],heading_e4[t] = x-px,y-py,heading-ph
        px,py,ph = x,y,heading
        direction = @view directions[:,t]
        count(isone,direction) == 1 && count(iszero,direction) == 14 ||
            throw(ArgumentError("expected one active direction per frame"))
        id = argmax(direction)-1
        if isempty(commands) || commands[end][1] != id
            push!(commands,(id,1))
        else
            commands[end] = (id,commands[end][2]+1)
        end
    end
    return (;path_mm,heading_e4,commands)
end

"""
    load_clip(path, meta; variant=8)

Read a 50 Hz G1 Parkour16 or PHP5 NPZ directly into a playable course.
Variants are zero-based, 0–7 for training and 8–9 for evaluation. The
returned positions (36×T) and velocities (35×T) follow MuJoCo order.
Angular velocity is in the pelvis frame. Directions are 15×T one-hot
commands. Only the commander's compressed route is quantized.
"""
function load_clip(path::AbstractString,meta;variant::Integer=8)
    0 <= variant < 10 || throw(ArgumentError("terrain variant must be in 0:9"))
    archive = ZipArchives.ZipReader(read(path))
    entries = ZipArchives.zip_names(archive)
    allunique(entries) || throw(ArgumentError("duplicate clip entries"))
    names = _clip_names(ZipArchives.zip_readentry(archive,"joint_names.npy"))
    length(meta.joint_names)==29 && Set(names)==Set(meta.joint_names) ||
        throw(ArgumentError("clip and model joint names differ"))
    order = [findfirst(==(name),names)::Int for name in meta.joint_names]
    fps = only(_clip_array(archive,"fps"))
    fps == 50 && fps*meta.control_dt ≈ 1 || throw(ArgumentError("expected a 50 Hz clip and controller"))
    roots = _clip_array(archive,"root_pos_w")
    frames = size(roots,1)
    frames > 0 && size(roots)==(frames,3) || throw(DimensionMismatch("invalid root_pos_w"))
    positions = Matrix{Float64}(undef,36,frames)
    velocities = Matrix{Float64}(undef,35,frames)
    positions[1:3,:] .= transpose(roots)
    positions[4:7,:] .= _clip_matrix(archive,"root_quat_w",4,frames)
    velocities[1:3,:] .= _clip_matrix(archive,"root_lin_vel_w",3,frames)
    ω = _clip_matrix(archive,"root_ang_vel_w",3,frames)
    for t in 1:frames
        q = SVector{4,Float64}(@view positions[4:7,t])
        abs(norm(q)-1) < 1e-4 || throw(ArgumentError("invalid pelvis quaternion"))
        # MuJoCo free joints use global translation and local rotation rates.
        v = SVector{3,Float64}(@view ω[:,t])
        u = SVector(q[2],q[3],q[4])
        velocities[4:6,t] .= v + (2/dot(q,q))*cross(u,cross(u,v)-q[1]*v)
    end
    positions[8:36,:] .= _clip_matrix(archive,"joint_pos",29,frames)[order,:]
    velocities[7:35,:] .= _clip_matrix(archive,"joint_vel",29,frames)[order,:]
    directions = Float32.(_clip_matrix(archive,"vel_cmd",15,frames))
    raw = _clip_array(archive,"terrain_boxes")
    size(raw) == (size(raw,1),10,10) || throw(DimensionMismatch("invalid terrain_boxes"))
    boxes = [Float64.(raw[i,variant+1,:]) for i in axes(raw,1)]
    obstacles = _clip_obstacles(positions,boxes,round(Int,0.5*fps))
    route = _clip_route(positions,directions)
    return (; name=splitext(basename(path))[1],frames,variant,boxes,
            qpos=positions[:,1],qvel=velocities[:,1],route...,obstacles,
            var"end"=positions[1:3,end],positions,velocities,directions)
end
