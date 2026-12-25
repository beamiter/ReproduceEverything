# amazon-far/RPL 1ca0250, config_values/{command,experiment}.py and
# terms/command.py. Frame interpolation follows Holosoma 91647ee motion_lib.py.

"""Upper-body position and rate samples in motor order, 14 × frames.
FALCON standardizes the timeline to ten seconds and retains the stored
velocities. Use `duration=nothing` to keep the original sample rate."""
struct UpperMotion
    position::Matrix{Float32}
    velocity::Matrix{Float32}
    fps::Float32
    duration::Float32
    function UpperMotion(position,velocity; fps=30,duration=10)
        n = size(position,2)
        size(position) == size(velocity) == (14,n) && n >= 2 ||
            throw(DimensionMismatch("expected 14 rows and at least two frames"))
        seconds = isnothing(duration) ? (n-1)/fps : duration
        0 < Float32(fps) < Inf && 0 < Float32(seconds) < Inf ||
            throw(ArgumentError("invalid motion timing"))
        m = new(position,velocity,fps,seconds)
        all(isfinite,m.position) && all(isfinite,m.velocity) ||
            throw(ArgumentError("nonfinite arm reference"))
        return m
    end
end

# Narrow NPY reader for the released ACCAD archives. Only little-endian,
# numeric, C-order arrays are accepted, without evaluating Python metadata.
function _motion_array(z,name,width)
    entries = ZipArchives.zip_names(z)
    i = findfirst(==(name*".npy"),entries)
    isnothing(i) && throw(ArgumentError("missing $name"))
    io = IOBuffer(ZipArchives.zip_readentry(z,i))
    read(io,6) == UInt8[0x93,0x4e,0x55,0x4d,0x50,0x59] || throw(ArgumentError("invalid NPY file"))
    version = read(io,UInt8)
    version in (1,2,3) && read(io,UInt8) == 0 || throw(ArgumentError("unsupported NPY version"))
    bytes = Int(version == 1 ? ltoh(read(io,UInt16)) : ltoh(read(io,UInt32)))
    bytes <= bytesavailable(io) || throw(ArgumentError("truncated NPY header"))
    header = String(read(io,bytes))
    occursin(r"'fortran_order'\s*:\s*False",header) || throw(ArgumentError("expected C array order"))
    if name == "fps"
        occursin(r"'descr'\s*:\s*'<i8'",header) && occursin(r"'shape'\s*:\s*\(1,\s*\)",header) &&
            bytesavailable(io) == 8 || throw(ArgumentError("expected one Int64 sample rate"))
        return ltoh(read(io,Int64))
    end
    shape = match(r"'shape'\s*:\s*\((\d+),\s*(\d+)\s*\)",header)
    !isnothing(shape) && occursin(r"'descr'\s*:\s*'<f4'",header) ||
        throw(ArgumentError("expected a Float32 motion matrix"))
    n,cols = parse.(Int,shape.captures)
    cols == width && divrem(bytesavailable(io),4cols) == (n,0) ||
        throw(ArgumentError("inconsistent $name shape"))
    # Root pose/velocity (7/6) and 15 lower-body joints precede the arms.
    raw = reinterpret(Float32,ltoh.(reinterpret(UInt32,read(io))))
    return reshape(raw,cols,n)[end-13:end,:]
end

"""Read a FALCON ACCAD NPZ file, preserving the last fourteen motor channels."""
function load_upper_motion(path; duration=10)
    z = ZipArchives.ZipReader(read(path))
    allunique(ZipArchives.zip_names(z)) || throw(ArgumentError("duplicate NPZ entries"))
    fps = _motion_array(z,"fps",1)
    return UpperMotion(_motion_array(z,"joint_pos",36),_motion_array(z,"joint_vel",35);
                       fps,duration)
end

function _motion_at(m,values,t)
    isfinite(t) || throw(ArgumentError("invalid motion time"))
    n = size(values,2)
    phase = clamp(Float32(t)/m.duration,0f0,1f0)
    k = trunc(Int,phase*(n-1))
    k == n-1 && return values[:,n]
    dt = m.duration/(n-1)
    blend = clamp((Float32(t)-k*dt)/dt,0f0,1f0)
    return (1f0-blend) .* values[:,k+1] .+ blend .* values[:,k+2]
end

"""Linearly interpolate at time `t` in seconds. Hold each endpoint outside the clip."""
upper_pose(m::UpperMotion,t) = _motion_at(m,m.position,t)

"""One 50 Hz FALCON command stream. Update `scale` (arm motion),
`waist_scale` and `height_scale` before a reset to follow a curriculum."""
mutable struct CommandSampler{T<:AbstractRNG}
    kind::Symbol
    preset::Symbol
    rng::T
    motion::Union{Nothing,UpperMotion}
    scale::Float32
    waist_scale::Float32
    height_scale::Float32
    episode_seconds::Float32
    start_time::Float32
    frozen::Bool
    frozen_time::Float32
    step::Int
    heading::Float32
    command::Command
end

function CommandSampler(kind::Symbol; rng=Random.default_rng(), preset=:distill, motion=nothing,
                        scale=1, waist_scale=1, height_scale=1, episode_seconds=10)
    preset in (:expert,:distill) || throw(ArgumentError("expected :expert or :distill"))
    kind in (:slopes,:stairs_up,:stairs_down,:stepping_stones_columns) ||
        (preset === :expert && kind in (:slope_up,:slope_down)) ||
        throw(ArgumentError("unsupported command terrain"))
    0 < Float32(episode_seconds) < Inf || throw(ArgumentError("invalid episode duration"))
    s = CommandSampler(kind,preset,rng,motion,Float32(scale),Float32(waist_scale),Float32(height_scale),
                       Float32(episode_seconds),0f0,false,0f0,0,0f0,Command())
    return reset_commands!(s)
end

function _resample_commands!(s)
    all(x -> 0 <= x <= 1,(s.scale,s.waist_scale,s.height_scale)) ||
        throw(ArgumentError("command scales must be in [0,1]"))
    draw() = rand(s.rng,Float32)
    slope = s.kind in (:slopes,:slope_up,:slope_down)
    expert = s.preset === :expert
    p = slope ? 0.4f0 : expert ? 0.3f0 : 0.2f0
    # The speed deadband precedes the terrain mask that removes lateral
    # velocity. The first stance draw can still leave a tapping walker.
    x,y = 2f0*draw()-1f0,2f0*draw()-1f0
    heading = 6.28f0*draw()-3.14f0
    s.heading = s.kind === :stepping_stones_columns ? 0f0 : heading
    first_walk,walking = draw() > p,draw() > p
    vx = first_walk && walking && hypot(x,y) > 0.2f0 ? x : 0f0
    yaw = (2f0*draw()-1f0) * s.waist_scale
    pitch = (2.07f0*draw()-0.5f0) * s.waist_scale
    yaw *= draw() > (expert ? 0.25f0 : 0.1f0)
    pitch *= draw() > 0.25f0
    waist = walking ? (0f0,0f0,0f0) : (yaw,0f0,pitch)
    height = 0.75f0 - 0.3f0*draw()*s.height_scale*(!walking)
    s.command = Command(;vx,stand=walking,waist,height)
    if !isnothing(s.motion)
        s.frozen = draw() < 0.3f0
        s.frozen_time = draw()*s.episode_seconds
    end
    return s
end

"""Start an episode at a random phase, or specify `start_time` in seconds.
For a stepping-stone crossing, supply `crossing_vx` instead. Consume the same
random draws before overriding phase and speed so spawn perturbations match."""
function reset_commands!(s::CommandSampler; start_time=nothing,crossing_vx=nothing)
    if !isnothing(crossing_vx)
        s.kind === :stepping_stones_columns && isnothing(start_time) && 0 < abs(Float32(crossing_vx)) <= 1 ||
            throw(ArgumentError("crossing requires stones, no start_time and 0 < |vx| <= 1"))
    end
    duration = isnothing(s.motion) ? 0f0 : s.motion.duration
    t = isnothing(start_time) ? rand(s.rng,Float32)*duration : Float32(start_time)
    0 <= t <= duration || throw(ArgumentError("invalid start time"))
    s.start_time = t
    s.step = 0
    s.frozen = false
    s.frozen_time = 0f0
    _resample_commands!(s)
    if !isnothing(crossing_vx)
        s.start_time = 0f0
        s.command = Command(;vx=crossing_vx,stand=1)
    end
    return s
end

"""Initial arm state at the start time plus the preceding episode length.
The frozen observation target and lookahead do not affect the reset pose."""
function upper_reset(s::CommandSampler; previous_steps::Integer=0)
    previous_steps >= 0 || throw(ArgumentError("negative episode length"))
    m = s.motion
    isnothing(m) && return (; position=zeros(Float32,14), velocity=zeros(Float32,14))
    t = s.start_time + previous_steps*0.02f0
    return (; position=s.scale .* upper_pose(m,t), velocity=s.scale .* _motion_at(m,m.velocity,t))
end

"""Resolve the next command, given measured pelvis yaw in radians.
Resample every 10 s, track the heading every tick and look one control
step ahead in the arm reference unless this interval has a frozen pose."""
function command_step!(s::CommandSampler,yaw)
    isfinite(Float32(yaw)) || throw(ArgumentError("invalid pelvis yaw"))
    s.step > 0 && s.step % 500 == 0 && _resample_commands!(s)
    c = s.command
    # Holosoma wraps to (-π,π], preserving a positive exact half turn.
    delta = mod(s.heading-Float32(yaw),Float32(2pi))
    delta > Float32(pi) && (delta -= Float32(2pi))
    rate = s.kind === :stepping_stones_columns ? 0f0 : c.stand * clamp(0.5f0*delta,-1f0,1f0)
    t = s.frozen ? s.frozen_time : s.start_time + (s.step+1)*0.02f0
    upper = isnothing(s.motion) ? c.upper : s.scale .* upper_pose(s.motion,t)
    s.step += 1
    return Command(;vx=c.vx,yaw_rate=rate,height=c.height,stand=c.stand,waist=c.waist,upper)
end
