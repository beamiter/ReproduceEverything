"""
A flat-ground policy trained by episodic return maximization in MuJoCo.
Commands 0 and 1 select balance and forward walking. Each robot owns its
oscillator. Player.reset! clears it, including the initial settling interval.
The policy observes only the current proprioceptive reading and command.
"""
mutable struct GaitPolicy
    const standing::StandingPolicy
    const neutral::Vector{Float64}
    const pose::Vector{Float64}
    const weights::Vector{Float64}
    phase::Float64
    ramp::Int
    age::Int

    function GaitPolicy(standing,neutral,pose,weights)
        length(weights)==39 && length(pose)==length(neutral)==29 ||
            throw(DimensionMismatch("expected 39 gait parameters and 29 joints"))
        all(isfinite,weights) || throw(ArgumentError("invalid gait parameters"))
        new(standing,copy(neutral),copy(pose),copy(weights),0.,0,0)
    end
end

function reset!(p::GaitPolicy)
    p.phase = 0.
    p.ramp = p.age = 0
    p
end
_reset_policy!(p::GaitPolicy) = reset!(p)

# The first 29 parameters control the periodic targets, gait frequency and
# feedback gains. The last 10 add phase-dependent lateral stabilization.
function _gait_targets(p,obs,w,phase)
    o, ref, k = obs,p.standing.reference,p.weights
    kp,kd,hp,hd,rp,rd,bias = p.standing.gains
    tilt = o[1]-ref[1]
    pitch = tilt + 0.5*(o[7]+o[13]-ref[7]-ref[13]) + 0.25*(o[10]+o[16]-ref[10]-ref[16])
    rate = o[5]+0.5*(o[36]+o[42])+0.25*(o[39]+o[45])
    roll = -o[2]+0.5*(o[8]+o[14])
    rollrate = o[4]+0.5*(o[37]+o[43])
    ankle = clamp(bias+(kp+w*k[24])*pitch+(kd+w*k[25])*rate,-0.60,0.60)
    lateral = clamp((rp+w*k[26])*roll+(rd+w*k[27])*rollrate,-0.45,0.45)
    hip = clamp((hp+w*k[28])*tilt+(hd+w*k[29])*o[5],-0.30,0.30)
    sn,cs = sincos(phase)
    targets = copy(p.pose)
    for (b,side) in ((0,1),(6,-1))
        # Half-wave terms allow different swing and support profiles.
        u,v = side*sn,side*cs
        a,c = max(0.,u),max(0.,v)
        catch_roll = clamp((k[30]+k[31]*u+k[32]*v)*roll +
            (k[33]+k[34]*u+k[35]*v)*rollrate + k[36]*o[2]+k[37]*o[4],-0.25,0.25)
        targets[b+1] += hip+w*(k[9]*v+k[10]*u+k[16]*c+k[17]*a+k[22])
        targets[b+2] += w*(k[6]*cs+k[7]*sn+side*k[8]+catch_roll)
        targets[b+3] += w*(k[20]*cs+k[21]*sn)
        targets[b+4] += w*(k[11]*v+k[12]*u+k[13]+k[18]*c+k[19]*a)
        targets[b+5] += ankle+w*(k[1]+k[2]*v+k[3]*u+k[14]*c+k[15]*a)
        targets[b+6] += lateral+w*(k[4]*cs+k[5]*sn+k[38]*o[2]+k[39]*o[4])
    end
    targets
end

# Let foot contacts settle after an arbitrary reset. The ramp then follows
# the current command only. No future stop time is supplied to the controller.
function _gait_step!(p,obs,command)
    walking = command==1 && p.age>=36
    p.age += 1
    p.ramp = clamp(p.ramp + (walking ? 1 : -1),0,15)
    w = walking ? p.ramp/15 : 1+(p.ramp-15)/15
    targets = _gait_targets(p,obs,w,p.phase)
    p.phase = p.ramp == 0 ? 0. : p.phase+2π/32*(1+p.weights[23])
    targets,w
end

"""Advance the policy by one 20 ms control period and return 29 raw actions."""
function gait_action!(p::GaitPolicy,obs::AbstractVector,command::Integer)
    length(obs)==93 || throw(DimensionMismatch("expected 93 observations"))
    command in (0,1) || throw(ArgumentError("gait supports stand (0) or forward (1)"))
    all(isfinite,obs) || throw(ArgumentError("nonfinite gait observation"))
    targets,_ = _gait_step!(p,obs,command)
    (targets .- p.neutral) ./ p.standing.scale
end

function policy_action(p::GaitPolicy,history::AbstractMatrix,depth::AbstractVector,command::Integer)
    size(history)==(93,10) || throw(DimensionMismatch("expected 93 × 10 history"))
    gait_action!(p,view(history,:,10),command)
end

const _GAIT_FORMAT = "SuperVisualMimic.GaitPolicy.v1"

function _gait_vector(data,name,n)
    x = get(data,name,nothing)
    x isa AbstractVector && length(x) == n ||
        throw(ArgumentError("expected $n values for gait field $name"))
    all(v->v isa Real && !(v isa Bool) && isfinite(v),x) ||
        throw(ArgumentError("expected finite numbers for gait field $name"))
    Vector{Float64}(x)
end

function _gait_parameters(data)
    data isa Union{NamedTuple,JSON3.Object} && get(data,:format,nothing) == _GAIT_FORMAT ||
        throw(ArgumentError("unsupported G1 gait format"))
    s = get(data,:standing,nothing)
    s isa Union{NamedTuple,JSON3.Object} || throw(ArgumentError("missing standing parameters"))
    scale = _gait_vector(s,:scale,29)
    all(>(0),scale) || throw(ArgumentError("expected positive G1 action scales"))
    standing = (base_action=_gait_vector(s,:base_action,29),reference=_gait_vector(s,:reference,93),
                scale=scale,gains=_gait_vector(s,:gains,7))
    (;format=_GAIT_FORMAT,standing,neutral=_gait_vector(data,:neutral,29),
      pose=_gait_vector(data,:pose,29),weights=_gait_vector(data,:weights,39))
end

"""Export just the fitted G1 parameters to JSON, omitting oscillator and episode state."""
function save_gait(path::AbstractString,p::GaitPolicy)
    s = p.standing
    standing = (;s.base_action,s.reference,s.scale,s.gains)
    data = _gait_parameters((;format=_GAIT_FORMAT,standing,p.neutral,p.pose,p.weights))
    mktemp(mkpath(dirname(abspath(path)))) do file,io
        println(io,JSON3.write(data))
        close(io)
        Base.Filesystem.rename(file,path)
    end
    path
end

"""Read a versioned gait JSON file or stream and start with a fresh oscillator."""
function load_gait(io::IO)
    data = _gait_parameters(JSON3.read(read(io);numbertype=Float64))
    s = data.standing
    standing = StandingPolicy(s.base_action,s.reference,s.scale,s.gains)
    GaitPolicy(standing,data.neutral,data.pose,data.weights)
end
load_gait(path::AbstractString) = open(load_gait,path)
