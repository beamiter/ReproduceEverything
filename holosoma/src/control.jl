const G1_HOME = [repeat([-.312,0,0,.669,-.363,0],2); zeros(3);
                 .2;.2;0;.6;0;0;0; .2;-.2;0;.6;0;0;0]
const T1_HOME = [0.;0; .2;-1.35;0;-.5;0;0;0; .2;1.35;0;.5;0;0;0; 0;
                 repeat([-.2,0,0,.4,-.25,0],2)]
const WBT_SCALE = let
    a,b,c,d = 0.547546465219f0,0.350661466378f0,0.438577313919f0,0.074500870329f0
    [repeat([a,b,a,b,c,c],2); a;c;c; repeat([c,c,c,c,c,d,d],2)]
end
home(p::Policy) = copy(p.robot == :g1 ? G1_HOME : T1_HOME)
const ZERO_CMD = (0.,0.,0.)

function _rotation(q)
    n = norm(q)
    isfinite(n) && n > 1e-10 || throw(ArgumentError("invalid quaternion"))
    w,x,y,z = q ./ n
    [1-2(y*y+z*z) 2(x*y-w*z) 2(x*z+w*y)
     2(x*y+w*z) 1-2(x*x+z*z) 2(y*z-w*x)
     2(x*z-w*y) 2(y*z+w*x) 1-2(x*x+y*y)]
end
_rz(z) = [cos(z) -sin(z) 0; sin(z) cos(z) 0; 0 0 1]
_ry(y) = [cos(y) 0 sin(y); 0 1 0; -sin(y) 0 cos(y)]
_rx(x) = [1 0 0; 0 cos(x) -sin(x); 0 sin(x) cos(x)]
_yaw(R) = atan(R[2,1],R[1,1])
_torso(s) = _rotation(s[4:7])*_rz(s[20])*_rx(s[21])*_ry(s[22])
_ref_rot(p,k) = _rotation(Float64.(p.clip[[65,62,63,64],k]))
function _check(s,n)
    length(s) == n || throw(DimensionMismatch("expected $n entries"))
    all(isfinite,s) || throw(ArgumentError("nonfinite input"))
end

"""One independent stream of actions, gait phase and motion-clock history."""
mutable struct Controller
    policy::Policy
    last::Vector{Float32}
    tick::Int
    start_frame::Int
    phase::Int
    yaw_delta::Float64
end
function Controller(p::Policy;start_frame=0)
    reset!(Controller(p,zeros(Float32,29),0,0,0,0.);start_frame)
end
function reset!(c::Controller;start_frame::Integer=0)
    0 <= start_frame < max(1,size(c.policy.clip,2)) || throw(ArgumentError("invalid start frame"))
    c.start_frame = start_frame
    fill!(c.last,0)
    c.tick = c.phase = 0
    c.yaw_delta = 0.
    c
end

# LocomotionPolicy first updates the phase and then consumes sensor data.
# A standing command holds both legs at pi. The first moving sample restarts at 0,pi.
function _phase(c,cmd)
    hypot(cmd[1],cmd[2]) < 0.01 && abs(cmd[3]) < 0.01 && return -1
    mod(c.phase+1,50)
end
# The motion outputs of ONNX call t become the *next* actor observation.
_frame(c) = min(c.start_frame + max(1,c.tick),size(c.policy.clip,2))
_offset(c,s) = c.tick == 0 ? _yaw(_torso(s)) - _yaw(_ref_rot(c.policy,c.start_frame+1)) : c.yaw_delta

"""Build the next sorted actor input without modifying history. s = [qpos; qvel] in MJCF order."""
function observe(c::Controller,s::AbstractVector,cmd=ZERO_CMD)
    _check(s,71)
    _check(cmd,3)
    p = c.policy
    q = s[8:36] .- home(p)
    ω, dq = s[40:42], s[43:71]
    if tracking(p)
        all(iszero,cmd) || throw(ArgumentError("dance uses the embedded reference, not velocity commands"))
        k = _frame(c)
        R = _torso(s)' * _rz(_offset(c,s)) * _ref_rot(p,k)
        return Float32[c.last;ω;q;dq;p.clip[1:58,k];vec(permutedims(R[:,1:2]))]
    end
    g = -_rotation(s[4:7])[3,:]
    j = _phase(c,cmd)
    α = j == -1 ? π : (2π/50)*j
    β = j == -1 ? π : α+π
    av,vel = p.robot == :g1 ? (.25,.05) : (1.,.1)
    Float32[c.last;ω.*av;cmd[3];cmd[1];cmd[2];cos(α);cos(β);q;dq.*vel;g;sin(α);sin(β)]
end

# The FastSAC dance export lacks action_scale metadata. Its C++ launch
# instructions explicitly select 1.0 instead of the legacy per-joint fallback.
_action_scale(p) = tracking(p) ? (p.sac ? 1f0 : WBT_SCALE) : 0.25f0

function _apply!(c,s,cmd,raw)
    _check(raw,29)
    p = c.policy
    a = clamp.(Float32.(raw),-100f0,100f0)
    if tracking(p)
        c.yaw_delta = _offset(c,s)
    else
        c.phase = _phase(c,cmd)
    end
    c.last .= a
    c.tick += 1
    (action=a, target=home(p) .+ a .* _action_scale(p))
end

"""Evaluate one 50 Hz tick. Return raw observations, clipped actions and PD targets."""
function control!(c::Controller,s::AbstractVector,cmd=ZERO_CMD)
    obs = observe(c,s,cmd)
    out = _apply!(c,s,cmd,predict(c.policy,obs))
    (;obs,out...)
end
