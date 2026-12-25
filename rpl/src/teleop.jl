# Pelvis-frame kinematics from amazon-far/RPL 1ca0250, g1_29dof.urdf.
# The three waist joints are locked at zero. Each forearm point is attached
# directly to the elbow, so the three wrist angles never enter the solve.
_arm_rx(a) = [1. 0 0; 0 cos(a) -sin(a); 0 sin(a) cos(a)]
_arm_ry(a) = [cos(a) 0 sin(a); 0 1. 0; -sin(a) 0 cos(a)]
_arm_rz(a) = [cos(a) -sin(a) 0; sin(a) cos(a) 0; 0 0 1.]

function _arm_fk(q,side)
    s = side # +1 left, -1 right
    pitch = [0.0039563-0.0039635,s == 1 ? 0.10022 : -0.10021,0.035+0.019+0.23778]
    r0 = _arm_rz(-s*0.00019159) * _arm_ry(5.4949e-5) * _arm_rx(s*0.27931)
    r1 = r0 * _arm_ry(q[1])
    roll = pitch + r1 * [0,0.038s,-0.013831]
    r2 = r1 * _arm_rx(q[2]-0.27925s)
    yaw = roll + r2 * [0,0.00624s,-0.1032]
    r3 = r2 * _arm_rz(q[3])
    elbow = yaw + r3 * [0.015783,0,-0.080518]
    tip = elbow + (r3 * _arm_ry(q[4])) * [0.35,-0.075s,0]
    axes = (r0[:,2],r1[:,1],r2[:,3],r3[:,2])
    origins = (pitch,roll,yaw,elbow)
    jac = hcat(ntuple(i -> cross(axes[i],tip-origins[i]),4)...)
    return (; tip,axes,jac)
end

function _arm_vector(values,n)
    length(values) == n || throw(DimensionMismatch("expected $n coordinates"))
    v = collect(Float64,values)
    size(v) == (n,) && all(isfinite,v) || throw(ArgumentError("invalid arm coordinates"))
    return v
end

"""Pelvis-frame positions of the two FALCON hand points for 14 upper-body angles."""
function hand_positions(upper)
    q = _arm_vector(upper,14)
    return (; left=_arm_fk(q[1:4],1).tip, right=_arm_fk(q[8:11],-1).tip)
end

# The two arms have separate position errors and regularizers. Each is a
# four-dimensional box-constrained problem. The last term pulls toward the
# measured pose on this tick, regardless of the previous IK result.
function _solve_arm(current,target,side,max_iter)
    lo = [-3.0892,side == 1 ? -1.5882 : -2.2515,-2.618,-1.0472]
    hi = [ 2.6704,side == 1 ?  2.2515 :  1.5882, 2.618, 2.0944]
    loss(q,e) = 50 * sum(abs2,e) + 0.02 * sum(abs2,q) + 0.1 * sum(abs2,q-current)
    q = clamp.(current,lo,hi)
    for _ in 1:max_iter
        (;tip,axes,jac) = _arm_fk(q,side)
        e = tip - target
        g = 50 .* (jac' * e) + 0.12 .* q - 0.1 .* current # half gradient
        norm(q-clamp.(q-g,lo,hi),Inf) <= 1e-7 && return q,true
        free = [i for i in 1:4 if !(q[i]==lo[i] && g[i]>0 || q[i]==hi[i] && g[i]<0)]
        # d²tip / dqi dqj = axis_i × J_j for i ≤ j. Fall back to the
        # regularized Gauss-Newton step when the curvature is indefinite.
        approx = 50 .* (jac' * jac) + 0.12I
        h = copy(approx)
        for j in 1:4, i in 1:j
            h[i,j] += 50 * dot(e,cross(axes[i],jac[:,j]))
        end
        block = Symmetric(h[free,free])
        step = zeros(4)
        step[free] = (isposdef(block) ? block : approx[free,free]) \ (-g[free])
        dot(g,clamp.(q+step,lo,hi)-q) < 0 || (step = -g)
        value = loss(q,e)
        accepted = false
        for _ in 1:25
            trial = clamp.(q+step,lo,hi)
            if loss(trial,_arm_fk(trial,side).tip-target) <= value + 2e-4 * dot(g,trial-q)
                q = trial
                accepted = true
                break
            end
            step .*= 0.5
        end
        accepted || break
    end
    return q,false
end

"""State of the 30 Hz G1 translation-only IK and its distinct-sample filter."""
mutable struct ArmIK
    left::Vector{Float64}
    right::Vector{Float64}
    samples::Vector{Vector{Float64}}
    converged::Bool
end
ArmIK(left=(0.30,0.13,0.08),right=(0.30,-0.13,0.08)) =
    ArmIK(_arm_vector(left,3),_arm_vector(right,3),Vector{Float64}[],false)

function _filter_arms!(ik,q)
    samples = ik.samples
    if isempty(samples) || first(samples) != q
        pushfirst!(samples,copy(q))
        length(samples) > 4 && pop!(samples)
    end
    length(samples) < 4 && return first(samples)
    return sum(w .* x for (w,x) in zip((0.4,0.3,0.2,0.1),samples))
end

"""Solve both arms for targets in metres, starting from the measured 14 angles.
The 14 reference angles have zero wrists. On failure, hold the measured active
joints and set `ik.converged=false`. Uses the FALCON objective and a native
projected Newton solver, so results can differ from the upstream IPOPT solve."""
function solve_arms!(ik::ArmIK,left,right,upper; max_iter::Int=50)
    max_iter > 0 || throw(ArgumentError("expected a positive iteration limit"))
    q = _arm_vector(upper,14)
    l,r = _arm_vector(left,3),_arm_vector(right,3)
    ik.left .= 0.98 .* ik.left .+ 0.02 .* l
    ik.right .= 0.98 .* ik.right .+ 0.02 .* r
    a,ok1 = _solve_arm(q[1:4],ik.left,1,max_iter)
    b,ok2 = _solve_arm(q[8:11],ik.right,-1,max_iter)
    ik.converged = ok1 && ok2
    angles = _filter_arms!(ik,[a;b])
    result = zeros(Float32,14)
    active = [1,2,3,4,8,9,10,11]
    result[active] .= ik.converged ? angles : q[active]
    return result
end

# Labels match rpl_sim2sim/policy.py and the wireless-controller bridge.
const FALCON_JOYSTICK_COMMANDS = Dict(
    "start"=>:start, "B+Y"=>:stop, "A+X"=>:init, "R2"=>:toggle, "L2"=>:zero,
    "Y+left"=>:kp_down, "Y+right"=>:kp_up, "A+left"=>:kp_fine_down, "A+right"=>:kp_fine_up,
    "A+Y"=>:kp_reset, "A+B"=>:kp_reset, "B+up"=>:higher, "B+down"=>:lower,
    "Y+up"=>:pitch_up, "select+up"=>:pitch_up, "Y+down"=>:pitch_down, "select+down"=>:pitch_down,
    "select+left"=>:yaw_left, "select+right"=>:yaw_right,
    "A+up"=>:faster, "A+down"=>:slower, "L1+R1"=>:fixed,
    "R1+up"=>:ee_forward, "R1+down"=>:ee_back, "R1+left"=>:ee_out, "R1+right"=>:ee_in,
    "X+up"=>:ee_up, "X+down"=>:ee_down)
const _EE_STEPS = Dict(:ee_forward=>(1,0.05), :ee_back=>(1,-0.05), :ee_out=>(2,0.02),
                       :ee_in=>(2,-0.02), :ee_up=>(3,0.05), :ee_down=>(3,-0.05))

"""Joystick command state. `mode` (:stopped, :init or :active) and `kp_level`
are signals for the caller. The input adapter never drives hardware."""
Base.@kwdef mutable struct Teleop
    mode::Symbol = :stopped
    kp_level::Float64 = 1.0
    walking::Bool = false
    height::Float64 = 0.75
    waist::Vector{Float64} = zeros(3)
    vx::Float64 = 0.0
    yaw_rate::Float64 = 0.0
    fixed::Bool = false
    fixed_x::Float64 = 0.0
    ik::ArmIK = ArmIK()
    left::Vector{Float64} = copy(ik.left)
    right::Vector{Float64} = copy(ik.right)
    upper::Vector{Float32} = zeros(Float32,14)
    phase::Int = 0
    held::Set{String} = Set{String}()
end

"""Apply a single press, e.g. `button!(pad,"R2")`. Supply the observation
history to re-phase the depth stream on the init chord."""
function button!(p::Teleop,key; history=nothing)
    cmd = get(FALCON_JOYSTICK_COMMANDS,key,nothing)
    isnothing(cmd) && throw(ArgumentError("unknown controller button"))
    if cmd in (:start,:stop,:init)
        p.mode = cmd === :start ? :active : cmd === :stop ? :stopped : :init
        cmd === :init && !isnothing(history) && reset_history!(history)
    elseif cmd === :toggle
        p.walking = !p.walking
        if p.walking
            p.height = 0.75
        else
            p.vx = p.yaw_rate = 0
        end
    elseif cmd === :zero
        p.vx = p.yaw_rate = 0
    elseif cmd === :kp_reset
        p.kp_level = 1
    elseif cmd in (:kp_up,:kp_down,:kp_fine_up,:kp_fine_down)
        p.kp_level += (cmd in (:kp_up,:kp_down) ? 0.1 : 0.01) * (cmd in (:kp_up,:kp_fine_up) ? 1 : -1)
    elseif haskey(_EE_STEPS,cmd)
        i,delta = _EE_STEPS[cmd]
        p.left[i] += delta
        p.right[i] += i == 2 ? -delta : delta
    else
        if cmd in (:higher,:lower)
            p.height += cmd === :higher ? 0.1 : -0.1
        elseif cmd in (:pitch_up,:pitch_down)
            p.waist[3] += cmd === :pitch_up ? -0.05 : 0.05
        elseif cmd in (:yaw_left,:yaw_right)
            p.waist[1] += cmd === :yaw_left ? -0.1 : 0.1
        elseif cmd in (:faster,:slower)
            p.fixed_x += cmd === :faster ? 0.1 : -0.1
        elseif cmd === :fixed
            p.fixed = !p.fixed
        end
        p.fixed && (p.vx = p.fixed_x)
    end
    return cmd
end

# A deterministic 30 Hz solver clock at 50 Hz, using the latest measurements
# and holding the previous solution between invocations.
function _teleop_command!(p,upper)
    q = _arm_vector(upper,14)
    p.phase += 30
    if p.phase >= 50
        p.phase -= 50
        p.upper .= solve_arms!(p.ik,p.left,p.right,q)
    end
    return Command(; vx=p.vx,yaw_rate=p.yaw_rate,stand=p.walking,height=p.height,
                   waist=p.waist,upper=p.upper)
end

"""Advance by one 50 Hz tick with a velocity event. The FALCON joystick
ignores lateral velocity and allows fixed forward speed even when standing."""
function teleop_step!(p::Teleop,upper; vx=0,vy=0,yaw_rate=0)
    all(isfinite,(vx,vy,yaw_rate)) || throw(ArgumentError("nonfinite joystick command"))
    p.vx = p.fixed ? p.fixed_x : p.walking ? vx : 0
    p.yaw_rate = p.walking ? yaw_rate : 0
    return _teleop_command!(p,upper)
end

"""Poll a single wireless message. Chords fire once until release and
suspend stick updates. With no chord, apply a 0.1 dead zone to each axis."""
function gamepad_step!(p::Teleop,upper; key="",lx=0,ly=0,rx=0,history=nothing)
    if isempty(key)
        empty!(p.held)
        dead(v) = abs(v) > 0.1 ? v : 0
        return teleop_step!(p,upper;vx=dead(ly),vy=-dead(lx),yaw_rate=-dead(rx))
    end
    if !(key in p.held)
        haskey(FALCON_JOYSTICK_COMMANDS,key) && button!(p,key;history)
        push!(p.held,key)
    end
    return _teleop_command!(p,upper)
end
