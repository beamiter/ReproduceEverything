# amazon-far/RPL 1ca0250: rpl_training/config_values/{reward,termination}.py,
# terms/reward.py and Holosoma 91647ee's locomotion terms. Each history is
# local to a single simulation stream. Inputs are in the G1 motor order.

"""State needed by the FALCON rewards across consecutive control ticks."""
Base.@kwdef mutable struct RewardHistory
    step::Int = 0
    action::Vector{Float32} = zeros(Float32,29)
    velocity::Vector{Float32} = zeros(Float32,29)
    contacts::Vector{Bool} = fill(false,2)
    air_time::Vector{Float32} = zeros(Float32,2)
    last_air_time::Vector{Float32} = zeros(Float32,2)
    hand_velocity::Matrix{Float32} = zeros(Float32,3,2)
    hand_omega::Matrix{Float32} = zeros(Float32,3,2)
end

function reset_rewards!(h::RewardHistory)
    h.step = 0
    for v in (h.action,h.velocity,h.contacts,h.air_time,h.last_air_time,h.hand_velocity,h.hand_omega)
        fill!(v,0)
    end
    return h
end

function _reward_input(name,x,dims)
    size(x) == dims || throw(DimensionMismatch("$name must have size $dims"))
    all(isfinite,x) || throw(ArgumentError("nonfinite $name"))
    return x
end

function _reward_rotation(rot)
    m = _Rot3(_reward_input("rotation",rot,(3,3)))
    isapprox(transpose(m)*m,I;atol=1e-4) && det(m)>0 || throw(ArgumentError("invalid rotation"))
    return m
end

function _reward_root(x)
    _reward_input("state",x,(71,))
    q = StaticArrays.SVector{4,Float64}(view(x,4:7))
    n = norm(q)
    0 < n < Inf || throw(ArgumentError("invalid pelvis quaternion"))
    w,i,j,k = q/n
    return _Rot3(1-2(j*j+k*k),2(i*j+w*k),2(i*k-w*j),
                 2(i*j-w*k),1-2(i*i+k*k),2(j*k+w*i),
                 2(i*k+w*j),2(j*k-w*i),1-2(i*i+j*j))
end

# FALCON's pelvis height is the mean clearance over 15 points. Each
# sample takes the lower of three adjacent cells. Stones use raw root z
# to avoid treating gaps as a sudden jump in the robot's height.
function _base_clearance(t,x,root)
    t.kind === :stepping_stones_columns && return Float32(x[3])
    # Holosoma's quat_apply_yaw projects the body forward vector onto XY.
    # Dropping quaternion x,y instead mixes roll and pitch into the heading.
    s,c = sincos(_heading_of(root))
    total = 0f0
    z = t.heights
    for a in -1:1, b in -2:2
        i = _gridpoint(x[1]+_CELL*(a*c-b*s),size(z,1))
        j = _gridpoint(x[2]+_CELL*(a*s+b*c),size(z,2))
        total += min(z[i,j],z[i+1,j],z[i,j+1])
    end
    return Float32(x[3])-total/15
end

function _episode_status(t,x,root,step,dt,max_steps,motion_length,motion_start)
    step >= 0 && max_steps > 0 && 0 < dt < Inf && 0 <= motion_start <= motion_length &&
        isfinite(motion_start) || throw(ArgumentError("invalid episode or motion timing"))
    base_height = _base_clearance(t,x,root)
    gravity = max(abs(root[3,1]),abs(root[3,2])) > 0.8
    low_height = base_height < 0.3f0
    timed_out = step >= max_steps
    motion_end = Float32(step)*Float32(dt)+Float32(motion_start) > Float32(motion_length)
    timeout = timed_out || motion_end
    terminated = (gravity || low_height) && !timeout
    reason = timed_out ? :timeout : motion_end ? :motion_end :
             gravity ? :gravity : low_height ? :low_height : :running
    return (; done=terminated || timeout, terminated, timeout, reason, base_height)
end

"""Check the post-step pelvis tilt and height, episode limit and optional clip end.
Timeout takes precedence over falls for FALCON's terminal penalty."""
function termination(t::Terrain,x,step::Integer; dt=0.02,max_steps::Integer=1000,
                     motion_length=Inf,motion_start=0)
    return _episode_status(t,x,_reward_root(x),step,dt,max_steps,motion_length,motion_start)
end

# G1 limits in motor order. Holosoma reduces each position range to 95%
# about its midpoint before evaluating the position-limit terms.
const _REWARD_Q_MIN = Float32[
    -2.5307,-0.5236,-2.7576,-0.087267,-0.87267,-0.2618,
    -2.5307,-2.9671,-2.7576,-0.087267,-0.87267,-0.2618,
    -2.618,-0.52,-0.52,
    -3.0892,-1.5882,-2.618,-1.0472,-1.972222054,-1.61443,-1.61443,
    -3.0892,-2.2515,-2.618,-1.0472,-1.972222054,-1.61443,-1.61443]
const _REWARD_Q_MAX = Float32[
    2.8798,2.9671,2.7576,2.8798,0.5236,0.2618,
    2.8798,0.5236,2.7576,2.8798,0.5236,0.2618,
    2.618,0.52,0.52,
    2.6704,2.2515,2.618,2.0944,1.972222054,1.61443,1.61443,
    2.6704,1.5882,2.618,2.0944,1.972222054,1.61443,1.61443]
const _REWARD_DQ_MAX = Float32[32,20,32,20,30,30,32,20,32,20,30,30,32,30,30,
                                37,37,37,37,37,22,22,37,37,37,37,37,22,22]

function _motor_costs(h,q,dq,tau,action,acc,dt,lower,hm)
    qlimit = dqlimit = taulimit = effort = speed = accel = rate = 0f0
    for i in (lower ? (1:15) : (16:29))
        mid = (_REWARD_Q_MIN[i]+_REWARD_Q_MAX[i])/2
        radius = 0.475f0*(_REWARD_Q_MAX[i]-_REWARD_Q_MIN[i])
        qlimit += max(0f0,abs(q[i]-mid)-radius)
        dqlimit += clamp(abs(dq[i])-_REWARD_DQ_MAX[i],0f0,1f0)
        taulimit += max(0f0,abs(tau[i])-MOTOR_EFFORT[i]*(lower ? 1f0 : 0.9f0))
        rate += abs2(action[i]-h.action[i])
        if !(hm && lower) || i in (4,10)
            effort += abs2(tau[i])
        end
        if !(hm && lower) || i in (1,4,5,6,7,10,11,12)
            speed += abs2(dq[i])
            accel += abs2(hm && acc !== nothing ? acc[i] : (dq[i]-h.velocity[i])/dt)
        end
    end
    return (;qlimit,dqlimit,taulimit,effort,speed,accel,rate)
end

# G1 ankle_roll_link STL convex hull, sampled at the ten longitudinal
# cell centres. Columns are x, min(y) and max(y) on the left foot. The
# right foot mirrors y. Five cell centres lie in each hull cross-section.
const _SOLE_SECTIONS = (
    (-0.055431033,-0.022342866,0.022483230),
    (-0.034610361,-0.030063620,0.030139232),
    (-0.013789689,-0.031958552,0.032040103),
    (0.007030983,-0.033853483,0.033940973),
    (0.027851655,-0.035748414,0.035841843),
    (0.048672327,-0.037506852,0.037605738),
    (0.069492999,-0.037722575,0.037835286),
    (0.090313671,-0.037159320,0.037291611),
    (0.111134343,-0.034518410,0.034636062),
    (0.131955015,-0.024786710,0.024866861))

# Vertical ray used by the HM distillation preset for foothold checks.
# Steep-edge vertex snapping can displace a triangle by one cell.
function _mesh_ground(t,x,y)
    nx,ny = size(t.vertices)
    ix,iy = _gridpoint(x,nx),_gridpoint(y,ny)
    z = -Inf
    for j in max(1,iy-2):min(ny-1,iy+1), i in max(1,ix-2):min(nx-1,ix+1)
        a = t.vertices[i,j]
        u = t.vertices[i+1,j+1]-a
        for p in (t.vertices[i+1,j], t.vertices[i,j+1])
            v = p-a
            jac = u[1]*v[2]-v[1]*u[2]
            abs(jac) > 1e-12 || continue
            s = ((x-a[1])*v[2]-(y-a[2])*v[1])/jac
            r = (u[1]*(y-a[2])-u[2]*(x-a[1]))/jac
            if s >= -1e-9 && r >= -1e-9 && r+s <= 1+1e-9
                z = max(z,a[3]+s*u[3]+r*v[3])
            end
        end
    end
    return isfinite(z) ? z : ground_height(t,x,y)
end

function _unsupported(t,foot,pos,rotation,hm)
    count = 0
    for (x,lo,hi) in _SOLE_SECTIONS, lane in 1:5
        y = (lo+(hi-lo)*(lane-0.5)/5)*(foot == 1 ? 1 : -1)
        point = pos+rotation*_Point3(x,y,0)
        floor_z = hm ? _mesh_ground(t,point[1],point[2]) : ground_height(t,point[1],point[2])
        count += point[3]-floor_z > 0.05f0
    end
    return count/50f0
end

# The two longitudinal offsets in Holosoma's G1 defaults coincide.
# Apply the one-cell dilation of the axis-aligned edge / void masks.
function _foot_edge(t,pos,base)
    h = t.heights
    nx,ny = size(h)
    function nearest(x,n)
        # As in _gridpoint, shift by an integer number of cells to retain
        # the centre tile's rounding, here to the nearest vertex.
        offset = (n-_TILE)÷2
        return 1+offset+round(Int,clamp((x+4)/_CELL,-offset,n-1-offset))
    end
    for y in (0,0.05,-0.05)
        p = pos+base*_Point3(0.025,y,0)
        ix,iy = nearest(p[1],nx),nearest(p[2],ny)
        for i in max(1,ix-1):min(nx,ix+1), j in max(1,iy-1):min(ny,iy+1)
            z = h[i,j]
            z < -0.15f0 && return true
            a = h[max(1,i-1),j]-z > 0.0375
            b = h[min(nx,i+1),j]-z > 0.0375
            c = h[i,max(1,j-1)]-z > 0.0375
            d = h[i,min(ny,j+1)]-z > 0.0375
            (a != b || c != d) && return true
        end
    end
    return false
end

@inline _wrapped_angle(x) = rem2pi(x,RoundNearest)
@inline _heading_of(m) = atan(m[2,1],m[1,1])
@inline _xy_sep(p) = hypot(p[1,1]-p[1,2],p[2,1]-p[2,2])
@inline _xy_norm2(v) = v[1]^2+v[2]^2

function _foot_metrics(t,h,cmd,root,dt,hm,final,level,positions,rotations,velocities,forces,hand_force_z)
    stairs = t.kind in (:stairs_up,:stairs_down)
    stones = t.kind === :stepping_stones_columns
    moving = hypot(cmd.vx,cmd.vy) > 0.1f0
    walk = cmd.stand == 1
    contacts = ntuple(i -> forces !== nothing && forces[3,i] > 1,2)
    filtered = ntuple(i -> contacts[i] || (!hm && h.contacts[i]),2)
    first = ntuple(i -> h.air_time[i]>0 && filtered[i],2)
    duration = ntuple(i -> h.air_time[i]+dt,2)
    last_air = ntuple(i -> first[i] ? duration[i] : h.last_air_time[i],2)
    air = ntuple(i -> filtered[i] ? 0f0 : duration[i],2)
    air_bonus = diff_air = 0f0
    force_excess = slip = tilt = alignment = unsupported = 0.0
    edge = 0
    stumble = false
    if forces !== nothing
        air_bonus = moving ? sum(i -> first[i]*(duration[i]-0.5f0),1:2) : 0f0
        diff_air = stairs ? abs(last_air[1]-last_air[2]) : 0f0
        for i in 1:2
            f = _Point3(view(forces,:,i))
            if !stones
                force_excess += max(0,norm(f)-350+(hm ? 0 : hand_force_z))
            end
            stumble |= (stairs || stones) && hypot(f[1],f[2]) > 0.5abs(f[3])
            if velocities !== nothing && norm(f)>1
                slip += sum(abs2,view(velocities,:,i))*(walk ? 1 : 10)
            end
            if positions !== nothing
                pos = _Point3(view(positions,:,i))
                if contacts[i] && rotations !== nothing
                    unsupported += _unsupported(t,i,pos,rotations[i],hm)
                end
                if stones && !hm && moving && level>2 && filtered[i]
                    edge += _foot_edge(t,pos,root)
                end
            end
        end
    end
    if rotations !== nothing
        for i in 1:2
            r = rotations[i]
            full = t.kind === :stairs_up || (stones && final)
            tilt += hypot(r[3,1],r[3,2])*(full ? 1 : 0.1filtered[i])
            alignment += abs(_wrapped_angle(_heading_of(r)-_heading_of(root)))
        end
    end
    close = false
    if positions !== nothing
        if hm
            angle = _heading_of(root)
            lateral = cos(angle)*(positions[2,1]-positions[2,2])-sin(angle)*(positions[1,1]-positions[1,2])
            close = abs(lateral)<0.15f0
        else
            close = _xy_sep(positions)<0.16f0
        end
    end
    wrong_contact = forces !== nothing && count(contacts) != (walk ? 1 : 2)
    return (;contacts,air,last_air,air_bonus,diff_air,force_excess,stumble,slip,tilt,
             alignment,close,wrong_contact,edge,unsupported)
end

function _hand_delta(v,prev,step)
    (v === nothing || step == 0) && return 0f0
    # Despite the term names, FALCON does not divide these changes by dt.
    return sum(i -> sqrt(sum(j -> (v[j,i]-prev[j,i])^2,1:3)),1:2)
end

"""
    reward_step!(history, terrain, state, command, action; ...)

Score a post-physics state, then advance the previous-action, joint-rate,
foot-contact, air-time and hand-velocity history. Use one history per robot
and call `reset_rewards!` after reset. Inputs are in G1 motor order.

* `preset=:expert` chooses final-stage weights by terrain. Use
  `:multiterrain` for the base expert, or `:distill` for the HM reward.
* Supply `torques` and optionally HM `joint_accelerations` as 29-vectors.
  HM falls back to a control-step difference without simulator acceleration.
* Pose rotations are body-to-world 3×3 matrices. `foot_rotations` is a
  left/right pair. Positions, forces and velocities are world-frame 3×2
  matrices (left, right), except the torso angular velocity is a 3-vector.
  Missing limb measurements disable the corresponding costs. Missing
  torso measurements use the pelvis. `hand_force_z` is the sum of applied
  forces along pelvis z (newtons).
* `heading` is the target heading in radians, defaulting to the current
  heading. `mean_difficulty` is the batch mean level divided by the number
  of terrain rows. `penalty_scale` multiplies only penalty-curriculum terms.

Returns per-body rewards, total, individual weighted terms (including dt)
and termination status. HM shared rewards enter both bodies but only once
in the total. A timeout or clip end carries no fall penalty.
"""
function reward_step!(h::RewardHistory,t::Terrain,x,cmd::Command,action;
        torques=zeros(Float32,29),joint_accelerations=nothing,torso_rotation=nothing,
        torso_angular_velocity=nothing,foot_positions=nothing,foot_rotations=nothing,
        foot_velocities=nothing,foot_forces=nothing,knee_positions=nothing,
        hand_velocities=nothing,hand_angular_velocities=nothing,hand_force_z=0,
        heading=nothing,dt=0.02,max_steps::Integer=1000,motion_length=Inf,motion_start=0,
        penalty_scale=1,preset=:expert,mean_difficulty=t.difficulty)
    preset in (:expert,:multiterrain,:distill) || throw(ArgumentError("unknown reward preset"))
    0 <= mean_difficulty <= 1 && 0 <= penalty_scale <= 1 && isfinite(hand_force_z) &&
        (heading === nothing || isfinite(heading)) || throw(ArgumentError("invalid reward parameters"))
    for input in (foot_positions,foot_velocities,foot_forces,knee_positions,hand_velocities,hand_angular_velocities)
        input === nothing || _reward_input("left and right body measurements",input,(3,2))
    end
    _reward_input("torques",torques,(29,))
    _reward_input("action",action,(29,))
    joint_accelerations === nothing || _reward_input("joint accelerations",joint_accelerations,(29,))
    root = _reward_root(x)
    dt = Float32(dt)
    status = _episode_status(t,x,root,h.step+1,dt,max_steps,motion_length,motion_start)
    torso = torso_rotation === nothing ? root : _reward_rotation(torso_rotation)
    if foot_rotations !== nothing
        length(foot_rotations)==2 || throw(DimensionMismatch("expected left and right foot rotations"))
        foot_rotations = ntuple(i -> _reward_rotation(foot_rotations[i]),2)
    end
    hm = preset === :distill
    final = preset === :expert
    stairs = t.kind in (:stairs_up,:stairs_down)
    stones = t.kind === :stepping_stones_columns
    walk = cmd.stand
    p = Float32(penalty_scale)
    q,dq = view(x,8:36),view(x,43:71)
    v = transpose(root)*_Point3(view(x,37:39))
    omega = _Point3(view(x,40:42))
    w = transpose(root)*omega
    tw = transpose(torso)*(torso_angular_velocity === nothing ? omega :
                           _Point3(_reward_input("torso angular velocity",torso_angular_velocity,(3,))))
    lc = _motor_costs(h,q,dq,torques,action,joint_accelerations,dt,true,hm)
    uc = _motor_costs(h,q,dq,torques,action,joint_accelerations,dt,false,hm)
    feet = _foot_metrics(t,h,cmd,root,dt,hm,final,round(Int,10t.difficulty),foot_positions,
                         foot_rotations,foot_velocities,foot_forces,hand_force_z)

    yaw = _heading_of(root)
    yaw_error = stones && heading !== nothing ? _wrapped_angle(heading-yaw) : 0.0
    err_h = abs(status.base_height-cmd.height)
    height_factor = 1f0
    if stairs && !hm
        # The upstream expression compares world terrain heights with
        # terrain-relative base clearance, even on offset stairs.
        heights = _scan_heights(t,x,yaw,0)
        spread = maximum(z -> abs(z-status.base_height),heights)
        height_factor -= 0.75f0*min(1f0,spread/0.6f0)
    end
    wy,wr,wp = cmd.waist
    torso_error = (torso[3,1]+sin(wp))^2+(torso[3,2]-sin(wr)*cos(wp))^2+(q[13]-wy)^2
    torso_tracking = exp(-torso_error/0.05)
    arm_error = sum(i -> (q[15+i]-cmd.upper[i])^2,1:14)
    hip_cost = sum(i -> q[i]^2,(2,3,8,9))*(walk+(1-walk)*max(0,cmd.height))
    knees_close = knee_positions !== nothing && _xy_sep(knee_positions) < (hm ? 0.16f0 : 0.18f0)

    lower = (
        tracking_lin_vel_x = (final ? (stones ? 5 : 6) : 4)*exp(-4(cmd.vx-v[1])^2),
        tracking_lin_vel_y = 1.5exp(-4(cmd.vy-v[2])^2),
        tracking_ang_vel = 4exp(-4(cmd.yaw_rate-w[3])^2),
        tracking_heading = 2exp(-4yaw_error^2),
        tracking_stance_base_height = 4exp(-err_h/0.05)*(1-walk),
        # The walk-height error is masked out on every non-flat terrain.
        tracking_walk_base_height = hm ? 0f0 : walk,
        penalty_lin_vel_z = stones && !hm ? 0.0 : -2v[3]^2*walk,
        penalty_ang_vel_xy = -0.05*_xy_norm2(w),
        penalty_orientation = -1.5*(root[3,1]^2+root[3,2]^2)*(hm ? 1 : walk),
        penalty_base_roll_orientation = -abs(root[3,2]),
        penalty_base_pitch_orientation = -abs(root[3,1])*(1.6-abs(wp)),
        penalty_lower_body_torques = (hm ? -1e-5 : -4e-5)*p*lc.effort,
        penalty_lower_body_dof_vel = -1e-4*p*lc.speed,
        penalty_lower_body_dof_acc = -2.5e-7*p*lc.accel,
        penalty_lower_body_action_rate = -0.5*p*lc.rate,
        limits_lower_body_dof_pos = -5p*lc.qlimit,
        limits_lower_body_dof_vel = 0f0, # disabled in all upstream presets
        limits_lower_body_torque = 0f0,
        penalty_feet_contact_forces = (final && stones ? -0.0025 : -0.01)*p*feet.force_excess,
        penalty_stumble = (final && stairs ? -50 : -10)*feet.stumble,
        penalty_contact_no_vel = (final ? -1 : -0.2)*feet.slip,
        penalty_feet_ori = (final && stairs ? -1 : final && stones ? -0.25 : -2)*p*feet.tilt,
        penalty_ankle_roll = -2(abs(q[6])+abs(q[12])),
        feet_air_time = feet.air_bonus,
        base_height = -25err_h^2*height_factor,
        feet_heading_alignment = -0.25*p*feet.alignment,
        penalty_close_feet_xy = -10feet.close,
        penalty_close_knees_xy = -10knees_close*(1-0.8cmd.vy),
        penalty_hip_pos = -2.5hip_cost*(stones && !hm ? 0.25 : 1),
        penalty_hip_roll = hm ? -2.5*(q[2]^2+q[8]^2) : 0.0,
        penalty_ang_vel_xy_torso = -_xy_norm2(tw),
        penalty_contact = -4feet.wrong_contact,
        penalty_negative_knee_joint = -count(i -> q[i] < (hm ? 0.2f0 : 0.02f0),(4,10)),
        penalty_diff_feet_air_time = -2.5feet.diff_air,
        penalty_foothold = -10p*feet.unsupported,
        penalty_feet_edge = final && stones ? -5p*feet.edge : 0f0,
    )
    shared = (
        tracking_torso_orientation_tapping = torso_tracking*walk,
        tracking_torso_orientation_stance = 4torso_tracking*(1-walk),
        terrain_progress = hm ? 2t.difficulty : 4mean_difficulty,
        termination = -250status.terminated,
    )
    upper = (
        tracking_upper_body_dofs = 4exp(-arm_error/0.1),
        penalty_upper_body_action_rate = -0.5*p*uc.rate,
        penalty_upper_body_torques = -1e-5*p*uc.effort,
        penalty_upper_body_dof_vel = -1e-3*p*uc.speed,
        penalty_upper_body_dof_acc = -2.5e-7*p*uc.accel,
        limits_upper_body_dof_pos = -5p*uc.qlimit,
        penalty_ee_lin_acc = -0.1*p*_hand_delta(hand_velocities,h.hand_velocity,h.step),
        penalty_ee_ang_acc = -0.01*p*_hand_delta(hand_angular_velocities,h.hand_omega,h.step),
        limits_upper_body_dof_vel = -5p*uc.dqlimit,
        limits_upper_body_torque = -0.1*p*uc.taulimit,
    )

    weighted(group) = map(value -> Float32(value*dt),group)
    l,s,u = weighted(lower),weighted(shared),weighted(upper)
    lower_body = sum(values(l))+sum(values(s))
    upper_only = sum(values(u))
    upper_body = hm ? upper_only+sum(values(s)) : upper_only
    total = lower_body+upper_only
    isfinite(total) || throw(ArgumentError("nonfinite reward"))
    h.step += 1
    h.action .= action
    h.velocity .= dq
    h.contacts .= feet.contacts
    h.air_time .= feet.air
    h.last_air_time .= feet.last_air
    h.hand_velocity .= hand_velocities === nothing ? 0 : hand_velocities
    h.hand_omega .= hand_angular_velocities === nothing ? 0 : hand_angular_velocities
    return (;lower_body,upper_body,total,terms=merge(l,s,u),status...)
end
