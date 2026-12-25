"""Critic-free velocity control on block terrain, following XSoma v1."""
module XSoma

using Random, Statistics, Serialization
import Zygote, NNlib, Lux, Optimisers
import ..SuperMimic as SM
import ..Mimic: MuonAdam, update!, small_output!

export Terrain, tiles, height, Config, Trainer, environment, train_iteration!,
    collect!, policy_action, evaluate!, evaluate_profile!, save_policy, load_policy

# The same height cells are used for MuJoCo collision boxes and imagination.
struct Terrain
    z::Matrix{Float32}
    origin::Tuple{Float32,Float32}
    width::Float32
    function Terrain(z::AbstractMatrix; origin=(-1,-1), width=0.25f0)
        !isempty(z) && all(h -> isfinite(h) && h >= 0, z) && length(origin) == 2 &&
            all(isfinite, origin) && isfinite(width) && width > 0 || throw(ArgumentError("invalid terrain"))
        new(Matrix{Float32}(z), Tuple(Float32.(origin)), Float32(width))
    end
end
function tiles(t::Terrain)
    return [(t.origin[1]+(i-0.5f0)*t.width, t.origin[2]+(j-0.5f0)*t.width, t.width, t.z[i,j])
        for i in axes(t.z,1) for j in axes(t.z,2) if t.z[i,j] > 0]
end
function height(t::Terrain, x, y)
    i = 1 + floor(Int, (x-t.origin[1])/t.width)
    j = 1 + floor(Int, (y-t.origin[2])/t.width)
    return checkbounds(Bool, t.z, i, j) ? t.z[i,j] : 0f0
end

const LINKS = ["pelvis", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
    "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
    "left_ankle_roll_link", "right_ankle_roll_link"]
const POSE_WEIGHTS = vcat(repeat(Float32[0.01,1,5,0.01,5,5], 2), fill(50f0, 17))

function environment(xml, terrain)
    model = SM.load_skeleton(xml; tracked_body_names=LINKS, with_joint_names=true)
    # Reward weights follow the G1 leg / waist / arm order.
    leg = ["$(side)_$(joint)_joint" for side in ("left","right")
           for joint in ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll")]
    length(model.joint_names) == 29 && model.joint_names[1:12] == leg ||
        throw(ArgumentError("expected G1 with left and right leg joints first"))
    return SM.MuJoCoEnv(xml; skeleton=model.skeleton, floor_tiles=tiles(terrain))
end

# Exact hard survival in the forward pass. The contact boundary receives
# the derivative of a smooth logistic transition in the reverse pass.
termination(d) = Float32.(d .<= 0f0)
Zygote.@adjoint function termination(d)
    p = NNlib.sigmoid.(.-d ./ 0.05f0)
    return termination(d), g -> (.-g .* p .* (1f0 .- p) ./ 0.05f0,)
end

function geometry(task, terrain, state)
    bodies = SM.body_kinematics(task, state)
    positions, rotations = bodies.position, bodies.quaternion
    feet = rotations[:, :, 14:15]
    # Evaluate the sole rather than the ankle centre.
    offset = reshape(Float32[0.035,0,-0.035], 3,1,1)
    sole = positions[:, :, 14:15] .+ SM._sm_rotate(feet, offset .+ zero.(positions[:, :, 14:15]))
    points = cat(positions[:, :, 1:13], sole; dims=3)
    # Piecewise constant blocks have zero lateral height gradient inside a cell.
    ground = Zygote.ignore() do
        height.(Ref(terrain), points[1,:,:], points[2,:,:])
    end
    clear = points[3,:,:] .- ground
    # Bounding radii for the pelvis, hips and shoulders on the mjlab G1.
    radius = reshape(vcat(0.08f0, fill(0.055f0,6), fill(0.045f0,6)), 1, :)
    contact_margin = permutedims(minimum(clear[:,1:13] .- radius; dims=2))
    # A fallen G1 can rest on the ground with all sampled centres still
    # clear. Check pelvis height above its tile and the body/world up-axis
    # dot product too. Keep the limiting margin differentiable in imagination.
    pelvis_clearance = permutedims(clear[:,1:1])
    up_dot = .-SM._sm_gravity(rotations[:,:,1])[3:3,:]
    margin = min.(contact_margin, min.(pelvis_clearance .- 0.4f0, up_dot .- 0.5f0))
    return (; sole, feet, clearance=permutedims(clear[:,14:15]),
        contact_margin, pelvis_clearance, up_dot, done=termination(margin))
end

function command(rng, count)
    velocity = 2f0 .* rand(rng, Float32, 3, count) .- 1f0
    velocity[:, rand(rng, Float32, count) .< 0.2f0] .= 0f0
    return vcat(velocity, 0.8f0 .+ 0.4f0 .* rand(rng, Float32, 1, count),
        2f0 .* Float32(pi) .* rand(rng, Float32, 1, count))
end

function phases(cmd)
    phi = cmd[5:5, :]
    both = vcat(phi, phi .+ Float32(pi))
    return ifelse.(sum(abs2, cmd[1:3,:]; dims=1) .== 0f0, Float32(pi), both)
end
function swing(phase)
    t = abs.(mod.(phase .+ Float32(pi), 2f0*Float32(pi)) ./ Float32(pi) .- 1f0)
    return 0.09f0 .* (1f0 .- t.^2 .* (3f0 .- 2f0 .* t))
end
function observe(task, x, previous, cmd)
    s = SM._sm_parts(task, x)
    w = SM._sm_rotate(SM._sm_conj(s.q), s.w)
    angle = phases(cmd)
    return vcat(previous, 0.25f0 .* w, cmd[3:3,:], cmd[1:2,:], cos.(angle),
        s.joint .- task.neutral_position, 0.05f0 .* s.jointv, SM._sm_gravity(s.q), sin.(angle))
end

# FastSAC weights, including the factor of ten on survival.
function reward(task, x, geo, action, previous, cmd, penalty)
    s = SM._sm_parts(task, x)
    invq = SM._sm_conj(s.q)
    v, w = SM._sm_rotate(invq, s.v), SM._sm_rotate(invq, s.w)
    gravity = SM._sm_gravity(s.q)
    lin = sum(abs2, v[1:2,:] .- cmd[1:2,:]; dims=1)
    yaw = abs2.(w[3:3,:] .- cmd[3:3,:])
    gait = sum(abs2, geo.clearance .- swing(phases(cmd)); dims=1)
    positive = 10f0 .+ 2f0 .* exp.(.-lin ./ 0.25f0) .+ 1.5f0 .* exp.(.-yaw ./ 0.25f0) .+
        5f0 .* exp.(.-gait ./ 0.008f0)
    diff = geo.sole[:,:,1] .- geo.sole[:,:,2]
    lateral = SM._sm_rotate(SM._sm_conj(SM._sm_yaw(s.q)), diff)[2:2,:]
    flatness = SM._sm_gravity(geo.feet)[1:2,:,:]
    foot_tilt = dropdims(sum(sqrt.(sum(abs2, flatness; dims=1) .+ 1f-12); dims=3); dims=3)
    costs = sum(abs2, w[1:2,:]; dims=1) .+ 10f0 .* sum(abs2, gravity[1:2,:]; dims=1) .+
        2f0 .* sum(abs2, action .- previous; dims=1) .+
        0.5f0 .* sum(POSE_WEIGHTS .* abs2.(s.joint .- task.neutral_position); dims=1) .+
        10f0 .* (abs.(lateral) .< 0.15f0) .+ 5f0 .* foot_tilt
    return task.dt .* (positive .- penalty .* costs)
end

include("training.jl")
include("evaluation.jl")
end
