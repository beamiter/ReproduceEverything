"""
Native Julia CPU dynamics for NablaMimic. A floating root, one hinge per
moving child, actuator inertia, position servos and unilateral constraints.
All linear and angular velocities are in the world frame, quaternions wxyz.
"""
module NablaEngine

using LinearAlgebra, StaticArrays
import ForwardDiff, XML, Zygote
import ..SuperMimic as SM

export Model, Env, ContactPoint, ContactConfig, load_g1, dynamics, point_kinematics,
       centroidal, transition, step_vjp, save_motion

include("contact.jl")

"""A rigid tree with COM inertia tensors expressed in the corresponding body frames.
The task carries the skeleton, PD target scaling and reward limits. `lower` and
`upper` are physical stops in radians. Treat all arrays as read-only after setup.
"""
struct Model
    task::SM.GenCoordTask
    mass::Vector{Float64}
    com::Matrix{Float64}
    inertia::Array{Float64,3}
    armature::Vector{Float64}
    stiffness::Vector{Float64}
    damping::Vector{Float64}
    effort_limit::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    joint_names::Vector{String}
    contacts::Vector{ContactPoint}
    contact::ContactConfig
    gravity::Vector{Float64}

    function Model(task::SM.GenCoordTask; mass, inertia, com=zeros(3,length(mass)),
                   armature=zeros(task.joints), stiffness=ones(task.joints),
                   damping=zeros(task.joints), effort_limit=fill(Inf,task.joints),
                   lower=task.joint_lower, upper=task.joint_upper,
                   joint_names=["joint_$i" for i in 1:task.joints],
                   contacts=ContactPoint[], contact=ContactConfig(), gravity=[0,0,-9.81])
        tree = task.skeleton
        isnothing(tree) && throw(ArgumentError("native dynamics requires a skeleton"))
        n, b = task.joints, length(tree.parents)
        size(mass) == (b,) && size(inertia) == (3,3,b) && size(com) == (3,b) &&
            size(gravity) == (3,) || throw(DimensionMismatch("invalid rigid body data"))
        all(v -> size(v) == (n,), (armature, stiffness, damping, effort_limit, lower, upper, joint_names)) ||
            throw(DimensionMismatch("joint arrays must match the hinge count"))
        all(v -> all(isfinite, v), (mass, com, inertia, gravity, armature, stiffness, damping,
            tree.body_positions, tree.joint_positions, task.neutral_position)) &&
            all(>(0), mass) && all(>=(0), armature) && all(>=(0), stiffness) &&
            all(>=(0), damping) && all(>(0), effort_limit) && all(lower .< upper) &&
            isfinite(task.dt) && all(x -> isfinite(x) && x > 0, task.action_scale) ||
            throw(ArgumentError("invalid mass, geometry, gravity or joint configuration"))
        for matrix in eachslice(inertia; dims=3)
            isapprox(matrix, transpose(matrix); atol=1e-12) && isposdef(Symmetric(matrix)) ||
                throw(ArgumentError("COM inertia must be symmetric positive definite"))
        end
        for array in (tree.body_quaternions, tree.joint_axes)
            all(col -> isapprox(norm(col), 1; atol=1e-5), eachcol(array)) ||
                throw(ArgumentError("expected normalized joint axes and body quaternions"))
        end
        allunique(joint_names) && all(!isempty,joint_names) ||
            throw(ArgumentError("expected unique, nonempty joint names"))
        all(c -> 1 <= c.body <= b, contacts) || throw(ArgumentError("invalid contact body"))
        new(task, mass, com, inertia, armature, stiffness, damping, effort_limit, lower,
            upper, joint_names, contacts, contact, gravity)
    end
end

include("dynamics.jl")
include("centroidal.jl")
include("g1.jl")
include("integrator.jl")
include("motion.jl")
include("adjoint.jl")
end
