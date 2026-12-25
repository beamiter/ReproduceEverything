# World axes, with all moments taken about the instantaneous root position.
# Keeping that common origin makes subtree addition a plain sum, independent
# of how far the robot has travelled from the world origin.
struct _BodyFrame{T}
    origin::SVector{3,T}
    rotation::SMatrix{3,3,T,9}
    omega::SVector{3,T}
    alpha::SVector{3,T}   # acceleration with zero generalized acceleration
    acc::SVector{3,T}
    axis::SVector{3,T}
    screw::SVector{3,T}   # linear part of hinge twist at the common origin
end

struct _Subtree{T}
    mass::Float64
    moment::SVector{3,T}
    inertia::SMatrix{3,3,T,9}
    force::SVector{3,T}
    torque::SVector{3,T}
end

@inline function _cross_matrix(v)
    z = zero(v[1])
    return @SMatrix [z -v[3] v[2]; v[3] z -v[1]; -v[2] v[1] z]
end

@inline function _unit_rotation(q)
    k = _cross_matrix(SVector(q[2], q[3], q[4]))
    return one(k) + (2q[1]) * k + 2 * (k * k)
end

@inline _triple(x, i) = SVector(x[i], x[i+1], x[i+2])
@inline _shift_acc(a, alpha, omega, r) =
    a + cross(alpha, r) + cross(omega, cross(omega, r))

function _child_frame(parent, tree, b, x, n)
    offset = SVector{3,Float64}(view(tree.body_positions, :, b))
    quat = normalize(SVector{4,Float64}(view(tree.body_quaternions, :, b)))
    base = parent.origin + parent.rotation * offset
    rotation = parent.rotation * _unit_rotation(quat)
    j = tree.body_joints[b]
    if j == 0
        a = _shift_acc(parent.acc, parent.alpha, parent.omega, base - parent.origin)
        return _BodyFrame(base, rotation, parent.omega, parent.alpha, a, zero(a), zero(a))
    end

    # The pivot is fixed in both frames. Transport acceleration to it using
    # the parent twist, and from it to the child origin using the child twist.
    pivot_local = SVector{3,Float64}(view(tree.joint_positions, :, j))
    axis_local = normalize(SVector{3,Float64}(view(tree.joint_axes, :, j)))
    pivot = base + rotation * pivot_local
    axis = rotation * axis_local
    k = _cross_matrix(axis_local)
    s, c = sincos(convert(eltype(base), x[7+j]))
    rotation = rotation * (one(k) + s * k + (1 - c) * (k * k))
    origin = pivot - rotation * pivot_local
    dw = axis * x[13+n+j]
    omega = parent.omega + dw
    alpha = parent.alpha + cross(parent.omega, dw)
    ap = _shift_acc(parent.acc, parent.alpha, parent.omega, pivot - parent.origin)
    a = _shift_acc(ap, alpha, omega, origin - pivot)
    return _BodyFrame(origin, rotation, omega, alpha, a, axis, cross(pivot, axis))
end

function _body_load(model, frame, b)
    m = model.mass[b]
    R = frame.rotation
    offset = R * SVector{3,Float64}(view(model.com, :, b))
    r = frame.origin + offset
    Ic = R * SMatrix{3,3,Float64,9}(view(model.inertia, :, :, b)) * transpose(R)
    inertia = Ic + m * (dot(r, r) * one(Ic) - r * transpose(r))
    a = _shift_acc(frame.acc, frame.alpha, frame.omega, offset)
    force = m * (a - SVector{3,Float64}(model.gravity))
    torque = Ic * frame.alpha + cross(frame.omega, Ic * frame.omega) + cross(r, force)
    return _Subtree(m, m * r, inertia, force, torque)
end

"""
    dynamics(model, x)

Return `(; mass, bias, frames)` for a full SuperMimic state with a unit root
quaternion. In world linear, world angular, hinge velocity order, the equation
is `mass * acceleration = applied - bias`. Gravity is included in `bias`.
"""
function dynamics(model, x::AbstractVector)
    n = model.task.joints
    length(x) == 13 + 2n || throw(DimensionMismatch("invalid floating-base state"))
    tree = model.task.skeleton
    tree === nothing && throw(ArgumentError("dynamics requires a skeleton"))
    T = promote_type(Float64, eltype(x))
    nv = n + 6
    count = length(tree.parents)
    bodies = Vector{_BodyFrame{T}}(undef, count)
    loads = Vector{_Subtree{T}}(undef, count)
    root = SVector{3,T}(_triple(x, 1))
    R = _unit_rotation(SVector{4,T}(view(x, 4:7)))
    omega = SVector{3,T}(_triple(x, 11+n))
    z = zero(root)
    bodies[1] = _BodyFrame(z, R, omega, z, z, z, z)
    loads[1] = _body_load(model, bodies[1], 1)
    for b in 2:count
        bodies[b] = _child_frame(bodies[tree.parents[b]], tree, b, x, n)
        loads[b] = _body_load(model, bodies[b], b)
    end

    # Composite rigid body and Newton–Euler recursions share one backward
    # sweep. Each hinge couples only to its ancestors and descendants.
    mass = zeros(T, nv, nv)
    bias = zeros(T, nv)
    for b in count:-1:2
        load = loads[b]
        j = tree.body_joints[b]
        if j != 0
            col = 6 + j
            v, w = bodies[b].screw, bodies[b].axis
            bias[col] = dot(v, load.force) + dot(w, load.torque)
            # Spatial momentum due to one unit of this hinge's velocity.
            P = load.mass * v + cross(w, load.moment)
            L = cross(load.moment, v) + load.inertia * w
            for i in 1:3
                mass[i, col] = mass[col, i] = P[i]
                mass[3+i, col] = mass[col, 3+i] = L[i]
            end
            a = b
            while a > 1
                k = tree.body_joints[a]
                if k != 0
                    value = dot(bodies[a].screw, P) + dot(bodies[a].axis, L)
                    mass[6+k, col] = mass[col, 6+k] = value
                end
                a = tree.parents[a]
            end
            mass[col, col] += model.armature[j]
        end
        p = tree.parents[b]
        parent = loads[p]
        loads[p] = _Subtree(parent.mass + load.mass, parent.moment + load.moment,
            parent.inertia + load.inertia, parent.force + load.force, parent.torque + load.torque)
    end
    total = loads[1]
    H = _cross_matrix(total.moment)
    for i in 1:3
        mass[i, i] = total.mass
        bias[i] = total.force[i]
        bias[3+i] = total.torque[i]
        for j in 1:3
            mass[3+i, j] = mass[j, 3+i] = H[i, j]
            mass[3+i, 3+j] = (total.inertia[i, j] + total.inertia[j, i]) / 2
        end
    end
    return (; mass, bias, frames=(; root, bodies, tree, nv))
end

@inline function _point_offset(frames, body, local_point)
    frame = frames.bodies[body]
    return frame.origin + frame.rotation * SVector{3}(local_point)
end

"""World position and linear velocity Jacobian of a body-local point."""
function point_kinematics(frames, body::Int, local_point)
    r = _point_offset(frames, body, local_point)
    jacobian = zeros(eltype(r), 3, frames.nv)
    for i in 1:3
        jacobian[i, i] = 1
    end
    jacobian[:, 4:6] .= -_cross_matrix(r)
    while body > 1
        j = frames.tree.body_joints[body]
        if j != 0
            f = frames.bodies[body]
            jacobian[:, 6+j] .= f.screw + cross(f.axis, r)
        end
        body = frames.tree.parents[body]
    end
    return (; position=frames.root + r, jacobian)
end

"""Apply a generalized velocity to a point without forming a dense Jacobian."""
function point_motion(frames, body::Int, local_point, v)
    length(v) == frames.nv || throw(DimensionMismatch("invalid generalized velocity"))
    r = _point_offset(frames, body, local_point)
    velocity = _triple(v, 1) + cross(_triple(v, 4), r)
    while body > 1
        j = frames.tree.body_joints[body]
        if j != 0
            f = frames.bodies[body]
            velocity += v[6+j] * (f.screw + cross(f.axis, r))
        end
        body = frames.tree.parents[body]
    end
    return (; position=frames.root + r, velocity)
end
