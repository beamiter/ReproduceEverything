"""A body-local contact sample. Radius shifts the ground gap, not the force application point."""
struct ContactPoint
    body::Int
    point::SVector{3,Float64}
    radius::Float64

    function ContactPoint(body, point; radius=0)
        body isa Integer && !(body isa Bool) && body > 0 ||
            throw(ArgumentError("expected a positive contact body index"))
        length(point) == 3 || throw(DimensionMismatch("a contact point needs three coordinates"))
        p = SVector{3,Float64}(Tuple(point))
        all(isfinite, p) && isfinite(Float64(radius)) && radius >= 0 ||
            throw(ArgumentError("expected finite coordinates and a nonnegative radius"))
        new(body, p, radius)
    end
end

"""
    ContactConfig(; ground=0, friction=0.8, erp=0.2, cfm=0.002, iterations=8)

Horizontal ground height in metres, Coulomb coefficient, fraction of existing
penetration corrected per substep, normal softness in inverse mass units (zero
for rigid contact), and number of projected Gauss-Seidel sweeps.
"""
struct ContactConfig
    ground::Float64
    friction::Float64
    erp::Float64
    cfm::Float64
    iterations::Int

    function ContactConfig(; ground=0, friction=0.8, erp=0.2, cfm=0.002, iterations=8)
        all(x -> x isa Real && !(x isa Bool) && isfinite(Float64(x)), (ground, friction, erp, cfm)) &&
            friction >= 0 && 0 <= erp <= 1 && cfm >= 0 ||
            throw(ArgumentError("invalid ground, friction, ERP or normal softness"))
        iterations isa Integer && !(iterations isa Bool) && iterations > 0 ||
            throw(ArgumentError("expected a positive contact iteration count"))
        new(ground, friction, erp, cfm, iterations)
    end
end

# Dual comparisons break ties on the partials. Pick the same branch in
# every differentiation chunk, including at a contact or slip threshold.
@inline _contact_value(x) = x
@inline _contact_value(x::ForwardDiff.Dual) = _contact_value(ForwardDiff.value(x))

# Positive gap permits approach right up to the surface. Correct only a
# fraction of penetration that has already occurred, with no restitution.
@inline _approach_bound(gap, h, erp) = -(_contact_value(gap) < 0 ? erp * gap : gap) / h

struct _GroundContact{T}
    jacobian::Matrix{T}
    response::Matrix{T}
    bound::T
    normal_step::T
    tangent_step::T
end

function _ground_contacts(model, frames, v::Vector{T}, inverse_mass, h) where {T}
    cfg = model.contact
    active = _GroundContact{T}[]
    for point in model.contacts
        (; position, velocity) = point_motion(frames, point.body, point.point, v)
        gap = position[3] - T(cfg.ground) - T(point.radius)
        _contact_value(gap) > 0 && _contact_value(gap + h * velocity[3]) > 0 && continue
        # Each column of D is the generalized velocity response to one unit
        # impulse. Only build D for touching or predicted contacts.
        J = convert(Matrix{T}, point_kinematics(frames, point.body, point.point).jacobian)
        D = inverse_mass * transpose(J)
        normal_step = inv(dot(view(J, 3, :), view(D, :, 3)) + T(cfg.cfm))
        # Isotropic projected-gradient step on the tangent plane. For the
        # 2x2 effective inverse mass, trace = smallest + largest eigenvalue.
        tangent_step = 2 / (dot(view(J, 1, :), view(D, :, 1)) +
                            dot(view(J, 2, :), view(D, :, 2)))
        push!(active, _GroundContact{T}(J, D, _approach_bound(gap, h, T(cfg.erp)),
                                        normal_step, tangent_step))
    end
    return active
end

function _contact_sweep!(v, c, impulse, friction, cfm)
    J, D = c.jacobian, c.response
    residual = c.bound - dot(view(J, 3, :), v) - cfm * impulse[3]
    candidate = impulse[3] + c.normal_step * residual
    normal = _contact_value(candidate) > 0 ? candidate : zero(candidate)
    delta = normal - impulse[3]
    @inbounds for i in eachindex(v)
        v[i] += D[i, 3] * delta
    end

    # Project the accumulated impulse, not this sweep's increment. A later
    # normal correction can shrink the disk and release earlier friction.
    radius = friction * normal
    tx, ty = zero(normal), zero(normal)
    if _contact_value(radius) > 0
        tx = impulse[1] - c.tangent_step * dot(view(J, 1, :), v)
        ty = impulse[2] - c.tangent_step * dot(view(J, 2, :), v)
        squared = tx^2 + ty^2
        if _contact_value(squared) > _contact_value(radius)^2
            scale = radius / sqrt(squared) # Never differentiate sqrt at zero slip.
            tx *= scale
            ty *= scale
        end
    end
    dx, dy = tx - impulse[1], ty - impulse[2]
    @inbounds for i in eachindex(v)
        v[i] += D[i, 1] * dx + D[i, 2] * dy
    end
    return SVector(tx, ty, normal)
end

function _hinge_bounds(model, x, h, ::Type{T}) where {T}
    lower = Vector{T}(undef, model.task.joints)
    upper = similar(lower)
    erp = T(model.contact.erp)
    for j in eachindex(lower)
        q = x[7 + j]
        lo, hi = model.lower[j], model.upper[j]
        lower[j] = isfinite(lo) ? _approach_bound(q - T(lo), h, erp) : -Inf
        upper[j] = isfinite(hi) ? -_approach_bound(T(hi) - q, h, erp) : Inf
    end
    return lower, upper
end

"""
    contact_velocity(model, x, frames, free_velocity, inverse_mass, h)

Resolve frictional ground contacts and hinge limits for one substep. Inputs
are unchanged. The velocity ordering is world linear, world angular, hinges.
The fixed sweep count and piecewise projections support forward-mode AD.
"""
function contact_velocity(model, x, frames, free_velocity, inverse_mass, h)
    isfinite(h) && _contact_value(h) > 0 || throw(ArgumentError("expected positive finite substep duration"))
    n = 6 + model.task.joints
    length(free_velocity) == n && size(inverse_mass) == (n, n) ||
        throw(DimensionMismatch("expected $n velocities and a matching inverse mass matrix"))
    T = promote_type(eltype(x), eltype(free_velocity), eltype(inverse_mass), typeof(h))
    v = Vector{T}(free_velocity)
    contacts = _ground_contacts(model, frames, v, inverse_mass, h)
    impulses = zeros(SVector{3,T}, length(contacts))
    lower, upper = _hinge_bounds(model, x, h, T)
    limits = zeros(T, model.task.joints)
    cfg = model.contact
    for _ in 1:cfg.iterations
        for k in eachindex(contacts)
            impulses[k] = _contact_sweep!(v, contacts[k], impulses[k], T(cfg.friction), T(cfg.cfm))
        end
        for j in eachindex(limits)
            # Solve the scalar bounded velocity after subtracting this
            # hinge's own old impulse. Apply its change to the whole tree.
            k = 6 + j
            d = inverse_mass[k, k]
            free = v[k] - d * limits[j]
            next = if _contact_value(free) < _contact_value(lower[j])
                (lower[j] - free) / d
            elseif _contact_value(free) > _contact_value(upper[j])
                (upper[j] - free) / d
            else
                zero(free)
            end
            delta = next - limits[j]
            if !iszero(delta)
                for i in eachindex(v)
                    v[i] += inverse_mass[i, k] * delta
                end
            end
            limits[j] = next
        end
    end
    return v
end
