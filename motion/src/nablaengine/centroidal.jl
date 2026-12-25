"""
    centroidal(model, x)
    centroidal(d, v)

Return the total `mass`, world-frame center of mass `position`, `velocity`,
and its `jacobian`, plus `linear_momentum` and `angular_momentum` about the
center of mass. The 6 × nv `momentum_matrix` maps generalized velocities
to linear momentum followed by angular momentum, both in world axes.

Use a full state with a unit root quaternion as for [`dynamics`](@ref).
Given `d = dynamics(model, x)`, the second form reuses its mass matrix in
O(nv) time. Supply `v` in world linear, world angular, hinge rate order.
The 3 × nv Jacobian maps these generalized velocities to COM velocity.
"""
function centroidal(model::Model, x::AbstractVector)
    _check_state(model,x)
    isapprox(norm(view(x,4:7)),1; atol=1e-5) ||
        throw(ArgumentError("centroidal dynamics require a unit root quaternion"))
    return centroidal(dynamics(model,x), view(x,model.task.joints+8:length(x)))
end

function centroidal(d::NamedTuple, v::AbstractVector)
    M = d.mass
    nv = d.frames.nv
    size(M) == (nv,nv) && nv >= 6 && length(v) == nv ||
        throw(DimensionMismatch("expected a floating-base mass matrix and $nv velocities"))
    all(isfinite,v) || throw(ArgumentError("expected finite generalized velocities"))
    mass = M[1,1]
    isfinite(mass) && mass > 0 || throw(ArgumentError("expected positive total mass"))

    # The floating-base rows are the momentum map at the root. Its angular
    # versus linear block is skew(m*r), where r points from root to COM.
    # Keep offsets relative to the root, even far from the world origin.
    r = SVector(M[6,2], M[4,3], M[5,1]) / mass
    position = d.frames.root + r
    jacobian = similar(M,3,nv)
    momentum_matrix = similar(M,6,nv)
    T = promote_type(eltype(M),eltype(v))
    linear_momentum = angular_momentum = zero(SVector{3,T})
    for j in 1:nv
        p = SVector(M[1,j], M[2,j], M[3,j])
        # A uniform translation has no angular momentum about the COM.
        h = j <= 3 ? zero(p) : SVector(M[4,j], M[5,j], M[6,j]) - cross(r,p)
        for i in 1:3
            jacobian[i,j] = p[i] / mass
            momentum_matrix[i,j] = p[i]
            momentum_matrix[i+3,j] = h[i]
        end
        linear_momentum += p * v[j]
        angular_momentum += h * v[j]
    end
    velocity = linear_momentum / mass
    return (; mass, position, velocity, jacobian, linear_momentum, angular_momentum, momentum_matrix)
end
