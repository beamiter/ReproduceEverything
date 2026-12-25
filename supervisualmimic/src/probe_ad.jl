# Terrain features for imagined states. The discrete choice of a box carries
# no gradient. For the selected surface use its exact signed-distance gradient
# and the derivative of its normal. MuJoCo supplies the body point Jacobian.

function _probe_pullback!(out, probe, xpos, xmat, boxes, delta, q, qnorm, model, data, jacobian)
    _, R = _depth_pose(xpos, xmat, probe.root)
    dq = zeros(35)
    J = Matrix{Float64}(undef, 35, 3)  # C's 3 × nv, row-major
    for (i, point) in pairs(probe.points)
        pos, rot = _depth_pose(xpos, xmat, point.body)
        p = pos + rot * point.center
        distance, normal, dn = _probe_surface(p, boxes, Val(true))
        raw = (distance - point.radius) / probe.reach
        raw > 1 && continue
        fade = clamp(1 - raw, 0.0, 1.0)
        offset = probe.num_points + 3 * (i - 1)
        u = R * SVector{3,Float64}(view(delta, offset+1:offset+3))
        # Normal features are fade * R' * n. Their derivative includes the
        # change of basis, even on level ground with a constant normal.
        dc = raw < -1 ? 0.0 : Float64(delta[i])
        raw >= 0 && (dc -= dot(u, normal))
        dp = (dc / probe.reach) * normal + fade * (dn * u)
        torque = fade * (transpose(R) * cross(u, normal))
        for k in 1:3
            dq[3+k] += torque[k]
        end
        iszero(dp) && continue
        ccall(jacobian, Cvoid, (_Ptr, _Ptr, Ptr{Cdouble}, _Ptr, Ref{SVector{3,Float64}}, Cint),
              model, data, J, C_NULL, p, point.body - 1)
        @inbounds for k in 1:35
            dq[k] += J[k,1]*dp[1] + J[k,2]*dp[2] + J[k,3]*dp[3]
        end
    end
    # A MuJoCo free joint takes local angular velocity. Convert its cotangent
    # to four normalized-quaternion coordinates, removing the radial component.
    omega = SVector{3,Float64}(view(dq, 4:6))
    axis = SVector(q[2], q[3], q[4])
    out[1:3] .= view(dq, 1:3)
    out[4] = -2 * dot(axis, omega) / qnorm
    out[5:7] .= (2 / qnorm) * (q[1] * omega + cross(axis, omega))
    out[8:36] .= view(dq, 7:35)
    nothing
end

function _probe_batch(s, probe, x, boxes, delta)
    _checkopen(s)
    size(x,1) == 71 && length(boxes) == size(x,2) ||
        throw(DimensionMismatch("expected a 71×B state and one terrain per column"))
    Base.require_one_based_indexing(x, boxes)
    result = isnothing(delta) ? Matrix{Float32}(undef, probe.dim, size(x,2)) : zeros(eltype(x), size(x))
    # Use private workspace. Recomputing the selected surfaces during the
    # pullback avoids storing a dense Jacobian for every step of the rollout.
    GC.@preserve s begin
        data = ccall(_mj(s, :mj_makeData), _Ptr, (_Ptr,), s.model)
        data == C_NULL && error("cannot allocate terrain kinematics workspace")
        try
            nb = _size(s, _MODEL.nbody)
            xpos = _buffer(data, _DATA.xpos, (3,nb))
            xmat = _buffer(data, _DATA.xmat, (9,nb))
            qpos = _buffer(data, _DATA.qpos, 36)
            jacobian = _mj(s, :mj_jac)
            for b in axes(x,2)
                qpos .= view(x, 1:36, b)
                all(isfinite, qpos) || throw(ArgumentError("nonfinite probe pose"))
                q = SVector{4,Float64}(view(qpos, 4:7))
                qnorm = norm(q)
                qnorm > 0 || throw(ArgumentError("zero root quaternion"))
                qpos[4:7] .= q / qnorm
                ccall(_mj(s, :mj_kinematics), Cvoid, (_Ptr,_Ptr), s.model, data)
                if isnothing(delta)
                    result[:,b] .= _probe_features(probe, xpos, xmat, boxes[b])
                else
                    ccall(_mj(s, :mj_comPos), Cvoid, (_Ptr,_Ptr), s.model, data)
                    _probe_pullback!(view(result,:,b), probe, xpos, xmat, boxes[b],
                        view(delta,:,b), q/qnorm, qnorm, s.model, data, jacobian)
                end
            end
        finally
            ccall(_mj(s, :mj_deleteData), Cvoid, (_Ptr,), data)
        end
    end
    result
end

"""
    terrain_features(sim, probe, x, boxes)

Evaluate terrain inputs on a 71×B batch of full states. Pass one collection
of terrain boxes per state. This operation leaves the simulator unchanged.
Its Zygote pullback differentiates clearance and root-frame normals with
respect to position, normalized quaternion and joint angles.
"""
terrain_features(s::Simulator, probe::TerrainProbe, x::AbstractMatrix, boxes) =
    _probe_batch(s, probe, x, boxes, nothing)

Zygote.@adjoint function terrain_features(s::Simulator, probe::TerrainProbe, x::AbstractMatrix, boxes)
    back(delta) = (nothing, nothing, _probe_batch(s, probe, x, boxes, delta), nothing)
    return terrain_features(s, probe, x, boxes), back
end
