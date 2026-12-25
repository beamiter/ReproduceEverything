# Differentiate the inverse through M B = I. There is no derivative of
# a factorization algorithm or pivot choice. One primal Cholesky per dual
# chunk, followed by ordinary matrix products for its tangent directions.
function _inverse_mass(mass::Matrix{ForwardDiff.Dual{Tag,Float64,N}}) where {Tag,N}
    B = _inverse_mass(ForwardDiff.value.(mass))
    dM, tmp = similar(B), similar(B)
    dB = Array{Float64}(undef, length(B), N)
    for k in 1:N
        for i in eachindex(dM)
            dM[i] = ForwardDiff.partials(mass[i])[k]
        end
        mul!(tmp,B,dM)
        mul!(reshape(view(dB,:,k),size(B)),tmp,B,-1.0,0.0)
    end
    result = similar(mass)
    for i in eachindex(B)
        result[i] = ForwardDiff.Dual{Tag}(B[i], ntuple(k -> dB[i,k], Val(N)))
    end
    return result
end

# Reverse the discrete control step over its actual physics substeps. Each
# local contraction uses forward AD of the scalar cotangent pairing, so no
# state-transition Jacobian or differenced rollouts are stored. The target
# is held across ticks and therefore receives the sum of their cotangents.
function _pullback(model, tape, target, cotangent)
    nx = SM.state_dim(model.task)
    length(cotangent) == nx || throw(DimensionMismatch("invalid output cotangent width"))
    all(isfinite,cotangent) || throw(ArgumentError("nonfinite output cotangent"))
    dx = Vector{Float64}(cotangent)
    du = zeros(Float64,model.task.joints)
    for state in Iterators.reverse(tape)
        seed = vcat(state,target)
        gradient = let bar = dx
            ForwardDiff.gradient(seed) do z
                dot(bar,_substep(model,z[1:nx],view(z,nx+1:length(z))))
            end
        end
        dx = gradient[1:nx]
        @views du .+= gradient[nx+1:end]
    end
    all(isfinite,dx) && all(isfinite,du) || throw(DomainError("nonfinite dynamics pullback"))
    return dx,du
end

function _with_pullback(model, x, target)
    tape = Vector{Float64}[]
    u = Vector{Float64}(target)
    y = _rollout(model,x,u,tape)
    return y, bar -> _pullback(model,tape,u,bar)
end

"""
    step_vjp(model, x, target, cotangent)

Return the state and joint-target cotangents of `transition` with the
model held constant. Derivatives follow the executed projection branches.
The derivative at contact switches and saturation boundaries is not unique.
"""
function step_vjp(model::Model, x::AbstractVector, target::AbstractVector, cotangent::AbstractVector)
    _, back = _with_pullback(model,x,target)
    return back(cotangent)
end

Zygote.@adjoint function transition(model::Model, x::AbstractVector, target::AbstractVector)
    y, back = _with_pullback(model,x,target)
    return y, bar -> (nothing,back(bar)...)
end
