export lstdq, lspi

# Cache the policy-independent moments. Columns of x are ordered by
# (action, state), matching vec(counts) and the continuation kernel.
function _lstdq_moments(data,features,ridge)
    m = data.model
    k,n = size(m.rewards)
    features isa AbstractArray{<:Real,3} && size(features,1)>0 &&
        size(features,2)==k && size(features,3)==n ||
        throw(DimensionMismatch("expected features × actions × states"))
    λ = Float64(ridge)
    !(ridge isa Bool) && isfinite(λ) && ridge>=0 && (iszero(ridge) || λ>0) ||
        throw(ArgumentError("ridge must be finite and nonnegative in Float64"))
    basis = Array{Float64,3}(features)
    all(isfinite,basis) || throw(ArgumentError("features must be finite in Float64"))
    x = reshape(basis,size(basis,1),:)
    mass = vec(data.counts) ./ sum(data.counts)
    weighted = x .* transpose(mass)
    gram = weighted * transpose(x) + λ * LinearAlgebra.I
    rhs = weighted * vec(m.rewards)
    # Continuation mass excludes terminated transitions, already divided
    # by all samples for the pair, including the terminal ones.
    cross = m.discount .* (weighted * transpose(reshape(m.transitions,n,:)))
    all(isfinite,gram) && all(isfinite,rhs) && all(isfinite,cross) ||
        throw(ArgumentError("non-finite LSTDQ moments"))
    return (;basis,x,gram,rhs,cross)
end

function _lstdq_fit(data,moments,p)
    (;basis,x,gram,rhs,cross) = moments
    k,n = size(p)
    expected = zeros(size(x,1),n)
    for s in 1:n, a in 1:k
        iszero(p[a,s]) && continue
        @views expected[:,s] .+= p[a,s] .* basis[:,a,s]
    end
    # The projected Bellman system is generally nonsymmetric. Solve it
    # directly, without squaring its condition number via normal equations.
    system = gram - cross * transpose(expected)
    all(isfinite,system) || throw(ArgumentError("non-finite LSTDQ system"))
    f = LinearAlgebra.svd(system)
    last(f.S) > length(f.S)*eps(Float64)*first(f.S) ||
        throw(ArgumentError("rank-deficient LSTDQ system; change the features or ridge"))
    weights = transpose(f.Vt) * ((transpose(f.U)*rhs) ./ f.S)
    residual = maximum(abs,system*weights - rhs)
    q = reshape(transpose(x)*weights,k,n)
    q[.!data.model.legal] .= -Inf
    values = [_batch_expected(view(p,:,s),view(q,:,s)) for s in 1:n]
    all(isfinite,weights) && isfinite(residual) && all(isfinite,q[data.model.legal]) &&
        all(isfinite,values) || throw(ArgumentError("non-finite LSTDQ solution"))
    return (;weights,q,values,residual)
end

"""
    lstdq(data::TabularDataset, features, policy; ridge=0.0)

Evaluate a fixed policy by least-squares temporal differences for action
values. Supply real features of shape (dimension, actions, states) and a
deterministic action vector or an actions × states probability matrix.
The system uses sample averages and adds `ridge * I` to its left-hand side.
A numerically rank-deficient system raises ArgumentError.

Return linear weights, q (unsupported entries are -Inf), values, the
normalized policy matrix, and the infinity norm of the linear-system
residual. The latter measures solve accuracy, not value approximation error.
"""
function lstdq(data::TabularDataset,features,policy;ridge::Real=0.0)
    p = _mdp_policy(data.model,policy)
    fit = _lstdq_fit(data,_lstdq_moments(data,features,ridge),p)
    return (;fit...,policy=p)
end

"""
    lspi(data::TabularDataset, features; initial=nothing, ridge=0.0, max_iterations=100)

Least-squares policy iteration on a fixed batch. Start with a deterministic
action vector (default: lowest observed action ID at each state), then alternate
LSTDQ and greedy improvement over observed actions. Exact ties favor the
lowest action ID. Returns the last evaluated policy, its weights, q, values,
residual, and its greedy successor. Only a fixed point sets converged=true.
Termination is one of :stable, :cycle or :limit. Iterations count policy solves.
"""
function lspi(data::TabularDataset,features;initial=nothing,ridge::Real=0.0,
              max_iterations::Integer=100)
    limit = _positive_integer("max_iterations",max_iterations)
    initial === nothing || initial isa AbstractVector ||
        throw(ArgumentError("initial policy must be deterministic"))
    m = data.model
    policy = initial === nothing ? map(argmax,eachcol(m.legal)) :
             map(argmax,eachcol(_mdp_policy(m,initial)))
    moments = _lstdq_moments(data,features,ridge)
    seen = Set{Vector{Int}}()
    for i in 1:limit
        push!(seen,policy)
        fit = _lstdq_fit(data,moments,_mdp_policy(m,policy))
        greedy = map(argmax,eachcol(fit.q))
        converged = greedy == policy
        if converged || greedy in seen || i==limit
            termination = converged ? :stable : greedy in seen ? :cycle : :limit
            return (;fit...,policy,greedy,iterations=i,converged,termination)
        end
        policy = greedy
    end
end
