# Keep a square-root precision, not an inverse, for one shared linear
# reward model. Action-specific models can be encoded by block features.
struct _LinearPosterior
    factor::LinearAlgebra.Cholesky{Float64,Matrix{Float64}}
    rhs::Vector{Float64}
    function _LinearPosterior(d,ridge)
        n = _positive_integer("feature dimension",d)
        penalty = _discrete_positive("ridge",ridge)
        precision = Matrix{Float64}(LinearAlgebra.I,n,n) .* penalty
        new(LinearAlgebra.cholesky(precision),zeros(n))
    end
end

function _exploration_scale(x)
    !(x isa Bool) && isfinite(Float64(x)) && x>=0 ||
        throw(ArgumentError("exploration scale must be finite and nonnegative"))
    return Float64(x)
end

"""
    LinUCB(d; ridge=1, alpha=1)

Shared-parameter contextual UCB. With A = ridge*I + Σxx' and b = Σrx,
score a column x by x' A⁻¹ b + alpha * sqrt(x' A⁻¹ x).
"""
struct LinUCB
    posterior::_LinearPosterior
    alpha::Float64
    LinUCB(d::Integer;ridge::Real=1,alpha::Real=1) =
        new(_LinearPosterior(d,ridge),_exploration_scale(alpha))
end

"""
    LinearThompson(d; ridge=1, scale=1)

Gaussian linear Thompson sampling with one shared sample per decision,
mean A⁻¹ b and covariance scale² A⁻¹. At scale zero use the fitted mean.
"""
struct LinearThompson
    posterior::_LinearPosterior
    scale::Float64
    LinearThompson(d::Integer;ridge::Real=1,scale::Real=1) =
        new(_LinearPosterior(d,ridge),_exploration_scale(scale))
end

const _LinearBandit = Union{LinUCB,LinearThompson}

function _context_columns(b,x)
    x isa AbstractMatrix{<:Real} && !isempty(x) && size(x,1)==length(b.posterior.rhs) ||
        throw(DimensionMismatch("expected a feature column per action"))
    Base.require_one_based_indexing(x)
end

function _context_scores(b::LinUCB,x,rng)
    f = b.posterior.factor
    scores = x' * (f \ b.posterior.rhs)
    if b.alpha>0
        scores .+= b.alpha .* map(LinearAlgebra.norm,eachcol(f.L \ x))
    end
    return scores
end

function _context_scores(b::LinearThompson,x,rng)
    f = b.posterior.factor
    theta = f \ b.posterior.rhs
    if b.scale>0
        theta .+= b.scale .* (f.U \ randn(rng,length(theta)))
    end
    return x' * theta
end

"""
    contextual_scores(b, features; legal=trues(size(features,2)), rng=...)

Columns describe each available (context, action) pair. The number and
order of candidates may change every round. Masked columns are ignored
and get score -Inf. select_action takes the first maximum.
"""
function contextual_scores(b::_LinearBandit,features;legal=trues(size(features,2)),
                           rng::AbstractRNG=Random.default_rng())
    _context_columns(b,features)
    legal isa AbstractVector{Bool} && length(legal)==size(features,2) ||
        throw(DimensionMismatch("expected one Boolean per action"))
    Base.require_one_based_indexing(legal)
    any(legal) || throw(ArgumentError("no available action"))
    x = Matrix{Float64}(features[:,legal])
    all(isfinite,x) || throw(ArgumentError("non-finite action features"))
    values = _context_scores(b,x,rng)
    all(isfinite,values) || throw(ArgumentError("non-finite contextual scores"))
    scores = fill(-Inf,length(legal))
    scores[legal] = values
    return scores
end

select_action(b::_LinearBandit,features;kwargs...) = argmax(contextual_scores(b,features;kwargs...))

"""Update from just the played feature column and its observed finite reward."""
function bandit_update!(b::_LinearBandit,feature::AbstractVector{<:Real},reward::Real)
    posterior = b.posterior
    length(feature)==length(posterior.rhs) || throw(DimensionMismatch("wrong feature dimension"))
    x = Vector{Float64}(feature)
    rhs = posterior.rhs .+ Float64(reward).*x
    all(isfinite,rhs) && all(isfinite,x) || throw(ArgumentError("invalid observation"))
    # The rank-one update consumes x. Commit only a finite factor and rhs.
    f = copy(posterior.factor)
    LinearAlgebra.lowrankupdate!(f,x)
    all(isfinite,f.U) || throw(ArgumentError("non-finite posterior factor"))
    copyto!(posterior.factor.factors,f.factors)
    copyto!(posterior.rhs,rhs)
    return b
end

"""Record a chosen column from the original decision matrix."""
function bandit_update!(b::_LinearBandit,features,action::Integer,reward::Real)
    _context_columns(b,features)
    action isa Bool && throw(ArgumentError("expected an integer action"))
    checkbounds(axes(features,2),action)
    return bandit_update!(b,view(features,:,action),reward)
end
