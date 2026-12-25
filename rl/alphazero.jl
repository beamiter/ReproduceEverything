function _az_features(game,s)
    features = game.encode(s)
    features isa AbstractVector{<:Real} && !isempty(features) ||
        throw(DimensionMismatch("encode must return a feature vector"))
    x = Float32.(features)
    all(isfinite,x) || throw(ArgumentError("game features must be finite in Float32"))
    return x
end

function _az_distribution(search,temperature)
    if iszero(temperature)
        return Float64.(eachindex(search.visits) .== search.action)
    end
    # Subtract the maximum before scaling so tiny temperatures stay usable.
    weights = exp.(log.(search.visits ./ maximum(search.visits)) ./ temperature)
    return weights ./ sum(weights)
end

"""
    alphazero_selfplay(model, game, initial; simulations=64, exploration=1.5,
                       temperature=1, root_noise=0.25, max_moves=256, rng)

Generate one complete two-player game using PUCT for both sides.
In addition to the puct_search callbacks, game.encode(s) returns features
from the acting player's perspective. The model takes feature columns and
returns finite unmasked logits and values in [-1,1]. Search masks illegal
actions before normalization.
Train on normalized visit counts raised to 1/temperature. At zero
temperature use the most visited action. A game still live after max_moves
is rejected so no artificial terminal payoff enters the training batch.
"""
function alphazero_selfplay(model,game,initial;simulations::Integer=64,exploration::Real=1.5,
                            temperature::Real=1,root_noise::Real=0.25,max_moves::Integer=256,
                            rng::AbstractRNG=Random.default_rng())
    limit = _positive_integer("max_moves",max_moves)
    temp = Float64(temperature)
    isfinite(temp) && temp >= 0 || throw(ArgumentError("temperature must be finite and nonnegative"))
    function evaluate(s)
        p = model(reshape(_az_features(game,s),:,1))
        scores = _bc_scores(p.logits,"policy logits")
        size(scores,2)==1 || throw(DimensionMismatch("expected a single position"))
        return (;logits=vec(scores),value=only(p.values))
    end
    states,policies = Vector{Float32}[],Vector{Float64}[]
    legal,actions = BitVector[],Int[]
    s = initial
    for i in 1:limit
        search = puct_search(game,s,evaluate;simulations,exploration,root_noise,rng,
                             max_depth=limit-i+1)
        policy = _az_distribution(search,temp)
        a = iszero(temp) ? search.action : sample_categorical(rng,policy)
        push!(states,_az_features(game,s))
        push!(policies,policy)
        push!(legal,search.legal)
        push!(actions,a)
        s = game.play(s,a)
        z = _game_result(game,s)
        if z !== nothing
            # z belongs to the player AFTER the final action.
            outcomes = [isodd(i+1-j) ? -z : z for j in 1:i]
            return (;states=stack(states),policies=stack(policies),legal=stack(legal),actions,outcomes)
        end
    end
    throw(ArgumentError("self-play did not terminate within max_moves"))
end

"""
    alphazero_loss(logits, values, policies, outcomes, legal; value_coefficient=1)

Masked policy cross-entropy plus mean squared outcome error. Each column
is one position. The target policies and legal masks are actions × batch.
Outcomes are signed for the player to move. Search targets are detached.
"""
function alphazero_loss(logits,values,policies,outcomes,legal;value_coefficient::Real=1)
    scores = _bc_scores(logits,"policy logits")
    policies isa AbstractMatrix{<:Real} && legal isa AbstractMatrix{Bool} &&
        size(policies)==size(legal)==size(scores) ||
        throw(DimensionMismatch("policy, legal mask and logits must have the same shape"))
    coefficient = Float64(value_coefficient)
    isfinite(coefficient) && coefficient >= 0 || throw(ArgumentError("invalid value coefficient"))
    n = size(scores,2)
    target = Float64.(Flux.Zygote.dropgrad(policies))
    all(p -> 0 <= p <= 1,target) && all(iszero,target[.!legal]) &&
        all(s -> abs(s-1)<=1e-6,sum(target;dims=1)) ||
        throw(ArgumentError("each policy must distribute unit mass over legal moves"))
    z = Float64.(_rollout_field(Flux.Zygote.dropgrad(outcomes),(n,),"outcomes"))
    v = Float64.(_rollout_field(values,(n,),"values"))
    all(x -> -1 <= x <= 1,z) && all(x -> -1 <= x <= 1,v) ||
        throw(ArgumentError("outcomes and predicted values must lie in [-1,1]"))
    logp = logsoftmax(ifelse.(legal,Float64.(scores),-Inf);dims=1)
    costs = vec(-sum(_masked_log_product(target,logp);dims=1))
    policy_loss = _nonnegative_mean(costs,nothing)
    value_loss = mean(abs2,v .- z)
    return (;loss=policy_loss+coefficient*value_loss,policy_loss,value_loss)
end

"""Train a policy/value model on one or more concatenated self-play games."""
function alphazero_update!(model,opt,states,policies,outcomes,legal;value_coefficient::Real=1)
    states isa AbstractMatrix{<:Real} && !isempty(states) && size(states,2)==size(legal,2) ||
        throw(DimensionMismatch("expected one feature column per position"))
    all(isfinite,states) || throw(ArgumentError("states must be finite"))
    stats,grad = _rl_gradient(model) do m
        p = m(states)
        alphazero_loss(p.logits,p.values,policies,outcomes,legal;value_coefficient)
    end
    Flux.update!(opt,model,grad)
    return stats
end
