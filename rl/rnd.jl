function _rnd_features(model, states)
    states isa AbstractMatrix{<:Real} && !isempty(states) ||
        throw(DimensionMismatch("expected a nonempty feature × sample matrix"))
    all(isfinite, states) || throw(ArgumentError("states must be finite"))
    features = model(states)
    features isa AbstractMatrix{<:Real} && !isempty(features) &&
        size(features,2) == size(states,2) ||
        throw(DimensionMismatch("expected one feature column per observation"))
    all(isfinite, features) || throw(ArgumentError("RND features must be finite"))
    return features
end

function _rnd_errors(predicted, frozen)
    size(predicted) == size(frozen) || throw(DimensionMismatch("RND feature shapes differ"))
    errors = vec(mean(abs2, Float64.(predicted) .- Float64.(frozen); dims=1))
    all(isfinite, errors) || throw(ArgumentError("non-finite RND bonuses"))
    return errors
end

"""
    rnd_bonus(predictor, target, observations)

Random Network Distillation intrinsic reward for each observation column,
computed as the mean squared prediction error across features. Supply a
fixed randomly initialized target with deterministic, stateless forward
passes. The caller chooses normalization and the extrinsic reward weight.
"""
function rnd_bonus(predictor, target, observations)
    return _rnd_errors(_rnd_features(predictor,observations),
                       _rnd_features(target,observations))
end

"""
    rnd_update!(predictor, target, optimizer_state, observations)

Train only the RND predictor. Return the mean loss and per-column bonus
before this update, so a novel observation can be rewarded on first visit.
Use Flux.setup on the predictor alone and do not synchronize the target.
"""
function rnd_update!(predictor, target, optimizer_state, observations)
    _check_disjoint(predictor,target)
    frozen = _rnd_features(target,observations)
    # Capture the pre-update bonus with a single predictor forward pass.
    (loss, bonus), grad = Flux.withgradient(predictor) do model
        scores = _rnd_errors(_rnd_features(model,observations), frozen)
        return _nonnegative_mean(scores,nothing), scores
    end
    arrays = Flux.trainables(grad[1])
    isempty(arrays) && throw(ArgumentError("predictor has no gradient"))
    isfinite(loss) && all(x -> all(isfinite,x), arrays) ||
        throw(ErrorException("non-finite RND loss or gradient"))
    Flux.update!(optimizer_state,predictor,grad[1])
    return (;loss,bonus)
end
