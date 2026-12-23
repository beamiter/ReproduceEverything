# Intrinsic Curiosity Module for discrete actions. Unlike a TD backup,
# both observations are mandatory, even on a terminal transition.
function _icm_inputs(states,actions,next_states)
    states isa AbstractMatrix{<:Real} && next_states isa AbstractMatrix{<:Real} &&
        !isempty(states) && size(states)==size(next_states) ||
        throw(DimensionMismatch("expected matching nonempty feature × batch matrices"))
    Base.require_one_based_indexing(states,next_states)
    all(isfinite,states) && all(isfinite,next_states) ||
        throw(ArgumentError("ICM needs actual finite successor observations"))
    ids = _rollout_field(actions,(size(states,2),),"actions")
    all(a -> a isa Integer && !(a isa Bool) && 1 <= a <= typemax(Int),ids) ||
        throw(ArgumentError("expected positive integer action IDs"))
    return Int.(ids)
end

function _icm_scores(model,x,actions,y)
    z, following = model.encoder(x), model.encoder(y)
    n = size(x,2)
    z isa AbstractMatrix && !isempty(z) && size(z,2)==n && size(z)==size(following) ||
        throw(DimensionMismatch("encoder must return one feature column per sample"))
    logits = model.inverse(vcat(z,following))
    logits isa AbstractMatrix && !isempty(logits) && size(logits,2)==n ||
        throw(DimensionMismatch("inverse model must output action × batch logits"))
    all(isfinite,logits) || throw(ArgumentError("non-finite inverse logits"))
    inverse_loss = -mean(action_logprobs(Float64.(logits),actions))
    labels = Float32.(reshape(1:size(logits,1),:,1) .== reshape(actions,1,:))
    predicted = model.forward(vcat(z,labels))
    size(predicted)==size(following) ||
        throw(DimensionMismatch("forward model must predict the successor features"))
    # Inverse dynamics trains both encodings. The forward objective treats
    # the successor as a fixed target, retaining the current-state gradient.
    residual = Float64.(predicted) .- Flux.Zygote.dropgrad(Float64.(following))
    errors = vec(sum(abs2,residual;dims=1)) ./ 2
    all(isfinite,errors) || throw(ArgumentError("non-finite forward errors"))
    return inverse_loss,errors
end

"""
    icm_bonus(model, states, actions, next_states; eta=1)

Return eta/2 times the squared forward prediction error per transition.
The named tuple model contains encoder, inverse and forward networks.
Supply actual next observations, never a post-reset state or NaN padding.
"""
function icm_bonus(model, states, actions, next_states; eta=1)
    scale = _positive_f32("eta",eta)
    ids = _icm_inputs(states,actions,next_states)
    return scale .* last(_icm_scores(model,states,ids,next_states))
end

"""
    icm_update!(model, opt, states, actions, next_states; beta=0.2, eta=1)

Fit the shared encoder and inverse and forward dynamics. The inverse model
reads both feature columns. The forward model reads the current feature
and a one-hot action. beta weights forward MSE and 1-beta weights inverse
cross entropy. eta scales the pre-update bonus but does not scale gradients.
"""
function icm_update!(model,opt,states,actions,next_states;beta::Real=0.2,eta=1)
    !(beta isa Bool) && 0 <= beta <= 1 || throw(ArgumentError("beta must be in [0,1]"))
    scale = _positive_f32("eta",eta)
    _check_disjoint(model.encoder,model.inverse,model.forward)
    ids = _icm_inputs(states,actions,next_states)
    (loss,inverse_loss,forward_loss,bonus),grads = Flux.withgradient(model) do m
        inverse,errors = _icm_scores(m,states,ids,next_states)
        forward = mean(errors)
        ((1-beta)*inverse + beta*forward,inverse,forward,scale .* errors)
    end
    arrays = Flux.trainables(grads[1])
    !isempty(arrays) && isfinite(loss) && all(isfinite,bonus) &&
        all(g -> all(isfinite,g),arrays) || throw(ErrorException("invalid ICM loss or gradient"))
    Flux.update!(opt,model,grads[1])
    return (;loss,inverse_loss,forward_loss,bonus)
end
