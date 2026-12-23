"""
    continuous_ppo_logprobs(parameters, pre_tanh)

Evaluate joint log densities at fixed rollout samples. Actor rows contain
means followed by log standard deviations, clamped as in [`sac_sample`](@ref).
Keep the latent action to avoid inverting a saturated tanh. The policy
gradient holds this action fixed when the parameters change.
"""
function continuous_ppo_logprobs(parameters, pre_tanh)
    pre_tanh isa AbstractMatrix{<:Real} ||
        throw(DimensionMismatch("pre_tanh must be an action × sample matrix"))
    mu, log_std = _sac_parts(parameters, size(pre_tanh,2))
    size(mu) == size(pre_tanh) || throw(DimensionMismatch("latent actions must match policy means"))
    u = Float64.(pre_tanh)
    scale = Float64.(log_std)
    standardized = (u .- mu) .* exp.(-scale)
    gaussian = -scale .- (abs2.(standardized) .+ log(2π)) ./ 2
    log_jacobian = 2 .* (log(2) .- u .+ logsigmoid.(2 .* u))
    logp = vec(sum(gaussian .- log_jacobian; dims=1))
    all(isfinite, logp) || throw(ArgumentError("non-finite continuous PPO log density"))
    return logp
end

"""
    continuous_ppo_sample(model, states; rng=Random.default_rng(), deterministic=false)

Collect one normalized action per column from `model=(actor=...,value=...)`.
The actor has two rows per action dimension, arranged as [means; log stds].
The value head returns one scalar per sample as a vector, row or column.
Use `actions` in the environment and keep `pre_tanh`, `logprobs` and `values`
for the update. Set `deterministic=true` for evaluation only.
"""
function continuous_ppo_sample(model, states; rng::AbstractRNG=Random.default_rng(),
                               deterministic::Bool=false)
    states isa AbstractMatrix{<:Real} && !isempty(states) ||
        throw(DimensionMismatch("expected a nonempty feature × sample matrix"))
    all(isfinite,states) || throw(ArgumentError("states must be finite"))
    n = size(states,2)
    params = model.actor(states)
    mu, log_std = _sac_parts(params,n)
    # Preserve tiny standard deviations around a nonzero Float32 mean.
    pre_tanh = Float64.(mu)
    if !deterministic
        pre_tanh .+= exp.(Float64.(log_std)) .* randn(rng,size(mu))
    end
    actions = float(eltype(mu)).(tanh.(pre_tanh))
    logprobs = continuous_ppo_logprobs(params,pre_tanh)
    values = _policy_batch("values",_rollout_field(model.value(states),(n,),"values"),n)
    return (;actions,pre_tanh,logprobs,values)
end

"""
    continuous_ppo_loss(parameters, values, pre_tanh, old_logprobs,
                        old_values, returns, advantages; ...)

Clipped PPO policy and value objectives for a fixed batch. To use a
squashed-policy entropy bonus, pass independent standard normal samples as
`entropy_noise` with the shape of `pre_tanh`. The reported entropy is a
reparameterized Monte Carlo estimate, or `nothing` when no noise is supplied.
"""
function continuous_ppo_loss(parameters, values, pre_tanh, old_logprobs, old_values,
                             returns, advantages; clip_ratio::Real=0.2, value_clip::Real=0.2,
                             value_coefficient::Real=0.5, entropy_coefficient::Real=0,
                             entropy_noise=nothing)
    for x in (value_clip,value_coefficient,entropy_coefficient)
        isfinite(x) && x>=0 || throw(ArgumentError("PPO value clip and coefficients must be finite and nonnegative"))
    end
    new_logprobs = continuous_ppo_logprobs(parameters,pre_tanh)
    n = length(new_logprobs)
    policy = -mean(_policy_surrogate(new_logprobs,old_logprobs,advantages,clip_ratio))
    v = Float64.(_policy_batch("values",_rollout_field(values,(n,),"values"),n))
    old = Float64.(_policy_batch("old_values",old_values,n))
    target = Float64.(_policy_batch("returns",returns,n))
    clipped = old .+ clamp.(v .- old,-float(value_clip),float(value_clip))
    value = 0.5 * mean(max.(abs2.(v .- target),abs2.(clipped .- target)))
    entropy = if entropy_noise === nothing
        iszero(entropy_coefficient) || throw(ArgumentError("entropy bonus requires independent entropy_noise"))
        nothing
    else
        -mean(sac_sample(parameters,entropy_noise).logprobs)
    end
    loss = policy + (iszero(value_coefficient) ? 0. : value_coefficient * value) -
           entropy_coefficient * something(entropy,0.)
    return (;loss,policy_loss=policy,value_loss=value,entropy,
            approximate_kl=approximate_kl(new_logprobs,old_logprobs),
            clip_fraction=policy_clip_fraction(new_logprobs,old_logprobs;clip_ratio))
end

function _continuous_ppo_batch(states, pre_tanh, old_logprobs, old_values, returns, advantages, valid)
    states isa AbstractArray{<:Real} && ndims(states) in (2,3) && !isempty(states) ||
        throw(DimensionMismatch("states must have shape [features,samples] or [features,time,batch]"))
    shape = Base.tail(size(states))
    pre_tanh isa AbstractArray{<:Real} && ndims(pre_tanh)==ndims(states) &&
        Base.tail(size(pre_tanh)) == shape && !isempty(pre_tanh) ||
        throw(DimensionMismatch("pre_tanh must have the same sample axes as states"))
    Base.require_one_based_indexing(states,pre_tanh)
    keep = valid === nothing ? Base.OneTo(prod(shape)) :
           findall(_episode_flags("valid",_rollout_field(valid,shape,"valid")))
    isempty(keep) && throw(ArgumentError("PPO needs a valid sample"))
    x = reshape(states,size(states,1),:)[:,keep]
    u = reshape(pre_tanh,size(pre_tanh,1),:)[:,keep]
    all(isfinite,x) && all(isfinite,u) || throw(ArgumentError("active states and latent actions must be finite"))
    field(y,name) = _rollout_field(y,shape,name)[keep]
    return (;states=x,pre_tanh=u,old_logprobs=field(old_logprobs,"old_logprobs"),
            old_values=field(old_values,"old_values"),returns=field(returns,"returns"),
            advantages=field(advantages,"advantages"))
end

function _continuous_ppo_objective(model, batch, options, noise)
    params = model.actor(batch.states)
    values = model.value(batch.states)
    return continuous_ppo_loss(params,values,batch.pre_tanh,batch.old_logprobs,
                               batch.old_values,batch.returns,batch.advantages;
                               options...,entropy_noise=noise)
end

"""
    continuous_ppo_update!(model, optimizer_state, states, pre_tanh, old_logprobs,
                           old_values, returns, advantages; valid=nothing,
                           epochs=4, batch_size=64, max_grad_norm=0.5, target_kl=Inf,
                           rng=Random.default_rng(), ...)

Train both heads using `Flux.setup(optimizer,model)` and a fixed rollout.
Use [features,samples] or [features,time,batch] for states and latent actions,
with scalar fields on the sample axes. Exclude padding with `valid`. Old log
densities and values stay frozen. Shuffle every epoch and check approximate
KL on the entire rollout between epochs. With a positive entropy coefficient,
draw new independent reparameterization noise for each minibatch.
"""
function continuous_ppo_update!(model, optimizer_state, states, pre_tanh, old_logprobs,
                                old_values, returns, advantages; valid=nothing,
                                epochs::Integer=4, batch_size::Integer=64,
                                max_grad_norm::Real=0.5, target_kl::Real=Inf,
                                rng::AbstractRNG=Random.default_rng(), clip_ratio::Real=0.2,
                                value_clip::Real=0.2, value_coefficient::Real=0.5,
                                entropy_coefficient::Real=0)
    passes = _positive_integer("epochs",epochs)
    width = _positive_integer("batch_size",batch_size)
    !(max_grad_norm isa Bool) && Float64(max_grad_norm)>0 ||
        throw(ArgumentError("max_grad_norm must be positive"))
    !(target_kl isa Bool) && target_kl>=0 || throw(ArgumentError("target_kl must be nonnegative"))
    data = _continuous_ppo_batch(states,pre_tanh,old_logprobs,old_values,returns,advantages,valid)
    n = size(data.states,2)
    opts = (;clip_ratio,value_clip,value_coefficient,entropy_coefficient)
    draw(u) = iszero(entropy_coefficient) ? nothing : randn(rng,Float32,size(u))
    # Compare epochs with the same Monte Carlo noise, separate from training draws.
    probe = draw(data.pre_tanh)
    initial = final = _continuous_ppo_objective(model,data,opts,probe)
    isfinite(initial.loss) || throw(ErrorException("non-finite continuous PPO loss"))
    completed = updates = clipped_steps = 0
    max_gradient_norm, min_gradient_scale = 0., 1.
    for _ in 1:passes
        (!isfinite(final.approximate_kl) || final.approximate_kl>target_kl) && break
        order = randperm(rng,n)
        for ids in Iterators.partition(order,width)
            batch = (;states=data.states[:,ids],pre_tanh=data.pre_tanh[:,ids],
                     old_logprobs=data.old_logprobs[ids],old_values=data.old_values[ids],
                     returns=data.returns[ids],advantages=data.advantages[ids])
            noise = draw(batch.pre_tanh)
            loss, grads = Flux.withgradient(model) do candidate
                _continuous_ppo_objective(candidate,batch,opts,noise).loss
            end
            isfinite(loss) || throw(ErrorException("non-finite continuous PPO minibatch loss"))
            grad,magnitude,scale = _ppo_gradient(grads[1],Float64(max_grad_norm))
            Flux.update!(optimizer_state,model,grad)
            updates += 1
            clipped_steps += scale<1
            max_gradient_norm = max(max_gradient_norm,magnitude)
            min_gradient_scale = min(min_gradient_scale,scale)
        end
        completed += 1
        final = _continuous_ppo_objective(model,data,opts,probe)
        isfinite(final.loss) || throw(ErrorException("non-finite post-update continuous PPO loss"))
    end
    return (;initial,final,samples=n,updates,epochs=completed,early_stopped=completed<passes,
            clipped_steps,max_gradient_norm,min_gradient_scale)
end
