# Prepare a rollout outside the differentiation path. Time is the first
# varying index after features, as in generalized_advantages.
function _rollout_field(x,shape,label)
    if !(x isa AbstractArray && (size(x)==shape || size(x)==(1,shape...) ||
         (length(shape)==1 && size(x)==(shape[1],1))))
        throw(DimensionMismatch("$label must have sample shape $shape"))
    end
    Base.require_one_based_indexing(x)
    return vec(x)
end

function _ppo_samples(states,actions,old_logprobs,old_values,returns,advantages,valid)
    states isa AbstractArray{<:Real} && ndims(states) in (2,3) && !isempty(states) ||
        throw(DimensionMismatch("states must have nonempty [features,samples] or [features,time,batch] shape"))
    Base.require_one_based_indexing(states)
    shape = Base.tail(size(states))
    indices = if valid === nothing
        Base.OneTo(prod(shape))
    else
        findall(_episode_flags("valid",_rollout_field(valid,shape,"valid")))
    end
    isempty(indices) && throw(ArgumentError("PPO needs at least one valid sample"))
    x = reshape(states,size(states,1),:)[:,indices]
    all(isfinite,x) || throw(ArgumentError("active states must be finite"))
    a = _rollout_field(actions,shape,"actions")[indices]
    all(i -> i isa Integer && !(i isa Bool) && i>0,a) ||
        throw(ArgumentError("active actions must be positive integer IDs"))
    function samples(y,name)
        values = _rollout_field(y,shape,name)[indices]
        all(isfinite,values) || throw(ArgumentError("active $name must be finite"))
        return values
    end
    return (;states=x, actions=a, old_logprobs=samples(old_logprobs,"old_logprobs"),
            old_values=samples(old_values,"old_values"), returns=samples(returns,"returns"),
            advantages=samples(advantages,"advantages"))
end

function _ppo_objective(model,batch,options)
    prediction = model(batch.states)
    return ppo_loss(prediction.logits,prediction.values,batch.actions,batch.old_logprobs,
                    batch.old_values,batch.returns,batch.advantages; options...)
end

function _ppo_minibatch(data,columns)
    return (;states=data.states[:,columns], actions=data.actions[columns],
            old_logprobs=data.old_logprobs[columns], old_values=data.old_values[columns],
            returns=data.returns[columns], advantages=data.advantages[columns])
end

# One scale for the whole actor-critic gradient. Normalize before squaring
# so even a vector of maximal Float32 components has a finite norm.
function _ppo_gradient(gradient,limit)
    arrays = Flux.trainables(gradient)
    isempty(arrays) && throw(ArgumentError("model has no trainable gradient"))
    peak = maximum(a->maximum(abs,a;init=0.),arrays)
    isfinite(peak) || throw(ErrorException("PPO produced a non-finite gradient"))
    iszero(peak) && return gradient,0.,1.
    scale = Float64(peak)
    unit_norm = sqrt(sum(sum(abs2,Float64.(a)./scale) for a in arrays))
    factor = min(1.,(limit/scale)/unit_norm)
    clipped = if factor<1
        Flux.fmapstructure(gradient) do leaf
            leaf isa AbstractArray{<:AbstractFloat} ? eltype(leaf).(leaf .* factor) : leaf
        end
    else
        gradient
    end
    return clipped,scale*unit_norm,factor
end

"""
    ppo_update!(model, optimizer_state, states, actions, old_logprobs, old_values,
                returns, advantages; valid=nothing, epochs=4, batch_size=64,
                max_grad_norm=0.5, target_kl=Inf, rng=Random.default_rng(), ...)

Run bounded CPU minibatch updates on a fixed rollout. The actor-critic
model returns `(logits=..., values=...)`. Inputs have [features,samples] or
[features,time,batch] shape. The other arrays follow the sample axes,
optionally with one leading singleton. Padding is removed before the model
is called. Each epoch visits every valid sample once in shuffled order.

Check KL over the entire rollout before training and between epochs.
An exceeded limit skips subsequent epochs. Completed updates are retained.
Set `max_grad_norm=Inf` to disable global gradient clipping. Additional
objective keywords follow [`ppo_loss`](@ref). Use a deterministic policy
forward pass, with the same model mode used to collect the old log probabilities.
"""
function ppo_update!(model,optimizer_state,states,actions,old_logprobs,old_values,
                     returns,advantages;valid=nothing,epochs::Integer=4,
                     batch_size::Integer=64,max_grad_norm::Real=0.5,target_kl::Real=Inf,
                     rng::AbstractRNG=Random.default_rng(),clip_ratio::Real=0.2,
                     value_clip::Real=0.2,value_coefficient::Real=0.5,
                     entropy_coefficient::Real=0.01)
    passes = _positive_integer("epochs",epochs)
    width = _positive_integer("batch_size",batch_size)
    !(max_grad_norm isa Bool) && max_grad_norm>0 && Float64(max_grad_norm)>0 ||
        throw(ArgumentError("max_grad_norm must be positive, optionally Inf"))
    !(target_kl isa Bool) && target_kl>=0 ||
        throw(ArgumentError("target_kl must be nonnegative, optionally Inf"))
    data = _ppo_samples(states,actions,old_logprobs,old_values,returns,advantages,valid)
    options = (;clip_ratio,value_clip,value_coefficient,entropy_coefficient)
    n = length(data.actions)
    initial = _ppo_objective(model,data,options)
    isfinite(initial.loss) || throw(ErrorException("non-finite initial PPO loss"))
    final = initial
    completed = updates = clipped_steps = 0
    largest_norm,smallest_scale = 0.,1.
    for _ in 1:passes
        (!isfinite(final.approximate_kl) || final.approximate_kl>target_kl) && break
        order = randperm(rng,n)
        for i in 1:min(width,n):n
            batch = _ppo_minibatch(data,@view order[i:i+min(width,n-i+1)-1])
            loss,grads = Flux.withgradient(m->_ppo_objective(m,batch,options).loss,model)
            isfinite(loss) || throw(ErrorException("PPO produced a non-finite minibatch loss"))
            gradient,magnitude,factor = _ppo_gradient(grads[1],Float64(max_grad_norm))
            Flux.update!(optimizer_state,model,gradient)
            updates += 1
            clipped_steps += factor<1
            largest_norm = max(largest_norm,magnitude)
            smallest_scale = min(smallest_scale,factor)
        end
        completed += 1
        final = _ppo_objective(model,data,options)
        isfinite(final.loss) || throw(ErrorException("non-finite post-update PPO loss"))
    end
    return (;initial,final,samples=n,updates,epochs=completed,early_stopped=completed<passes,
            clipped_steps,max_gradient_norm=largest_norm,min_gradient_scale=smallest_scale)
end
