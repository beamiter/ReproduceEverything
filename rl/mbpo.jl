# Short branched model rollouts for SAC. All replay arrays are CPU arrays
# with one transition per column and one scalar reward and flag per sample.
function _mbpo_limits(lo,hi)
    a,b = _finite_float32("min_log_std",lo),_finite_float32("max_log_std",hi)
    a < b && exp(a) > 0 && isfinite(exp(b)) ||
        throw(ArgumentError("expected ordered bounds with positive finite Float32 scales"))
    return a,b
end

"""
    MBPOEnsemble(models::Tuple; learning_rate=0.001, min_log_std=-5, max_log_std=1)

Independent Gaussian dynamics networks and Adam states. Each network
maps [state; action] columns to means followed by log standard deviations
for [next_state - state; reward]. Use deterministic columnwise networks.
All members participate in rollouts. Termination is supplied separately.
"""
struct MBPOEnsemble{M,O}
    models::M
    opts::O
    min_log_std::Float32
    max_log_std::Float32
    function MBPOEnsemble(models::Tuple; learning_rate::Real=0.001,
                          min_log_std::Real=-5, max_log_std::Real=1)
        length(models) >= 2 || throw(ArgumentError("expected at least two dynamics models"))
        _check_disjoint(models...)
        rate = _positive_f32("learning_rate",learning_rate)
        a,b = _mbpo_limits(min_log_std,max_log_std)
        opts = map(m -> Flux.setup(Flux.Adam(rate),m),models)
        new{typeof(models),typeof(opts)}(models,opts,a,b)
    end
end

function _mbpo_parts(parameters,d,n,lo,hi)
    parameters isa AbstractMatrix{<:Real} && size(parameters)==(2d,n) ||
        throw(DimensionMismatch("dynamics output must contain a mean and log scale for every target"))
    all(isfinite,parameters) || throw(ArgumentError("non-finite dynamics prediction"))
    return parameters[1:d,:], clamp.(parameters[d+1:end,:],lo,hi)
end

"""
    mbpo_nll(parameters, targets; min_log_std=-5, max_log_std=1)

Diagonal Gaussian negative log likelihood, summed over state-delta and
reward coordinates and averaged over samples. Includes the normalizing
constant. Log standard deviations are clipped to the stated bounds.
"""
function mbpo_nll(parameters,targets;min_log_std::Real=-5,max_log_std::Real=1)
    targets isa AbstractMatrix{<:Real} && !isempty(targets) ||
        throw(DimensionMismatch("targets must be a nonempty feature × batch matrix"))
    all(isfinite,targets) || throw(ArgumentError("non-finite dynamics target"))
    lo,hi = _mbpo_limits(min_log_std,max_log_std)
    mu,ls = _mbpo_parts(parameters,size(targets)...,lo,hi)
    z = (Float64.(mu) .- Float64.(targets)) .* exp.(-Float64.(ls))
    terms = 0.5 .* (z.^2 .+ log(2π)) .+ ls
    return mean(sum(terms;dims=1))
end

function _mbpo_replay(data)
    b = _continuous_batch(data.states,data.actions,data.rewards,data.next_states,data.terminated,1f0)
    # Restore the full successor matrix. SAC never reads terminal columns,
    # but model fitting requires the actual final observation as a label.
    return (;b.states,b.actions,b.rewards,next_states=Matrix{Float32}(data.next_states),b.terminated)
end

"""
    mbpo_fit!(ensemble, real; epochs=1, rng=Random.default_rng())

Fit only on real replay `(;states,actions,rewards,next_states,terminated)`.
Include the final pre-reset observation even for terminal transitions.
Each member draws its own full-size bootstrap sample with replacement,
held fixed across the requested full-batch epochs. Return the bootstrap
indices and the first and last pre-step losses per member.
"""
function mbpo_fit!(ensemble::MBPOEnsemble,real;epochs::Integer=1,
                   rng::AbstractRNG=Random.default_rng())
    passes = _positive_integer("epochs",epochs)
    b = _mbpo_replay(real)
    x = vcat(b.states,b.actions)
    y = vcat(b.next_states .- b.states,reshape(b.rewards,1,:))
    all(isfinite,y) || throw(ArgumentError("fitting requires finite state deltas, including terminal rows"))
    n = size(x,2)
    indices = map(_ -> rand(rng,1:n,n),ensemble.models)
    samples = map(i -> (x[:,i],y[:,i]),indices)
    initial = zeros(length(indices))
    losses = similar(initial)
    for epoch in 1:passes
        steps = map(ensemble.models,samples) do model, sample
            _rl_gradient(model) do m
                mbpo_nll(m(sample[1]),sample[2];min_log_std=ensemble.min_log_std,
                         max_log_std=ensemble.max_log_std)
            end
        end
        for (i,(loss,grad)) in pairs(steps)
            epoch == 1 && (initial[i] = loss)
            losses[i] = loss
            Flux.update!(ensemble.opts[i],ensemble.models[i],grad)
        end
    end
    return (;indices,initial,losses)
end

function _mbpo_draw(ensemble,x,u,rng)
    inputs = vcat(x,u)
    d,n = size(x)
    members = rand(rng,1:length(ensemble.models),n)
    noise = randn(rng,Float32,d+1,n)
    draw = similar(noise)
    for (i,model) in pairs(ensemble.models)
        cols = findall(==(i),members)
        isempty(cols) && continue
        mu,ls = _mbpo_parts(model(inputs[:,cols]),d+1,length(cols),
                            ensemble.min_log_std,ensemble.max_log_std)
        draw[:,cols] = mu .+ exp.(ls) .* noise[:,cols]
    end
    next = x .+ draw[1:d,:]
    all(isfinite,draw) && all(isfinite,next) || throw(ArgumentError("non-finite simulated transition"))
    return next,draw[end,:],members
end

"""
    mbpo_rollout(ensemble, agent, real; starts=64, horizon=1,
                 terminate=(state,action,successor)->false, rng=...)

Branch from uniformly sampled real pre-action states with replacement.
At each step sample a fresh SAC action, a uniform member per live branch
and Gaussian state-delta/reward noise. The pure termination callback takes
three vectors and returns Bool. Keep terminal transitions but stop those
branches immediately. A horizon cutoff alone is not terminal. Returns
synthetic replay in time-major groups plus root indices, branch IDs, member
IDs and step numbers for auditing. No gradients pass through simulation.
"""
function mbpo_rollout(ensemble::MBPOEnsemble,agent::SACAgent,real;starts::Integer=64,
                       horizon::Integer=1,terminate=(s,a,y)->false,
                       rng::AbstractRNG=Random.default_rng())
    count = _positive_integer("starts",starts)
    length_limit = _positive_integer("horizon",horizon)
    capacity = Base.checked_mul(count,length_limit)
    data = _mbpo_replay(real)
    roots = rand(rng,1:size(data.states,2),count)
    active = collect(1:count)
    x = data.states[:,roots]
    states = similar(data.states,size(x,1),capacity)
    actions = similar(data.actions,size(data.actions,1),capacity)
    next_states = similar(states)
    rewards,terminated = Vector{Float32}(undef,capacity),falses(capacity)
    branches,members,steps = ntuple(_ -> Vector{Int}(undef,capacity),3)
    used = 0
    for step in 1:length_limit
        u = sac_action(agent,x;rng)
        size(u,1) == size(actions,1) || throw(DimensionMismatch("SAC and replay action dimensions differ"))
        next,r,ids = _mbpo_draw(ensemble,x,u,rng)
        slots = used+1:used+length(active)
        states[:,slots],actions[:,slots],next_states[:,slots] = x,u,next
        rewards[slots],branches[slots],members[slots] = r,active,ids
        steps[slots] .= step
        for (j,k) in enumerate(slots)
            done = terminate(x[:,j],u[:,j],next[:,j])
            done isa Bool || throw(ArgumentError("termination callback must return Bool"))
            terminated[k] = done
        end
        used += length(active)
        keep = findall(!,terminated[slots])
        isempty(keep) && break
        active,x = active[keep],next[:,keep]
    end
    cols = 1:used
    return (;states=states[:,cols],actions=actions[:,cols],rewards=rewards[cols],
            next_states=next_states[:,cols],terminated=terminated[cols],roots,
            branches=branches[cols],members=members[cols],steps=steps[cols])
end

"""
    mbpo_update!(agent, real, synthetic; real_count=32, model_count=32, rng=...)

Sample the requested positive numbers of real and synthetic transitions
independently with replacement. Perform one standard SAC update on their
concatenation (real first), returning SAC metrics and both sets of indices.
The caller controls when to refit the ensemble and refresh synthetic replay.
"""
function mbpo_update!(agent::SACAgent,real,synthetic;real_count::Integer=32,
                      model_count::Integer=32,rng::AbstractRNG=Random.default_rng())
    nr = _positive_integer("real_count",real_count)
    nm = _positive_integer("model_count",model_count)
    a,b = _mbpo_replay(real),_mbpo_replay(synthetic)
    size(a.states,1)==size(b.states,1) && size(a.actions,1)==size(b.actions,1) ||
        throw(DimensionMismatch("real and model replay dimensions must agree"))
    i = rand(rng,1:length(a.rewards),nr)
    j = rand(rng,1:length(b.rewards),nm)
    stats = sac_update!(agent,hcat(a.states[:,i],b.states[:,j]),hcat(a.actions[:,i],b.actions[:,j]),
                        vcat(a.rewards[i],b.rewards[j]),hcat(a.next_states[:,i],b.next_states[:,j]),
                        vcat(a.terminated[i],b.terminated[j]);rng)
    return (;stats...,real_indices=i,model_indices=j)
end
