# Direct simulation gradients. Native Julia streams use the discrete
# dynamics pullback. External simulators keep the finite-difference adapter.
import ..NablaEngine as NE

function median_clip(g, kappa=3f0)
    isfinite(kappa) && kappa > 0 || throw(ArgumentError("invalid clipping factor"))
    norms = sqrt.(sum(abs2, g; dims=1))
    limit = kappa * median(vec(norms))
    return g .* min.(1f0, limit ./ max.(norms, eps(Float32)^2))
end
bound_cotangent(a) = a
Zygote.@adjoint bound_cotangent(a) = a, g -> (median_clip(g),)

function regression_targets(a, g, delta)
    delta > 0 && isfinite(delta) || throw(ArgumentError("invalid RMS target"))
    clipped = median_clip(g)
    rms = sqrt(mean(abs2, clipped))
    isfinite(rms) || throw(DomainError(rms))
    return rms == 0 ? copy(a) : a .+ (delta / rms) .* clipped
end

function simulate(env, x, target)
    SM.reset!(env, x)
    return SM.step!(env, target)
end

# Derivative rollouts do not change a native environment's clock or state.
simulate(env::NE.Env, x, target) = eltype(x).(NE.transition(env.model,x,target))

physics_step(envs,x,target,epsilon) = physics_step(envs,x,target,epsilon,trues(length(envs)))

# Finished lanes are identity maps. Never step them or finite-difference
# a simulator after its reference clip has ended.
function physics_step(envs, x, target, epsilon, active)
    length(active) == length(envs) == size(x,2) == size(target,2) || throw(DimensionMismatch("physics batch mismatch"))
    return hcat((active[i] ? simulate(env, x[:,i], target[:,i]) : x[:,i] for (i,env) in pairs(envs))...)
end

function _simulation_pullback(env, state, action, epsilon)
    result = simulate(env,state,action)
    function vjp(g)
        dx, da = zero(state), zero(action)
        for (src, dst) in ((state, dx), (action, da)), j in eachindex(src)
            original = src[j]
            src[j] = original + epsilon
            plus = simulate(env, state, action)
            src[j] = original - epsilon
            minus = simulate(env, state, action)
            src[j] = original
            dst[j] = sum(g .* (plus .- minus)) / (2epsilon)
        end
        return dx,da
    end
    return result,vjp
end

function _simulation_pullback(env::NE.Env, state, action, _epsilon)
    result, back = NE._with_pullback(env.model,state,action)
    return eltype(state).(result), back
end

Zygote.@adjoint function physics_step(envs, x, target, epsilon, active)
    length(active) == length(envs) == size(x,2) == size(target,2) || throw(DimensionMismatch("physics batch mismatch"))
    lanes = [active[i] ? _simulation_pullback(env, x[:,i], target[:,i], epsilon) : (x[:,i],nothing)
             for (i,env) in pairs(envs)]
    function vjp(g)
        dx, da = zero(x), zero(target)
        Threads.@threads for i in eachindex(envs)
            if active[i]
                dx[:,i], da[:,i] = last(lanes[i])(view(g,:,i))
            else
                dx[:,i] .= view(g,:,i)
            end
        end
        return nothing, dx, da, nothing, nothing
    end
    return hcat(first.(lanes)...), vjp
end

# A replay frame indexes the next target, so the final frame is itself a
# valid action. The actor must not learn to keep tracking a padded last
# frame. Keep this distinct from the historical bootstrapped objective.
function window_lengths(library, starts)
    return [size(library.clips[c],2) - f + 1
            for (c,f) in zip(starts.clip,starts.frame)]
end

# Exclude finished lanes when computing the median. Otherwise a majority
# of zero cotangents would also zero out the last active lane.
bound_cotangent(a, active) = a
Zygote.@adjoint function bound_cotangent(a, active)
    function back(g)
        dx = zeros(eltype(g),size(g))
        dx[:,active] .= median_clip(g[:,active])
        return dx,nothing
    end
    return a,back
end

function nabla_window(t, envs, starts, perturb, tape, epsilon, bootstrap::Bool=true)
    c = t.core
    cfg, task, policy = c.config, c.task, c.policy
    x, previous = starts.state, starts.previous_action
    lengths = Zygote.ignore() do
        bootstrap ? fill(cfg.horizon,length(envs)) : window_lengths(c.library,starts)
    end
    horizon = min(cfg.horizon,maximum(lengths))
    weight, total = 1f0, 0f0
    for i in 1:horizon+1
        refs = Zygote.ignore() do
            SM.motion_window(c.library.clips, starts.clip, starts.frame, cfg.goal_frames,
                cfg.goal_stride; advance=i-1)
        end
        features = SM.state_features(task,x)
        goals = SM.policy_goal(task,x,refs)
        obs = vcat(features,goals.critic)
        Zygote.ignore() do
            tape.observations[:,:,i] .= obs
        end
        if i > horizon
            # A frozen critic can still send a large state gradient through
            # the simulator. Omit the terminal prediction entirely in a
            # finite window, while keeping observations for TD(lambda).
            bootstrap || return mean(total)
            v = SM.predict_frozen(c.critic.model,obs,c.critic.parameters,c.critic.state)
            return mean(total .+ weight .* min.(v,SM.max_step_reward(task)/(1f0-cfg.gamma)))
        end
        raw = t.averaged.head(policy,features,goals.actor,policy.parameters)
        # The derivative with respect to this additive perturbation is the
        # full action cotangent in radians including all later feedback.
        active = lengths .>= i
        target = SM.processed_action(task,raw) .+ perturb[:,:,i]
        setpoint = all(active) ? bound_cotangent(target) : bound_cotangent(target,active)
        action = (setpoint .- task.neutral_position) ./ task.action_scale
        x = physics_step(envs,x,setpoint,epsilon,active)
        reward, done = SM.tracking_reward(task,x,refs[:,:,1],action,previous)
        if !bootstrap
            # Terminal only at a real clip boundary. A window that ends
            # earlier can still bootstrap the critic's own TD target.
            done = ifelse.(transpose(lengths .<= i),1f0,done)
        end
        Zygote.ignore() do
            tape.rewards[:,:,i] .= reward
            tape.dones[:,:,i] .= done
            tape.features[:,:,i] .= features
            tape.goals[:,:,i] .= goals.actor
            tape.actions[:,:,i] .= setpoint
        end
        total = total .+ weight .* reward
        weight = weight .* cfg.gamma .* (1f0 .- done)
        previous = action
    end
end

function nabla_defaults(balance::Bool)
    return (objective=balance ? :window : :bootstrap, target_rms=0.02f0)
end

function reward_return(tape,gamma)
    total,weight = 0f0,1f0
    for i in axes(tape.rewards,3)
        total = total .+ weight .* tape.rewards[:,:,i]
        weight = weight .* gamma .* (1f0 .- tape.dones[:,:,i])
    end
    return mean(total)
end

"""Update a residual tracker using direct simulator VJPs, no learned dynamics.
Use one independent derivative simulator per batch column. This uses replay
starts, a TD(lambda) critic, and several Adam steps on the fixed action targets.
NablaEngine.Env streams use the discrete adjoint. Only the external simulator
adapter uses the finite-difference step size `epsilon`.

With G1 balance, the actor defaults to `:window` (discounted simulated
rewards up to the clip end). Both modes default to the original
0.02 rad RMS regression displacement. The historical `:bootstrap` objective also differentiates the
terminal value estimate and holds the final pose beyond the clip end.
The critic is fitted separately in both modes."""
function nabla_iteration!(t::Tracker, envs; collect_steps=8, regression_steps=4,
                          objective=nabla_defaults(t.averaged.head isa G1Balance).objective,
                          delta=nabla_defaults(t.averaged.head isa G1Balance).target_rms,
                          epsilon=0.0005f0)
    t.recipe.name === :nablamimic || throw(ArgumentError("construct a NablaMimic tracker first"))
    c = t.core
    cfg = c.config
    n, h = cfg.actor_batch, cfg.horizon
    length(envs) == n && length(unique(objectid.(envs))) == n &&
        !any(e -> any(x -> e === x,t.collector.envs), envs) ||
        throw(ArgumentError("one independent derivative simulator required per column"))
    epsilon > 0 && isfinite(epsilon) && regression_steps >= 1 || throw(ArgumentError("invalid window settings"))
    objective in (:bootstrap,:window) || throw(ArgumentError("unknown NablaMimic actor objective"))
    isfinite(delta) && delta > 0 || throw(ArgumentError("invalid RMS target"))
    bootstrap = objective === :bootstrap
    collection = collect!(t,collect_steps)
    starts = SM.sample_starts(c.rng,c.replay,n)
    valid = if !bootstrap
        lengths = window_lengths(c.library,starts)
        h = min(h,maximum(lengths))
        vec(lengths .>= transpose(1:h))
    end
    width = size(c.critic.parameters.layer_1.weight,2)
    params = c.policy.parameters
    tape = (observations=zeros(Float32,width,n,h+1), rewards=zeros(Float32,1,n,h),
        dones=zeros(Float32,1,n,h), features=zeros(Float32,length(c.policy.sensor_moments.average),n,h),
        goals=zeros(Float32,length(c.policy.goal_moments.average),n,h), actions=zeros(Float32,c.task.joints,n,h))
    fit = Zygote.withgradient(d -> nabla_window(t,envs,starts,d,tape,epsilon,bootstrap),zero(tape.actions))
    isfinite(fit.val) || throw(DomainError(fit.val))
    function flatten(x)
        batch = reshape(x,size(x,1),:)
        return isnothing(valid) ? batch : batch[:,valid]
    end
    actions, derivatives = flatten(tape.actions), flatten(only(fit.grad))
    targets = regression_targets(actions,derivatives,delta)
    sensors, goals = flatten(tape.features), flatten(tape.goals)
    losses = Float32[]
    for _ in 1:regression_steps
        result = Zygote.withgradient(params) do p
            raw = t.averaged.head(c.policy,sensors,goals,p)
            mean(abs2,SM.processed_action(c.task,raw) .- targets)
        end
        grad = only(result.grad)
        isfinite(result.val) && isfinite(SM.gradient_energy(grad)) || throw(DomainError(result.val))
        Optimisers.update!(c.actor_optimizer,params,grad)
        push!(losses,result.val)
    end
    t.iteration += 1
    average!(t.averaged.base.parameters,params,t.iteration == 1 ? 0f0 : t.recipe.decay)
    rewards = reward_return(tape,cfg.gamma)
    return (; collection, window_return=fit.val, reward_return=rewards, bootstrap_return=fit.val-rewards,
        samples=size(actions,2), gradient_rms=sqrt(mean(abs2,derivatives)),
        target_rms=sqrt(mean(abs2,targets.-actions)), losses, critic_loss=SM.fit_critic!(c,tape; valid))
end
