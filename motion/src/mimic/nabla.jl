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

function physics_step(envs, x, target, epsilon)
    length(envs) == size(x,2) == size(target,2) || throw(DimensionMismatch("physics batch mismatch"))
    return hcat((simulate(env, x[:,i], target[:,i]) for (i,env) in pairs(envs))...)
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

Zygote.@adjoint function physics_step(envs, x, target, epsilon)
    length(envs) == size(x,2) == size(target,2) || throw(DimensionMismatch("physics batch mismatch"))
    lanes = [_simulation_pullback(env, x[:,i], target[:,i], epsilon) for (i,env) in pairs(envs)]
    function vjp(g)
        dx, da = zero(x), zero(target)
        Threads.@threads for i in eachindex(envs)
            dx[:,i], da[:,i] = last(lanes[i])(view(g,:,i))
        end
        return nothing, dx, da, nothing
    end
    return hcat(first.(lanes)...), vjp
end

function nabla_window(t, envs, starts, perturb, tape, epsilon)
    c = t.core
    cfg, task, policy = c.config, c.task, c.policy
    x, previous = starts.state, starts.previous_action
    weight, total = 1f0, 0f0
    for i in 1:cfg.horizon+1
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
        if i > cfg.horizon
            v = SM.predict_frozen(c.critic.model,obs,c.critic.parameters,c.critic.state)
            return mean(total .+ weight .* min.(v,SM.max_step_reward(task)/(1f0-cfg.gamma)))
        end
        raw = t.averaged.head(policy,features,goals.actor,policy.parameters)
        # The derivative with respect to this additive perturbation is the
        # full action cotangent in radians including all later feedback.
        setpoint = bound_cotangent(SM.processed_action(task,raw) .+ perturb[:,:,i])
        action = (setpoint .- task.neutral_position) ./ task.action_scale
        x = physics_step(envs,x,setpoint,epsilon)
        reward, done = SM.tracking_reward(task,x,refs[:,:,1],action,previous)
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

"""Update a residual tracker using direct simulator VJPs, no learned dynamics.
Use one independent derivative simulator per batch column. This uses replay
starts, a TD(lambda) critic, and several Adam steps on the fixed action targets.
NablaEngine.Env streams use the discrete adjoint. Only the external simulator
adapter uses the finite-difference step size `epsilon`."""
function nabla_iteration!(t::Tracker, envs; collect_steps=8, regression_steps=4,
                          delta=0.02f0, epsilon=0.0005f0)
    t.recipe.name === :nablamimic || throw(ArgumentError("construct a NablaMimic tracker first"))
    c = t.core
    cfg = c.config
    n, h = cfg.actor_batch, cfg.horizon
    length(envs) == n && length(unique(objectid.(envs))) == n &&
        !any(e -> any(x -> e === x,t.collector.envs), envs) ||
        throw(ArgumentError("one independent derivative simulator required per column"))
    epsilon > 0 && isfinite(epsilon) && regression_steps >= 1 || throw(ArgumentError("invalid window settings"))
    collection = collect!(t,collect_steps)
    starts = SM.sample_starts(c.rng,c.replay,n)
    width = size(c.critic.parameters.layer_1.weight,2)
    params = c.policy.parameters
    tape = (observations=zeros(Float32,width,n,h+1), rewards=zeros(Float32,1,n,h),
        dones=zeros(Float32,1,n,h), features=zeros(Float32,length(c.policy.sensor_moments.average),n,h),
        goals=zeros(Float32,length(c.policy.goal_moments.average),n,h), actions=zeros(Float32,c.task.joints,n,h))
    fit = Zygote.withgradient(d -> nabla_window(t,envs,starts,d,tape,epsilon),zero(tape.actions))
    isfinite(fit.val) || throw(DomainError(fit.val))
    flatten(x) = reshape(x,size(x,1),:)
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
    return (; collection, window_return=fit.val, gradient_rms=sqrt(mean(abs2,derivatives)),
        target_rms=sqrt(mean(abs2,targets.-actions)), losses, critic_loss=SM.fit_critic!(c,tape))
end
