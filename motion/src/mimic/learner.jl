function training_windows(t)
    c, cfg = t.core, t.core.config
    return map(1:cfg.wm_updates) do _
        batch = SM.sample_sequences(c.rng, c.replay, cfg.wm_steps, cfg.wm_batch)
        if !isnothing(t.mirror)
            mirror!(batch, t.mirror, 1:div(cfg.wm_batch, 2))
        end
        batch
    end
end

function update_world!(trainer, opt, batches)
    loss = 0f0
    for batch in batches
        p = trainer.dynamics.parameters
        fit = Zygote.withgradient(params -> SM.world_model_loss(trainer, batch, params), p)
        isfinite(fit.val) || throw(DomainError(fit.val, "world model loss"))
        update!(opt, p, only(fit.grad), trainer.config.learning_rate)
        loss += fit.val
    end
    return loss / length(batches)
end

function update_policy!(t, trainer, starts, rate)
    result = SM.policy_gradient(trainer, starts; control=t.averaged.head, contacts=t.contacts)
    # The live actor is immutable during collection. Only commit its gradient
    # once both the collector and the world-model stage have finished.
    loss = SM.fit_critic!(trainer, result.trace)
    return (; gradient=result.gradient, metrics=(; result.imagined_return,
        result.actor_grad_norm, critic_loss=loss, actor_rate=rate))
end

# Freeze only the sensors, dynamics and policy used for imagination. Pre-sampling
# isolates the RNG and protects training windows from circular buffer overwrites.
function parallel_stages!(t, steps, rate)
    c = t.core
    batches = training_windows(t)
    starts = SM.sample_starts(c.rng, c.replay, c.config.actor_batch)
    world = (; c.task, c.config, c.dynamics,
        dynamics_state_moments=deepcopy(c.dynamics_state_moments),
        dynamics_action_moments=deepcopy(c.dynamics_action_moments))
    actor = (; world..., dynamics=deepcopy(c.dynamics), policy=deepcopy(c.policy),
        c.library, c.model_clips, c.critic, rng=MersenneTwister(rand(c.rng, UInt32)))
    local collect_job, world_job, actor_job
    @sync begin
        collect_job = Threads.@spawn collect!(t, steps)
        world_job = Threads.@spawn update_world!(world, t.world_opt, batches)
        actor_job = Threads.@spawn update_policy!(t, actor, starts, rate)
    end
    return fetch(collect_job), fetch(world_job), fetch(actor_job)
end

function train_iteration!(t::Tracker; collect_steps=16, probe_env=nothing)
    r, c = t.recipe, t.core
    r.name === :nablamimic && throw(ArgumentError("use nabla_iteration! with independent simulators"))
    i = t.iteration + 1
    probe = nothing
    if r.scheduled && r.probe_share > 0 && i >= r.probe_start && (i-r.probe_start) % r.probe_every == 0
        isnothing(probe_env) && throw(ArgumentError("supply probe_env for evaluation-guided resets"))
        probe = probe!(t, probe_env)
    end
    t.iteration = i
    ready() = !isempty(SM.sequence_pool(c.replay, c.config.wm_steps))
    rate = c.config.learning_rate * actor_multiplier(r, i, t.decay_at)
    parallel = r.parallel && ready()
    if parallel
        collection, wm_loss, actor = parallel_stages!(t, collect_steps, rate)
    else
        collection = collect!(t, collect_steps)
        ready() || return (; collection, probe, parallel, update=nothing)
        wm_loss = update_world!(c, t.world_opt, training_windows(t))
        starts = SM.sample_starts(c.rng, c.replay, c.config.actor_batch)
        actor = update_policy!(t, c, starts, rate)
    end
    update!(t.actor_opt, c.policy.parameters, actor.gradient, rate; actor=true)
    average!(t.averaged.base.parameters, c.policy.parameters, t.actor_opt.step == 1 ? 0f0 : r.decay)
    if r.scheduled && t.decay_at == 0 &&
            (i >= r.deadline || something(collection.episode_return, -Inf32) >= r.trigger)
        t.decay_at = i
    end
    return (; collection, probe, parallel, update=(; wm_loss, actor.metrics...))
end
