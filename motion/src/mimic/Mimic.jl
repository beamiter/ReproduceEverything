"""SuperMimic variants for reference tracking. All matrices are features × batch."""
module Mimic

using Random, Statistics, Serialization
import Zygote, Optimisers
import ..SuperMimic as SM

export InstantTrack, BlinkMimic, XMimic, NablaMimic, DeltaMimic, Tracker, collect!, train_iteration!, nabla_iteration!, evaluate!,
       probe!, deploy, policy_action, save_policy, load_policy, evaluate_library!, refresh_curriculum!,
       distill_policy, distillation_error, dagger_policy, cem_refine!,
       G1Balance, balance_target, with_balance

include("optim.jl")
include("sampling.jl")
include("xla.jl")

# InstantTrack's residual / Muon / EMA baseline, before the BlinkMimic schedule.
Base.@kwdef struct Recipe
    name::Symbol
    scheduled::Bool = false
    parallel::Bool = false
    decay::Float32 = 0.995f0
    trigger::Float32 = 0.75f0
    deadline::Int = 1400
    ramp::Int = 300
    probe_start::Int = 1000
    probe_every::Int = 125
    tile::Int = 300
    lead::UnitRange{Int} = 200:450
    probe_share::Float32 = 0.15f0
    balance_clips::Bool = false
end

InstantTrack(; kwargs...) = Recipe(; name=:instanttrack, kwargs...)
BlinkMimic(; kwargs...) = Recipe(; name=:blinkmimic, scheduled=true, kwargs...)
XMimic(; kwargs...) = Recipe(; name=:xmimic, scheduled=true, parallel=true, kwargs...)
NablaMimic(; kwargs...) = Recipe(; name=:nablamimic, decay=0f0, kwargs...)
"""Local spelling for ∇Mimic. Checkpoints and scores use the upstream name `nablamimic`."""
const DeltaMimic = NablaMimic

struct Residual
    neutral::Vector{Float32}
    scale::Vector{Float32}
end
function (head::Residual)(policy, features, goals, parameters)
    raw = SM.predict_action(policy, features, goals, parameters)
    target = (goals[1:length(head.scale), :] .- head.neutral) ./ head.scale
    return clamp.(target .+ raw, -policy.action_clip, policy.action_clip)
end

include("balance.jl")

struct Policy{P}
    base::P
    head::Union{Residual,G1Balance}
    method::Symbol
end

"""Return a copy of a G1 NablaMimic policy with standing feedback enabled
or disabled. The learned residual and its normalization statistics are
preserved. Supply the same joint order used when training the checkpoint."""
function with_balance(policy::Policy, task::SM.GenCoordTask, joint_names; enabled::Bool=true)
    policy.method === :nablamimic || throw(ArgumentError("G1 feedback requires NablaMimic"))
    _check_distill_policy(policy,task)
    controller = G1Balance(task,joint_names)
    head = enabled ? controller : Residual(copy(task.neutral_position),copy(task.action_scale))
    return Policy(deepcopy(policy.base),head,policy.method)
end

function policy_action(policy::Policy, task, state, refs)
    size(refs, 3) == policy.base.goal_frames || throw(DimensionMismatch("incorrect reference window"))
    return policy.head(policy.base, SM.state_features(task, state), SM.actor_goal(task, state, refs),
        policy.base.parameters)
end

mutable struct Tracker{T,C,M,L,P}
    recipe::Recipe
    core::T
    collector::C
    mirror::M
    contacts::L
    averaged::P
    bins::ResetBins
    actor_opt::MuonAdam
    world_opt::MuonAdam
    iteration::Int
    decay_at::Int
    episode_returns::Vector{Float32}
    episode_steps::Vector{Int}
    probe_rng::MersenneTwister
end

"""Create a tracker for independent simulator streams with the same robot.
Use tracked body indices for feet and supply the joint names for reflection.
With `balance=true`, G1 NablaMimic uses the same standing feedback in
collection, differentiable windows, regression and deployment."""
function Tracker(recipe::Recipe, envs, library; config=SM.TrainingConfig(learning_rate=4f-4),
                 rng=MersenneTwister(1), joint_names=nothing, feet=nothing, balance::Bool=false)
    !isempty(envs) || throw(ArgumentError("no simulators"))
    all(>(0), (recipe.ramp, recipe.deadline, recipe.tile, recipe.probe_start, recipe.probe_every)) &&
        !isempty(recipe.lead) && first(recipe.lead) >= 0 && 0 <= recipe.decay < 1 &&
        0 <= recipe.probe_share <= 1 || throw(ArgumentError("invalid tracking schedule"))
    task = first(envs).task
    balance && recipe.name !== :nablamimic && throw(ArgumentError("G1 feedback requires NablaMimic"))
    if balance
        all(e -> !hasproperty(e,:joint_names) || e.joint_names == joint_names, envs) ||
            throw(ArgumentError("balance controller and simulator joint orders must match"))
    end
    head = balance ? G1Balance(task,joint_names) : Residual(task.neutral_position, task.action_scale)
    all(x -> isfinite(x) && x > 0, task.action_scale) || throw(ArgumentError("nonpositive action scale"))
    core = SM.Trainer(task, library; config, rng, position_residual=true)
    small_output!(core.policy.parameters.decoder)
    small_output!(core.dynamics.parameters)
    actor = MuonAdam(core.policy.parameters.encoder, core.policy.parameters.decoder)
    wm = MuonAdam(core.dynamics.parameters)
    mirror = isnothing(joint_names) ? nothing : Mirror(task, joint_names)
    contacts = isnothing(feet) ? nothing : FootLabels(task, library, feet)
    bins = ResetBins(library, task.dt)
    collector = SM.Collector(envs, core;
        sampler=r -> draw_start(r, bins, 0f0; balance_clips=recipe.balance_clips))
    averaged = Policy(deepcopy(core.policy), head, recipe.name)
    return Tracker(recipe, core, collector, mirror, contacts, averaged, bins, actor, wm,
        0, 0, zeros(Float32, length(envs)), zeros(Int, length(envs)), MersenneTwister(rand(rng, UInt32)))
end

function actor_multiplier(recipe, iteration, start)
    !recipe.scheduled && return 1f0
    start == 0 && return 4f0
    return 4f0 - 3f0 * clamp(Float32((iteration - start) / recipe.ramp), 0f0, 1f0)
end

function collect!(t::Tracker, steps)
    b, c = t.bins, t.core
    completed = Float32[]
    function feedback(i, clip, frame, reward, failed, done)
        # Compare normalized episode returns to the rate-decay threshold.
        r = reward / (5f0 * c.task.dt)
        t.episode_returns[i] += r
        t.episode_steps[i] += 1
        j = bin(b, clip, frame - 1)
        b.quality[j] = 0.8f0 * b.quality[j] + 0.2f0 * clamp(r, 0f0, 1f0)
        failed && spread!(b.falls, b, clip, frame - 1, 1)
        if done
            push!(completed, t.episode_returns[i] / t.episode_steps[i])
            t.episode_returns[i] = 0
            t.episode_steps[i] = 0
        end
    end
    b.falls .*= 0.999f0^steps
    resets = isempty(b.clip_weights) ? nothing : zeros(Int, length(b.first_bin))
    function sampler(rng)
        start = draw_start(rng, b, t.recipe.probe_share; balance_clips=t.recipe.balance_clips)
        isnothing(resets) || (resets[start.clip] += 1)
        return start
    end
    info = SM.collect!(c, t.collector, steps; control=t.averaged.head, sampler, feedback)
    summary = (; info..., episode_return=isempty(completed) ? nothing : mean(completed))
    return isnothing(resets) ? summary : (; summary..., clip_resets=resets)
end

"""
    deploy(tracker; online=false)

Snapshot the deployment policy, or the current optimizer weights with
`online=true`. Both use the same, latest input statistics. Neither
snapshot shares mutable arrays with the trainer.
"""
function deploy(t::Tracker; online::Bool=false)
    online && return deepcopy(Policy(t.core.policy,t.averaged.head,t.recipe.name))
    model = deepcopy(t.averaged)
    # Inference normalizers are empirical statistics, not gradient parameters.
    for field in (:sensor_moments, :goal_moments)
        dst, src = getproperty(model.base, field), getproperty(t.core.policy, field)
        dst.average .= src.average
        dst.variance .= src.variance
        dst.count = src.count
    end
    return model
end

function save_policy(path, policy::Policy)
    mkpath(dirname(abspath(path)))
    format = policy.head isa G1Balance ? :g1_balance_v1 : :residual_v1
    serialize(path, (; format, policy))
    return path
end
function load_policy(path)
    checkpoint = deserialize(path)
    checkpoint.policy isa Policy &&
        checkpoint.format === (checkpoint.policy.head isa G1Balance ? :g1_balance_v1 : :residual_v1) ||
        throw(ArgumentError("not a residual tracking checkpoint"))
    return checkpoint.policy
end

"""No exploration or online updates. Start at a reset frame, then track its successor."""
function evaluate!(env, policy::Policy, library; clip=1, start=1, steps=typemax(Int))
    task, p = env.task, policy.base
    data = library.clips[clip]
    1 <= start < size(data, 2) && steps > 0 || throw(ArgumentError("invalid evaluation interval"))
    SM.reset!(env, data[:, start])
    previous = zeros(Float32, task.joints, 1)
    total, n, failed = 0f0, 0, false
    requested = min(steps, size(data, 2)-start)
    for frame in start+1:start+requested
        refs = SM.motion_window(library.clips, (clip,), (frame,), p.goal_frames, p.goal_stride)
        action = policy_action(policy, task, reshape(SM.state(env), :, 1), refs)
        after = try
            reshape(SM.step!(env, vec(SM.processed_action(task, action))), :, 1)
        catch error
            error isa SM.UnstableSimulation || rethrow()
            failed = true
            break
        end
        reward, done = SM.tracking_reward(task, after, data[:, frame:frame], action, previous)
        previous = action
        n += 1
        total += only(reward)
        failed = only(done) >= 0.5f0
        failed && break
    end
    # An early fall forfeits the remaining rewards in the requested window.
    return (; clip, start, steps=n, requested, failed, normalized_return=total / (5f0 * task.dt * requested))
end

function probe!(t::Tracker, env)
    any(e -> e === env, t.collector.envs) && throw(ArgumentError("probe needs its own simulator"))
    policy, library, r = deploy(t), t.core.library, t.recipe
    t.bins.probes .*= 0.7f0
    tiles, failures = 0, 0
    for (i, clip) in pairs(library.clips), tile in 1:r.tile:size(clip, 2)-1
        start = max(1, tile - rand(t.probe_rng, r.lead))
        eval = evaluate!(env, policy, library; clip=i, start, steps=tile+r.tile-start)
        tiles += 1
        if eval.failed
            failures += 1
            spread!(t.bins.probes, t.bins, i, start+max(eval.steps-1, 0), 10)
        end
    end
    return (; tiles, failures)
end

include("selection.jl")
include("curriculum.jl")
include("distill.jl")
include("cem.jl")
include("learner.jl")
include("nabla.jl")
end
