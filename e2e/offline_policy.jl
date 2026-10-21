# Geometry-observed adapter around the existing action/route heads. No camera,
# BEV, perception or world-model quality is measured by this benchmark.

"""Existing ActionDecoder + RouteEncoder, with explicit simulator input features."""
struct OfflineDrivingPolicy{A,R}
    actions::A
    route::R
    dim::Int
end
Flux.@layer OfflineDrivingPolicy

OfflineDrivingPolicy(model::E2EPipeline) =
    OfflineDrivingPolicy(model.fast.actions, model.fast.route, model.embed_dim)

function OfflineDrivingPolicy(; dim::Int=16, action_len::Int=8, nhead::Int=2,
                              rng::AbstractRNG=Random.default_rng())
    dim >= 16 || throw(ArgumentError("offline geometry features require dim >= 16"))
    return OfflineDrivingPolicy(ActionDecoder(dim, action_len, nhead; rng), RouteEncoder(dim), dim)
end

function _offline_features(obs, dim)
    _offline_valid_observation(obs) || throw(ArgumentError("invalid offline observation"))
    for key in (:desired_speed, :road_half_width, :task, :route_id)
        haskey(obs, key) || throw(ArgumentError("offline observation is missing $key"))
    end
    isfinite(obs.desired_speed) && obs.desired_speed > 0 &&
        isfinite(obs.road_half_width) && obs.road_half_width > 0 ||
        throw(ArgumentError("invalid observation scales"))
    obs.task in (:route, :park, :obstacle_stop) || throw(ArgumentError("invalid task"))
    x, y, theta, speed = obs.state
    gx, gy = obs.goal
    # Explicit geometric priors, not targets: heading to a 5m look-ahead and
    # a braking-distance speed budget for stopping tasks. This is deliberately
    # much easier than discovering these features from images.
    remaining = max(gx-x-0.15f0, 0f0)
    target_speed = obs.task === :route ? obs.desired_speed :
        min(obs.desired_speed, sqrt(2f0 * 1.2f0 * remaining))
    desired_heading = clamp(atan((gy-y)/5f0), -0.45f0, 0.45f0)
    heading_error = atan(sin(desired_heading-theta), cos(desired_heading-theta))
    ego = Float32[(gy-y)/5, sin(theta), cos(theta)-1, heading_error/max(speed,1),
                  speed/10, target_speed/10, (target_speed-speed)/5, (gx-x)/30,
                  sqrt(remaining)/6, obs.task === :route, obs.task === :park,
                  obs.task === :obstacle_stop, gy/5, obs.road_half_width/10, 0, 1]
    obstacle = get(obs, :obstacle, nothing)
    social = zeros(Float32, 16)
    if obstacle !== nothing
        length(obstacle) == 3 && all(isfinite, obstacle) && obstacle[3] > 0 ||
            throw(ArgumentError("invalid observed obstacle"))
        social[1:4] .= Float32[(obstacle[1]-x)/30, (obstacle[2]-y)/5, obstacle[3]/5, 1]
    end
    pad(v) = vcat(v, zeros(Float32, dim-16))
    return pad(ego), pad(social)
end

"""
    offline_context(policy, observations)

Six tokens: zero placeholder, current ego/goal geometry, observed obstacle,
zero placeholder, route embedding, zero placeholder. Only current state and
static task/route/goal data are read. Scenario IDs, split, time and future labels
are excluded. These are symbolic synthetic inputs, not fake camera features.
"""
function offline_context(policy::OfflineDrivingPolicy, observations::AbstractVector)
    isempty(observations) && throw(ArgumentError("observations cannot be empty"))
    features = [_offline_features(obs, policy.dim) for obs in observations]
    ego = reshape(reduce(hcat, first.(features)), policy.dim, 1, :)
    social = reshape(reduce(hcat, last.(features)), policy.dim, 1, :)
    routes = policy.route([obs.route_id for obs in observations])
    zero = zeros(Float32, policy.dim, 1, length(observations))
    return cat(zero, ego, social, zero, routes, zero; dims=2)
end

function (policy::OfflineDrivingPolicy)(obs)
    context = offline_context(policy, [obs])
    return (; actions=policy.actions(context))
end

"""Reference future action chunk generated only for supervised training labels."""
function _offline_expert_chunk(obs, H, kinematics, limits)
    state = copy(obs.state)
    previous = Float32[0,0]
    actions = Matrix{Float32}(undef, 2, H)
    for t in 1:H
        current = merge(obs, (; state))
        proposed = reference_offline_policy(current)
        actions[:,t] = proposed
        applied = safe_action(proposed; previous, dt=kinematics.dt, limits).action
        rolled = rollout_actions(reshape(applied,2,1,1); kinematics, state0=reshape(state,4,1))
        state = Float32[rolled.xy[1,1,1], rolled.xy[2,1,1], rolled.heading[1,1,1],
                        clamp(rolled.speed[1,1,1],0f0,limits.speed_max)]
        previous = applied
    end
    return actions
end

"""
    offline_training_data(policy, scenarios; ...)

Collect every reference rollout from :train cases, including failed episodes.
Generate H-step expert labels separately from inputs. Test/validation cases are
rejected. No trajectory or expert command is placed in the policy context.
"""
function offline_training_data(policy::OfflineDrivingPolicy, scenarios;
                               kinematics=BicycleKinematics(), limits=SafetyLimits(), seed=42)
    cases = collect(scenarios)
    isempty(cases) && throw(ArgumentError("training cases cannot be empty"))
    all(s -> s.split === :train, cases) || throw(ArgumentError("training accepts only :train scenarios"))
    length(unique(s.id for s in cases)) == length(cases) || throw(ArgumentError("duplicate training case IDs"))
    results = [run_closed_loop(reference_offline_policy,s; kinematics,limits,seed=seed+i)
               for (i,s) in enumerate(cases)]
    observations = reduce(vcat, (r.observations for r in results))
    context = offline_context(policy, observations)
    labels = cat((_offline_expert_chunk(obs,policy.actions.action_len,kinematics,limits)
                  for obs in observations)...; dims=3)
    return (; context, labels, observations, case_ids=[s.id for s in cases],
            reference_results=results, reference_summary=summarize_closed_loop(results),
            synthetic=true)
end

"""
    fit_offline_policy!(policy, data; steps=600, lr=0.01, steer_weight=8)

Train only the existing context_skip residual using Flux Adam and finite-gradient
checks. Cache the frozen attention output once: this is exactly the same
residual loss, with no repeated forward/backward through frozen heads. This
small geometry imitation experiment does not train the visual/BEV stack.
"""
function fit_offline_policy!(policy::OfflineDrivingPolicy, data;
                             steps::Int=600, lr::Real=0.01f0, steer_weight::Real=8f0)
    steps > 0 || throw(ArgumentError("steps must be positive"))
    isfinite(lr) && lr > 0 || throw(ArgumentError("lr must be finite and positive"))
    isfinite(steer_weight) && steer_weight > 0 || throw(ArgumentError("steer_weight must be finite and positive"))
    all(obs -> obs.split === :train, data.observations) || throw(ArgumentError("held-out observations cannot be trained"))
    ctx, target = data.context, data.labels
    size(target) == (2,policy.actions.action_len,size(ctx,3)) || throw(DimensionMismatch("training labels/context mismatch"))
    all(isfinite,ctx) && all(isfinite,target) || throw(ArgumentError("non-finite training data"))
    Flux.testmode!(policy)
    features = _tracking_features(ctx)
    skip = policy.actions.context_skip
    fixed = policy.actions(ctx) .- reshape(skip(features),size(target))
    weight = reshape(Float32[steer_weight,1],2,1,1)
    opt = Flux.setup(Flux.Adam(Float32(lr)), skip)
    losses = Float32[]
    for _ in 1:steps
        loss, grads = Flux.withgradient(skip) do residual
            pred = fixed .+ reshape(residual(features),size(target))
            mean(abs2,weight .* (pred .- target))
        end
        isfinite(loss) || error("non-finite offline training loss")
        all(g -> g === nothing || all(isfinite,g), (grads[1].weight,grads[1].bias)) ||
            error("non-finite offline training gradient")
        Flux.update!(opt,skip,grads[1])
        push!(losses,Float32(loss))
    end
    return losses
end
