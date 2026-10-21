# Included inside JuliaFunE2E. This is a synthetic, state-observed 2D simulator,
# not camera perception, a real-vehicle controller, or a road-safety guarantee.

"""Control envelope for the offline simulator (radians, metres, seconds)."""
struct SafetyLimits
    steer_max::Float32
    accel_min::Float32
    accel_max::Float32
    steer_rate_max::Float32
    jerk_max::Float32
    speed_max::Float32
    ego_radius::Float32
end

function SafetyLimits(; steer_max=0.45f0, accel_min=-4f0, accel_max=2.5f0,
                      steer_rate_max=0.7f0, jerk_max=8f0, speed_max=15f0,
                      ego_radius=0.9f0)
    values = Float32.((steer_max, accel_min, accel_max, steer_rate_max, jerk_max, speed_max, ego_radius))
    all(isfinite, values) || throw(ArgumentError("safety limits must be finite"))
    0 < values[1] < Float32(pi/2) || throw(ArgumentError("steer_max must lie in (0, pi/2)"))
    values[2] < 0 <= values[3] || throw(ArgumentError("acceleration limits must bracket zero"))
    all(>(0), values[4:7]) || throw(ArgumentError("rate, jerk, speed and radius limits must be positive"))
    return SafetyLimits(values...)
end

function _offline_first_action(candidate)
    if candidate isa NamedTuple
        haskey(candidate, :actions) || return nothing
        return _offline_first_action(candidate.actions)
    elseif candidate isa AbstractDict
        haskey(candidate, "actions") && return _offline_first_action(candidate["actions"])
        haskey(candidate, :actions) && return _offline_first_action(candidate[:actions])
        return nothing
    elseif candidate isa Tuple && length(candidate) == 2
        return candidate
    elseif candidate isa AbstractArray
        if ndims(candidate) == 1 && length(candidate) == 2
            return (candidate[1], candidate[2])
        elseif ndims(candidate) == 2 && size(candidate, 1) == 2 && size(candidate, 2) > 0
            return (candidate[1, 1], candidate[2, 1])
        elseif ndims(candidate) == 3 && size(candidate, 1) == 2 && size(candidate, 2) > 0 && size(candidate, 3) == 1
            return (candidate[1, 1, 1], candidate[2, 1, 1])
        end
    end
    return nothing
end

"""
    safe_action(candidate; previous=(0,0), dt=0.2, limits=SafetyLimits())

Take the first `[steer, acceleration]` action and apply actuator/rate limits.
Returns `(action, valid, intervened, reason)`. Missing, malformed or non-finite
actions return an explicitly invalid emergency brake. Emergency braking takes
priority over the comfort jerk limit; callers must count it as failure rather
than accepting a successful fallback episode.
"""
function safe_action(candidate; previous=(0f0, 0f0), dt::Real=0.2f0, limits::SafetyLimits=SafetyLimits())
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    length(previous) == 2 && all(x -> x isa Real && isfinite(x), previous) ||
        throw(ArgumentError("previous action must contain two finite real values"))
    psteer = clamp(Float32(previous[1]), -limits.steer_max, limits.steer_max)
    paccel = clamp(Float32(previous[2]), limits.accel_min, limits.accel_max)
    first = _offline_first_action(candidate)
    valid = first !== nothing && all(x -> x isa Real && isfinite(x) && isfinite(Float32(x)), first)
    if !valid
        steer = clamp(0f0, psteer - limits.steer_rate_max * dt, psteer + limits.steer_rate_max * dt)
        reason = first === nothing ? :missing_or_malformed_action : :nonfinite_action
        return (; action=Float32[steer, limits.accel_min], valid=false, intervened=true, reason)
    end
    wanted = Float32[first[1], first[2]]
    steer = clamp(wanted[1], -limits.steer_max, limits.steer_max)
    accel = clamp(wanted[2], limits.accel_min, limits.accel_max)
    steer = clamp(steer, psteer - limits.steer_rate_max * dt, psteer + limits.steer_rate_max * dt)
    accel = clamp(accel, paccel - limits.jerk_max * dt, paccel + limits.jerk_max * dt)
    action = Float32[steer, accel]
    intervened = action != wanted
    return (; action, valid=true, intervened, reason=intervened ? :actuator_envelope : :none)
end

"""
One explicitly synthetic 2D case. `task` is `:route`, `:park`, or
`:obstacle_stop`; only `:route` contributes to route-success counts.
An obstacle is an observed static disk `(x,y,radius)`; no sensor is simulated.
"""
struct OfflineScenario
    id::String
    split::Symbol
    task::Symbol
    state0::NTuple{4,Float32}
    goal::NTuple{2,Float32}
    route_id::Int
    desired_speed::Float32
    road_half_width::Float32
    obstacle::Union{Nothing,NTuple{3,Float32}}
    max_steps::Int
    position_tolerance::Float32
    stop_speed::Float32
    heading_tolerance::Float32
end

function OfflineScenario(; id::AbstractString="synthetic", split::Symbol=:test,
                         task::Symbol=:route, state0=(0,0,0,6), goal=(30,0),
                         route_id::Integer=1, desired_speed::Real=7,
                         road_half_width::Real=6, obstacle=nothing, max_steps::Integer=100,
                         position_tolerance::Real=0.8, stop_speed::Real=0.25,
                         heading_tolerance::Real=0.25)
    task in (:route, :park, :obstacle_stop) || throw(ArgumentError("unknown offline task"))
    split in (:train, :test, :validation) || throw(ArgumentError("unknown scenario split"))
    length(state0) == 4 && length(goal) == 2 || throw(DimensionMismatch("state0/goal need 4/2 values"))
    s, g = Tuple(Float32.(state0)), Tuple(Float32.(goal))
    all(isfinite, s) && all(isfinite, g) || throw(ArgumentError("state and goal must be finite"))
    s[4] >= 0 && g[1] > s[1] || throw(ArgumentError("nonnegative speed and a forward destination are required"))
    route_id in 1:length(ROUTE_MANEUVERS) || throw(ArgumentError("route_id is out of range"))
    values = Float32.((desired_speed, road_half_width, position_tolerance, stop_speed, heading_tolerance))
    all(x -> isfinite(x) && x > 0, values) || throw(ArgumentError("scenario scales must be finite and positive"))
    max_steps > 0 || throw(ArgumentError("max_steps must be positive"))
    abs(s[2]) < values[2] && abs(g[2]) < values[2] || throw(ArgumentError("start and goal must lie inside the road"))
    obs = if obstacle === nothing
        nothing
    else
        length(obstacle) == 3 || throw(DimensionMismatch("obstacle must be (x,y,radius)"))
        o = Tuple(Float32.(obstacle))
        all(isfinite, o) && o[3] > 0 || throw(ArgumentError("obstacle must be finite with positive radius"))
        o
    end
    task === :obstacle_stop && obs === nothing && throw(ArgumentError("obstacle_stop requires an obstacle"))
    return OfflineScenario(String(id), split, task, s, g, Int(route_id), values[1], values[2],
                           obs, Int(max_steps), values[3], values[4], values[5])
end

"""Fixed, disjoint scenario IDs/initial states for train, validation and test."""
function synthetic_offline_scenarios(; split::Symbol=:test, seed::Integer=20261021)
    split in (:train, :test, :validation) || throw(ArgumentError("unknown split"))
    offset = split === :train ? 0 : split === :validation ? 100_000 : 200_000
    rng = MersenneTwister(seed + offset)
    spread = split === :train ? 0.12f0 : 0.35f0
    cases = OfflineScenario[]
    for (name, ygoal, route) in ((:straight, 0f0, 1), (:left, 3.5f0, 2), (:right, -3.5f0, 3))
        y0 = spread * (2rand(rng, Float32) - 1)
        θ0 = 0.08f0 * (2rand(rng, Float32) - 1)
        speed = 5f0 + 2rand(rng, Float32)
        push!(cases, OfflineScenario(; id="$split-$name-$seed", split, state0=(0,y0,θ0,speed),
              goal=(30,ygoal), route_id=route, desired_speed=7f0))
    end
    for i in 1:2
        y0 = spread * (2rand(rng, Float32) - 1)
        θ0 = 0.04f0 * (2rand(rng, Float32) - 1)
        push!(cases, OfflineScenario(; id="$split-park-$i-$seed", split, task=:park,
              state0=(0,y0,θ0,3f0 + rand(rng, Float32)), goal=(16f0+i,0), route_id=5,
              desired_speed=4, max_steps=120))
    end
    push!(cases, OfflineScenario(; id="$split-obstacle-stop-$seed", split, task=:obstacle_stop,
          state0=(0,spread/2,0.02,5), goal=(15,0), route_id=1,
          obstacle=(21,0,1.8), desired_speed=5, max_steps=120))
    return cases
end

"""Current symbolic simulator observation; contains no future states/actions."""
function offline_observation(scenario::OfflineScenario, state, step::Integer, dt::Real)
    length(state) == 4 || throw(DimensionMismatch("state needs x,y,heading,speed"))
    return (; state=Float32.(collect(state)), goal=scenario.goal, route_id=scenario.route_id,
            desired_speed=scenario.desired_speed, obstacle=scenario.obstacle,
            road_half_width=scenario.road_half_width, task=scenario.task,
            step=Int(step), dt=Float32(dt), scenario_id=scenario.id, split=scenario.split,
            scenario)
end

function _offline_valid_observation(obs)
    obs isa NamedTuple || return false
    required = (:state, :goal, :route_id, :desired_speed, :obstacle, :road_half_width,
                :task, :dt)
    all(key -> haskey(obs,key), required) || return false
    finite_real(x) = x isa Real && isfinite(x) && isfinite(Float32(x))
    obs.state isa AbstractVector && length(obs.state) == 4 && all(finite_real,obs.state) &&
        obs.state[4] >= 0 || return false
    (obs.goal isa Tuple || obs.goal isa AbstractVector) && length(obs.goal) == 2 &&
        all(finite_real,obs.goal) || return false
    obs.route_id isa Integer && obs.route_id in 1:length(ROUTE_MANEUVERS) || return false
    all(x -> finite_real(x) && x > 0, (obs.desired_speed,obs.road_half_width,obs.dt)) || return false
    obs.task isa Symbol && obs.task in (:route,:park,:obstacle_stop) || return false
    if haskey(obs,:wheelbase)
        finite_real(obs.wheelbase) && obs.wheelbase > 0 || return false
    end
    if obs.obstacle !== nothing
        (obs.obstacle isa Tuple || obs.obstacle isa AbstractVector) && length(obs.obstacle) == 3 &&
            all(finite_real,obs.obstacle) && obs.obstacle[3] > 0 || return false
    elseif obs.task === :obstacle_stop
        return false
    end
    return true
end

"""Geometric reference expert, using exact synthetic state, not learned vision."""
function reference_offline_policy(obs)
    _offline_valid_observation(obs) || return nothing
    x, y, θ, v = obs.state
    gx, gy = obs.goal
    desired_heading = clamp(atan((gy-y)/5f0), -0.45f0, 0.45f0)
    heading_error = atan(sin(desired_heading-θ), cos(desired_heading-θ))
    steer = atan(get(obs,:wheelbase,2.7f0) * 1.6f0 * heading_error / max(v, 1f0))
    target_speed = obs.desired_speed
    if obs.task !== :route
        remaining = max(gx-x-0.15f0, 0f0)
        target_speed = min(target_speed, sqrt(2f0 * 1.2f0 * remaining))
    end
    accel = clamp(2f0 * (target_speed-v), -3f0, 2f0)
    return Float32[steer, accel]
end

baseline_policy(obs) = reference_offline_policy(obs)

function _offline_segment_distance(x0, y0, x1, y1, px, py)
    dx, dy = x1-x0, y1-y0
    denom = dx*dx + dy*dy
    t = iszero(denom) ? 0f0 : clamp(((px-x0)*dx+(py-y0)*dy)/denom, 0f0, 1f0)
    return hypot(px-(x0+t*dx), py-(y0+t*dy))
end

function _offline_latency(samples)
    isempty(samples) && return (; median_ms=missing, p95_ms=missing, max_ms=missing, timed_calls=0)
    sorted = sort(samples)
    n = length(sorted)
    middle = isodd(n) ? sorted[(n+1)÷2] : (sorted[n÷2]+sorted[n÷2+1])/2
    return (; median_ms=middle, p95_ms=sorted[clamp(ceil(Int, 0.95n),1,n)], max_ms=last(sorted), timed_calls=n)
end

"""
    run_closed_loop(policy, scenario; kinematics=BicycleKinematics(), limits=SafetyLimits(), seed=42,
                    observation_transform=identity)

Replan from the current observation, execute only the first proposed action,
then observe again. The simulator reuses `rollout_actions`' rear-axle Euler step
and clips speed to `[0,speed_max]` (no reverse). Collision uses a swept disk
against the observed static disk; road departure includes the ego disk radius.
Every invalid observation/action or policy exception terminates as failure after
one explicit emergency-brake step. Latency times only the policy call and can
include JIT; it is not a real-time or full-system performance claim.
"""
function run_closed_loop(policy, scenario::OfflineScenario;
                         kinematics::BicycleKinematics=BicycleKinematics(),
                         limits::SafetyLimits=SafetyLimits(), seed::Integer=42,
                         observation_transform=identity)
    rng = MersenneTwister(seed)
    state = collect(scenario.state0)
    states = Vector{Vector{Float32}}([copy(state)])
    actions = Vector{Vector{Float32}}()
    observations = NamedTuple[]
    latencies = Float64[]
    previous = Float32[0,0]
    terminal = :timeout
    collision = departure = input_failure = policy_failure = false
    interventions = 0
    latacc = Float64[]
    jerks = Float64[]
    steer_rates = Float64[]
    for step in 1:scenario.max_steps
        observed = merge(offline_observation(scenario, state, step, kinematics.dt), (; wheelbase=kinematics.wheelbase))
        obs = try
            observation_transform(observed)
        catch
            nothing
        end
        valid_observation = _offline_valid_observation(obs)
        action = nothing
        failed_policy = false
        if valid_observation
            # The policy never sees future targets; optional two-argument
            # policies get an episode-local RNG for paired stochastic trials.
            # Preserve the actual input before a policy can mutate its arrays.
            recorded = merge(obs,(; state=copy(obs.state), goal=Tuple(obs.goal),
                                  obstacle=obs.obstacle === nothing ? nothing : Tuple(obs.obstacle)))
            push!(observations, recorded)
            started = time_ns()
            try
                action = applicable(policy, obs, rng) ? policy(obs, rng) : policy(obs)
            catch
                failed_policy = true
            end
            push!(latencies, (time_ns()-started)/1e6)
        else
            input_failure = true
            push!(observations, observed)
        end
        checked = safe_action(action; previous, dt=kinematics.dt, limits)
        policy_failure |= valid_observation && (!checked.valid || failed_policy)
        interventions += checked.intervened
        applied = checked.action
        rolled = rollout_actions(reshape(applied,2,1,1); kinematics, state0=reshape(state,4,1))
        next = Float32[rolled.xy[1,1,1], rolled.xy[2,1,1], rolled.heading[1,1,1],
                       clamp(rolled.speed[1,1,1], 0f0, limits.speed_max)]
        push!(jerks, abs(applied[2]-previous[2])/kinematics.dt)
        push!(steer_rates, abs(applied[1]-previous[1])/kinematics.dt)
        push!(latacc, abs(state[4]^2*tan(applied[1])/kinematics.wheelbase))
        push!(actions, copy(applied))
        push!(states, copy(next))
        if scenario.obstacle !== nothing
            ox, oy, radius = scenario.obstacle
            collision = _offline_segment_distance(state[1],state[2],next[1],next[2],ox,oy) <= radius+limits.ego_radius
        end
        departure = abs(next[2])+limits.ego_radius > scenario.road_half_width
        state, previous = next, applied
        if !valid_observation
            terminal = :invalid_observation
            break
        elseif policy_failure
            terminal = failed_policy ? :policy_exception : :invalid_action
            break
        elseif collision
            terminal = :collision
            break
        elseif departure
            terminal = :road_departure
            break
        end
        heading_ok = abs(atan(sin(state[3]),cos(state[3]))) <= scenario.heading_tolerance
        if scenario.task === :route
            reached = state[1] >= scenario.goal[1] && abs(state[2]-scenario.goal[2]) <= scenario.position_tolerance && heading_ok
        else
            reached = hypot(state[1]-scenario.goal[1],state[2]-scenario.goal[2]) <= scenario.position_tolerance &&
                      state[4] <= scenario.stop_speed && heading_ok
        end
        if reached
            terminal = :success
            break
        end
    end
    success = terminal === :success
    timeout = terminal === :timeout
    initial_distance = hypot(scenario.state0[1]-scenario.goal[1], scenario.state0[2]-scenario.goal[2])
    final_distance = hypot(state[1]-scenario.goal[1],state[2]-scenario.goal[2])
    progress = scenario.task === :route ?
        clamp((state[1]-scenario.state0[1])/(scenario.goal[1]-scenario.state0[1]), 0f0, 1f0) :
        clamp(1f0-final_distance/initial_distance, 0f0, 1f0)
    return (; id=scenario.id, split=scenario.split, task=scenario.task, seed=Int(seed), success,
            route_success=success && scenario.task === :route,
            parking_success=success && scenario.task === :park,
            obstacle_stop_success=success && scenario.task === :obstacle_stop,
            terminal, collision, road_departure=departure, timeout, input_failure, policy_failure,
            steps=length(actions), progress, final_distance, final_speed=state[4], interventions,
            rms_lateral_accel=sqrt(mean(abs2,latacc)), max_jerk=maximum(jerks),
            max_steer_rate=maximum(steer_rates), latency=_offline_latency(latencies),
            states=reduce(hcat,states), actions=reduce(hcat,actions), observations, policy_latencies_ms=latencies,
            synthetic=true, model=:rear_axle_euler_no_reverse)
end

"""Aggregate every supplied case, including failures; keep task denominators explicit."""
function summarize_closed_loop(results)
    cases = collect(results)
    isempty(cases) && throw(ArgumentError("at least one case is required"))
    ids = [r.id for r in cases]
    length(unique(ids)) == length(ids) || throw(ArgumentError("case IDs must be unique"))
    n = length(cases)
    countof(field) = count(r -> getproperty(r,field), cases)
    return (; cases=n, successes=countof(:success), success_rate=countof(:success)/n,
            route_cases=count(r->r.task===:route,cases), route_successes=countof(:route_success),
            parking_cases=count(r->r.task===:park,cases), parking_successes=countof(:parking_success),
            obstacle_stop_cases=count(r->r.task===:obstacle_stop,cases), obstacle_stop_successes=countof(:obstacle_stop_success),
            collisions=countof(:collision), road_departures=countof(:road_departure),
            timeouts=countof(:timeout), input_failures=countof(:input_failure), policy_failures=countof(:policy_failure),
            mean_progress=mean(r.progress for r in cases), mean_steps=mean(r.steps for r in cases),
            rms_lateral_accel=mean(r.rms_lateral_accel for r in cases),
            max_jerk=maximum(r.max_jerk for r in cases), max_steer_rate=maximum(r.max_steer_rate for r in cases),
            interventions=sum(r.interventions for r in cases),
            latency=_offline_latency(reduce(vcat, (r.policy_latencies_ms for r in cases); init=Float64[])),
            timed_policy_calls=sum(r.latency.timed_calls for r in cases))
end

"""Evaluate both policies on identical cases/seeds; no failed pair is filtered."""
function evaluate_paired(baseline, candidate, scenarios; seed::Integer=42, kwargs...)
    suite = collect(scenarios)
    isempty(suite) && throw(ArgumentError("at least one scenario is required"))
    length(unique(s.id for s in suite)) == length(suite) || throw(ArgumentError("scenario IDs must be unique"))
    before = [run_closed_loop(baseline,s; seed=seed+i,kwargs...) for (i,s) in enumerate(suite)]
    after = [run_closed_loop(candidate,s; seed=seed+i,kwargs...) for (i,s) in enumerate(suite)]
    pairs = [(; id=suite[i].id, split=suite[i].split, seed=seed+i,
              baseline=before[i], candidate=after[i], progress_delta=after[i].progress-before[i].progress) for i in eachindex(suite)]
    return (; baseline=summarize_closed_loop(before), candidate=summarize_closed_loop(after), pairs)
end
