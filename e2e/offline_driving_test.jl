using Test
using Random

isdefined(@__MODULE__, :JuliaFunE2E) || include("e2e_final.jl")

@testset "Offline simulator actuator envelope" begin
    limits = JuliaFunE2E.SafetyLimits()
    clipped = JuliaFunE2E.safe_action([100.0,100.0]; limits, dt=0.2)
    @test clipped.valid && clipped.intervened
    @test clipped.action ≈ Float32[0.14,1.6]
    @test clipped.reason === :actuator_envelope
    previous = (0.1f0,-1f0)
    checked = JuliaFunE2E.safe_action((actions=reshape(Float32[-100,-100,0,0],2,2),);
                                     limits, previous, dt=0.2)
    @test checked.action ≈ Float32[-0.04,-2.6]
    @test checked.valid
    untouched = JuliaFunE2E.safe_action(Dict("actions"=>reshape(Float32[0.02,0.1],2,1,1)); limits)
    @test !untouched.intervened && untouched.action == Float32[0.02,0.1]
    @test JuliaFunE2E.safe_action((0.02,0.1)).valid
    for bad in (nothing, missing, Float32[NaN,0], Float32[0,Inf], zeros(3), zeros(2,0), zeros(2,1,2), (;foo=1))
        fallback = JuliaFunE2E.safe_action(bad; limits, previous)
        @test !fallback.valid && fallback.intervened
        @test all(isfinite,fallback.action)
        @test fallback.action[2] == limits.accel_min
    end
    @test_throws ArgumentError JuliaFunE2E.SafetyLimits(steer_max=pi/2)
    @test_throws ArgumentError JuliaFunE2E.SafetyLimits(accel_min=0)
    @test_throws ArgumentError JuliaFunE2E.SafetyLimits(jerk_max=0)
    @test_throws ArgumentError JuliaFunE2E.safe_action([0,0]; dt=0)
    @test_throws ArgumentError JuliaFunE2E.safe_action([0,0]; previous=(NaN,0))
end

@testset "Synthetic split and observation contract" begin
    training = JuliaFunE2E.synthetic_offline_scenarios(split=:train,seed=71)
    testing = JuliaFunE2E.synthetic_offline_scenarios(split=:test,seed=71)
    repeated = JuliaFunE2E.synthetic_offline_scenarios(split=:test,seed=71)
    @test length(training) == length(testing) == 6
    @test isempty(intersect([s.id for s in training],[s.id for s in testing]))
    @test [s.state0 for s in testing] == [s.state0 for s in repeated]
    @test [s.state0 for s in training] != [s.state0 for s in testing]
    @test count(s->s.task===:route,testing) == 3
    @test count(s->s.task===:park,testing) == 2
    @test count(s->s.task===:obstacle_stop,testing) == 1
    case = first(testing)
    state = collect(case.state0)
    obs = JuliaFunE2E.offline_observation(case,state,1,0.2)
    @test obs.goal == case.goal && obs.route_id == case.route_id
    @test !haskey(obs,:gt_actions) && !haskey(obs,:future_states)
    obs.state[1] = 999
    @test state == collect(case.state0) # a policy cannot mutate simulator state
    @test_throws ArgumentError JuliaFunE2E.synthetic_offline_scenarios(split=:unknown)
    @test_throws ArgumentError JuliaFunE2E.OfflineScenario(task=:unknown)
    @test_throws ArgumentError JuliaFunE2E.OfflineScenario(state0=(0,0,0,NaN))
    @test_throws ArgumentError JuliaFunE2E.OfflineScenario(task=:obstacle_stop)
    @test_throws ArgumentError JuliaFunE2E.OfflineScenario(goal=(-1,0))
end

@testset "Receding horizon reference and task-specific completion" begin
    suite = JuliaFunE2E.synthetic_offline_scenarios(seed=20261021)
    results = [JuliaFunE2E.run_closed_loop(JuliaFunE2E.baseline_policy,s) for s in suite]
    summary = JuliaFunE2E.summarize_closed_loop(results)
    @test summary.cases == summary.successes == 6
    @test summary.route_cases == summary.route_successes == 3
    @test summary.parking_cases == summary.parking_successes == 2
    @test summary.obstacle_stop_cases == summary.obstacle_stop_successes == 1
    @test summary.collisions == summary.road_departures == summary.timeouts == 0
    @test summary.input_failures == summary.policy_failures == 0
    @test summary.max_jerk <= 8.0 + 1e-5
    @test summary.max_steer_rate <= 0.7 + 1e-5
    @test summary.timed_policy_calls == sum(r.steps for r in results)
    @test isfinite(summary.latency.median_ms) && summary.latency.median_ms >= 0
    for result in results
        @test size(result.states) == (4,result.steps+1)
        @test size(result.actions) == (2,result.steps)
        @test length(result.observations) == result.steps
        @test all(isfinite,result.states) && all(isfinite,result.actions)
        @test all(result.states[4,:] .>= 0)
        if result.task !== :route
            @test result.success && !result.route_success
            @test result.final_speed <= 0.25f0 && result.final_distance <= 0.8f0
        end
    end
    # A candidate may provide a chunk, but only its first action is executed.
    action_chunk = obs -> Float32[0 0.45 0.45; 0 2 2]
    short = JuliaFunE2E.OfflineScenario(id="chunk",state0=(0,0,0,2),goal=(20,0),max_steps=1)
    result = JuliaFunE2E.run_closed_loop(action_chunk,short)
    @test result.actions[:,1] == Float32[0,0]
    @test result.states[:,2] ≈ Float32[0.4,0,0,2]
    @test result.timeout && !result.success

    mutating = obs -> begin
        obs.state[1] = 999f0
        Float32[0,0]
    end
    recorded = JuliaFunE2E.run_closed_loop(mutating,short)
    @test recorded.observations[1].state[1] == 0f0
    @test recorded.states[1,2] ≈ 0.4f0
end

@testset "No stationary success; swept collisions and departure" begin
    stationary = JuliaFunE2E.OfflineScenario(id="stationary",state0=(0,0,0,0),goal=(20,0),max_steps=5)
    waiting = JuliaFunE2E.run_closed_loop(obs->Float32[0,0],stationary)
    @test waiting.timeout && !waiting.success && !waiting.route_success
    @test !waiting.collision && waiting.progress == 0 && waiting.steps == 5
    parked_far = JuliaFunE2E.OfflineScenario(id="park-far",task=:park,state0=(0,0,0,0),goal=(20,0),max_steps=3)
    r = JuliaFunE2E.run_closed_loop(obs->Float32[0,0],parked_far)
    @test !r.success && !r.parking_success && r.timeout

    # Endpoints straddle the obstacle but are both outside its inflated disk.
    tunnel = JuliaFunE2E.OfflineScenario(id="swept",state0=(0,0,0,15),goal=(10,0),obstacle=(1.5,0,0.2),max_steps=5)
    collision = JuliaFunE2E.run_closed_loop(obs->Float32[0,0],tunnel)
    @test collision.collision && collision.terminal === :collision
    @test collision.steps == 1 && !collision.success
    @test collision.states[1,2] ≈ 3f0
    depart = JuliaFunE2E.OfflineScenario(id="depart",state0=(0,0.2,0.4,8),goal=(30,0),road_half_width=1,max_steps=5)
    departure = JuliaFunE2E.run_closed_loop(obs->Float32[0,0],depart)
    @test departure.road_departure && departure.terminal === :road_departure && !departure.success
end

@testset "Invalid inputs and policy failures remain failures" begin
    case = JuliaFunE2E.OfflineScenario(id="fault",max_steps=6)
    for policy in (obs->nothing, obs->Float32[NaN,1], obs->error("synthetic policy failure"))
        result = JuliaFunE2E.run_closed_loop(policy,case)
        @test !result.success && !result.route_success && result.policy_failure
        @test result.steps == 1 && result.interventions == 1
        @test all(isfinite,result.states) && all(isfinite,result.actions)
        @test result.actions[2,1] == -4f0
    end
    malformed = JuliaFunE2E.run_closed_loop(JuliaFunE2E.baseline_policy,case;
        observation_transform=obs->merge(obs,(state=fill(NaN32,4),)))
    @test malformed.input_failure && malformed.terminal === :invalid_observation
    @test malformed.latency.timed_calls == 0 && ismissing(malformed.latency.median_ms)
    missing_observation = JuliaFunE2E.run_closed_loop(JuliaFunE2E.baseline_policy,case; observation_transform=obs->nothing)
    @test missing_observation.input_failure && !missing_observation.success
    transforms = (obs->merge(obs,(desired_speed=NaN32,)),
                  obs->merge(obs,(task=missing,)),
                  obs->merge(obs,(obstacle=(1f0,NaN32,1f0),)),
                  obs->Base.structdiff(obs,NamedTuple{(:route_id,)}))
    for transform in transforms
        failure = JuliaFunE2E.run_closed_loop(JuliaFunE2E.baseline_policy,case;
                                            observation_transform=transform)
        @test failure.input_failure && failure.terminal === :invalid_observation
        @test failure.latency.timed_calls == 0 && all(isfinite,failure.actions)
    end
    summary = JuliaFunE2E.summarize_closed_loop([malformed])
    @test summary.cases == 1 && summary.successes == 0 && summary.input_failures == 1
    @test ismissing(summary.latency.median_ms) && summary.timed_policy_calls == 0
    @test_throws ArgumentError JuliaFunE2E.summarize_closed_loop([])
    @test_throws ArgumentError JuliaFunE2E.summarize_closed_loop([malformed,malformed])
end

@testset "Paired seeds retain every failed scenario" begin
    suite = JuliaFunE2E.synthetic_offline_scenarios(seed=88)
    stochastic = (obs,rng) -> JuliaFunE2E.baseline_policy(obs) .+ 0.001f0 .* randn(rng,Float32,2)
    paired = JuliaFunE2E.evaluate_paired(stochastic,stochastic,suite;seed=99)
    @test length(paired.pairs) == paired.baseline.cases == paired.candidate.cases == 6
    @test all(pair.baseline.states == pair.candidate.states for pair in paired.pairs)
    @test all(pair.baseline.actions == pair.candidate.actions for pair in paired.pairs)
    @test [pair.seed for pair in paired.pairs] == collect(100:105)
    faulty = JuliaFunE2E.evaluate_paired(JuliaFunE2E.baseline_policy,obs->nothing,suite)
    @test faulty.candidate.cases == 6 && faulty.candidate.successes == 0
    @test faulty.candidate.policy_failures == 6
    @test length(faulty.pairs) == 6
    @test_throws ArgumentError JuliaFunE2E.evaluate_paired(stochastic,stochastic,[])
end
