module OfflinePolicyTests
using Test, Random, Flux, Statistics
include("load_runtime.jl")
using .JuliaFunE2E

@testset "Geometry policy training and inference" begin
    Random.seed!(20261021)
    policy = OfflineDrivingPolicy(;rng=MersenneTwister(20261021))
    Flux.testmode!(policy)
    train = synthetic_offline_scenarios(;split=:train,seed=123)
    test = synthetic_offline_scenarios(;split=:test,seed=123)
    data = offline_training_data(policy,train)
    @test isempty(intersect(data.case_ids,[s.id for s in test]))
    @test size(data.context,3) == size(data.labels,3) == length(data.observations)
    @test data.reference_summary.cases == length(train)
    @test_throws ArgumentError offline_training_data(policy,test)
    obs = first(data.observations)
    changed_metadata = merge(obs,(;split=:test,scenario_id="unseen",step=999,
                                  future_actions=fill(NaN32,2,8),future_xy=fill(Inf32,2,8)))
    @test offline_context(policy,[obs]) == offline_context(policy,[changed_metadata])
    @test policy(obs).actions == policy(changed_metadata).actions
    different_route = merge(obs,(;route_id=obs.route_id == 1 ? 2 : 1))
    @test offline_context(policy,[obs]) != offline_context(policy,[different_route])
    @test_throws ArgumentError policy(merge(obs,(;state=Float32[0,0,0,NaN])))
    @test_throws ArgumentError policy(merge(obs,(;desired_speed=Inf32)))
    @test_throws ArgumentError policy(merge(obs,(;task=:unknown)))

    # Exact gradient equivalence for caching the frozen attention output.
    ctx, target = data.context[:,:,1:8], data.labels[:,:,1:8]
    features = JuliaFunE2E._tracking_features(ctx)
    fixed = policy.actions(ctx) .- reshape(policy.actions.context_skip(features),size(target))
    weight = reshape(Float32[8,1],2,1,1)
    full_loss, full_grad = Flux.withgradient(policy.actions) do dec
        mean(abs2,weight .* (dec(ctx) .- target))
    end
    cached_loss, cached_grad = Flux.withgradient(policy.actions.context_skip) do residual
        mean(abs2,weight .* (fixed .+ reshape(residual(features),size(target)) .- target))
    end
    @test cached_loss ≈ full_loss
    @test cached_grad[1].weight ≈ full_grad[1].context_skip.weight
    @test cached_grad[1].bias ≈ full_grad[1].context_skip.bias
    frozen = deepcopy(policy.actions.out_proj.weight)
    routes = deepcopy(policy.route.embed.weight)
    losses = fit_offline_policy!(policy,data;steps=200)
    @test all(isfinite,losses)
    @test last(losses) < first(losses)
    @test policy.actions.out_proj.weight == frozen
    @test policy.route.embed.weight == routes
    @test_throws ArgumentError fit_offline_policy!(policy,data;steps=0)
    @test_throws ArgumentError fit_offline_policy!(policy,data;lr=NaN)
    @test_throws ArgumentError fit_offline_policy!(policy,merge(data,(;observations=[changed_metadata])))
    result = run_closed_loop(policy,first(test);seed=444)
    @test result.steps > 0
    @test !result.input_failure && !result.policy_failure
    @test all(isfinite,result.actions) && all(isfinite,result.states)
end
end
