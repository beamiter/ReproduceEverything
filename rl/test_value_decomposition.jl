using Test, Flux, Random

@testset "VDN sum and QMIX monotonic state-conditioned weights" begin
    q = Float32[1 -2; -1 0.5]
    states = Float32[1 0; 0 1]
    @test VDNMixer()(q, states) == [0, -1.5]
    mix = QMIXMixer(2, 2; hidden_dim=3, rng=MersenneTwister(9911))
    values = mix(q, states)
    for b in 1:2
        s = states[:,b]
        # Evaluate each sample with ordinary matrix products and explicit
        # softplus weights, independent of the batched implementation.
        positive(layer) = log1p.(exp.(layer.weight * s .+ layer.bias))
        w = reshape(positive(mix.input_weights),3,2)
        u = w * q[:,b] .+ mix.input_bias(s)
        hidden = [v >= 0 ? v : expm1(v) for v in u]
        reference = sum(positive(mix.output_weights) .* hidden) + only(mix.output_bias(s))
        @test values[b] ≈ reference atol=1e-6
    end
    @test mix(q, states) != mix(q, reverse(states; dims=2))
    gradient = only(Flux.gradient(x -> sum(mix(x, states)), q))
    @test all(isfinite, gradient) && all(>(0), gradient)
    for i in eachindex(q)
        changed = copy(q)
        changed[i] += 1
        @test all(mix(changed, states) .>= values)
    end
    @test_throws ArgumentError QMIXMixer(0,2)
    @test_throws ArgumentError QMIXMixer(2,2; hidden_dim=true)
    @test_throws DimensionMismatch mix(zeros(1,2), states)
    @test_throws DimensionMismatch mix(q, states[:,1:1])
    @test_throws ArgumentError mix(q, fill(NaN32,2,2))
end

@testset "Decentralized decisions attain the joint maximum" begin
    agent = Flux.Dense(Float32[2 0; 0 3], false)
    obs = cat(Float32[1 0; 0 1], Float32[0 1; 1 0]; dims=3)
    states = Float32[1 0; 0 1]
    @test size(agent_values(agent, obs)) == (2,2,2)
    greedy = decentralized_actions(agent, obs)
    @test greedy == [1 2; 2 1]
    @test decentralized_actions(agent, zero(obs)) == ones(Int,2,2)
    for mixer in (VDNMixer(), QMIXMixer(2,2; rng=MersenneTwister(9912)))
        model = (;agent,mixer)
        joint = joint_action_values(model, obs, greedy, states)
        alternatives = [joint_action_values(model, obs, [i i; j j], states)
                        for i in 1:2 for j in 1:2]
        @test joint ≈ vec(maximum(hcat(alternatives...); dims=2))
        @test_throws DimensionMismatch joint_action_values(model, obs, vec(greedy), states)
        @test_throws ArgumentError joint_action_values(model, obs, trues(2,2), states)
        @test_throws BoundsError joint_action_values(model, obs, fill(3,2,2), states)
    end
end

@testset "Multi-agent Double targets and omitted terminal successors" begin
    online = (agent=Flux.Dense(Float32[2 0; 0 3], false), mixer=VDNMixer())
    target = (agent=Flux.Dense(Float32[1 4; 3 2], false), mixer=VDNMixer())
    nx = cat(Float32[1 0; 0 1], fill(NaN32,2,2); dims=3)
    ns = Float32[1 NaN; 0 Inf]
    fields = (online, target, [1,-0.25], nx, ns, [false,true])
    # Online actions [1,2] score 1+2 in the target. Its own greedy actions
    # [2,1] score 3+4. Both use the two-step discount.
    for (double_q, answer) in ((true,1.75), (false,2.75))
        config = DQNConfig(;discount=0.5, double_q)
        @test value_decomposition_targets(fields...; config, n_steps=[2,1]) == [answer,-0.25]
    end
    unused = (agent=x -> error("unexpected call"), mixer=VDNMixer())
    @test value_decomposition_targets(unused, unused, [1,2], nx, ns, trues(2)) == [1,2]
    @test value_decomposition_targets(unused, unused, [1,2], nx, ns, falses(2);
                                      config=DQNConfig(discount=0)) == [1,2]
    @test_throws ArgumentError value_decomposition_targets(fields...; n_steps=[0,1])
    @test_throws ArgumentError value_decomposition_targets(online, target, [1,2], nx, ns, falses(2))
end

@testset "Joint SGD trains local utilities and mixer, leaving targets frozen" begin
    obs = cat(Float32[1 0; 0 1], Float32[0 1; 1 0]; dims=3)
    actions = [1 2; 2 1]
    states = Float32[1 0; 0 1]
    data = (obs, actions, states, [1,-1], fill(NaN32,2,2,2), fill(NaN32,2,2), trues(2))
    for mixer in (VDNMixer(), QMIXMixer(2,2; hidden_dim=4, rng=MersenneTwister(9913)))
        online = (agent=Flux.Dense(zeros(Float32,2,2), false), mixer=mixer)
        target = deepcopy(online)
        opt = Flux.setup(Flux.Descent(0.1f0), online)
        initial = copy.(Flux.trainables(online))
        @test_throws ArgumentError value_decomposition_update!(online, online, opt, data...)
        @test_throws ArgumentError value_decomposition_update!(online, target, opt, data...; weights=[0,0])
        @test Flux.trainables(online) == initial
        result = value_decomposition_update!(online, target, opt, data...; weights=[1,0])
        @test result.targets == [1,-1]
        @test isfinite(result.loss) && !iszero(online.agent.weight)
        @test initial == Flux.trainables(target)
        if mixer isa VDNMixer
            @test result.loss == 0.5
            @test online.agent.weight ≈ Float32[0.1 0; 0 0.1]
        else
            @test Flux.trainables(target.mixer) != Flux.trainables(online.mixer)
        end
        hard_update!(target, online)
        @test Flux.trainables(target) == Flux.trainables(online)
    end
end
