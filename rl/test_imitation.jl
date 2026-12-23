using Test, Flux

@testset "Discrete soft Q targets and masking" begin
    x, y = Float32[1, 0], Float32[0, 1]
    data = [Transition(x, 1, 0.25, y, false; n_steps=2),
            Transition(y, 2, -1, fill(NaN32, 2), true)]
    function target(states)
        @test states == reshape(y, 2, 1)
        return reshape(Float32[1, 2], 2, 1)
    end
    values = soft_q_targets(target, data; discount=0.5, temperature=0.5)
    @test values ≈ [0.25 + 0.25 * (2 + 0.5log1p(exp(-2))), -1] atol=1e-6
    unused(_) = error("masked successor reached the model")
    @test soft_q_targets(unused, data; discount=0) == Float32[0.25, -1]
    @test soft_q_targets(unused, data[2:2]) == Float32[-1]
    wide(s) = reshape(Float32[10000, -10000], 2, 1)
    @test soft_q_targets(wide, data; discount=1, temperature=0.01) == Float32[10000.25, -1]
    for t in (0, -1, NaN, Inf, true)
        @test_throws ArgumentError soft_q_targets(target, data; temperature=t)
    end
    @test_throws ArgumentError soft_q_targets(target, data; discount=1.1)
    @test_throws ArgumentError soft_q_targets(_ -> fill(Inf, 2, 1), data)
    @test_throws DimensionMismatch soft_q_targets(_ -> ones(2, 2), data)
    data[1].next_state[1] = NaN32
    @test_throws ArgumentError soft_q_targets(target, data)
end

@testset "Balanced SQIL labels, gradients and target updates" begin
    x, y = Float32[1, 0], Float32[0, 1]
    demo = [Transition(x, 1, -30, y, false)]
    replay = [Transition(y, 2, 40, fill(NaN32, 2), true)]
    mixed = sqil_batch(demo, replay)
    @test [t.reward for t in mixed] == [1, 0]
    @test [t.action for t in mixed] == [1, 2]
    @test [t.terminated for t in mixed] == [false, true]
    @test [t.reward for t in sqil_batch(demo, demo)] == [1, 0]
    @test demo[1].reward == -30 && replay[1].reward == 40
    @test_throws ArgumentError sqil_batch(demo[1:0], replay)
    @test_throws DimensionMismatch sqil_batch(demo, repeat(replay, 2))
    @test_throws ArgumentError sqil_batch([Transition(x, 1, 1, y, false; n_steps=2)], replay)
    q = Dense(zeros(Float32, 2, 2), false)
    target = deepcopy(q)
    opt = Flux.setup(Descent(0.2f0), q)
    result = sqil_update!(q, target, opt, demo, replay; discount=0.5, tau=0.25)
    td = 1 + 0.5log(2)
    @test result.rewards == [1, 0]
    @test result.targets ≈ [td, 0] atol=1e-6
    @test result.loss ≈ td^2/4 atol=1e-6
    @test q.weight ≈ Float32[0.1td 0; 0 0]
    @test target.weight ≈ 0.25f0 .* q.weight
    @test_throws ArgumentError soft_q_update!(q, q, opt, mixed)
    @test_throws ArgumentError soft_q_update!(q, target, opt, mixed; tau=0)
    @test_throws DimensionMismatch soft_q_update!(q, Dense(2 => 3), opt, mixed)
    soft_q_update!(q, target, opt, mixed; tau=1)
    @test target.weight == q.weight && target.weight !== q.weight
end

@testset "GAIL learns the discriminator before computing policy rewards" begin
    x, y = Float32[1, 0], Float32[0, 1]
    terminal = fill(NaN32, 2)
    demo = [Transition(x, 1, -100, terminal, true)]
    samples = [Transition(x, 1, -50, terminal, true), Transition(x, 2, 50, terminal, true)]
    policy = Dense(zeros(Float32, 2, 2), false)
    discriminator = deepcopy(policy)
    po, dopt = map(m -> Flux.setup(Descent(1f0), m), (policy, discriminator))
    @test gail_rewards(discriminator, samples) ≈ fill(log(2), 2)
    stats = gail_update!(policy, discriminator, po, dopt, demo, samples; entropy_coefficient=0)
    @test stats.discriminator_loss ≈ log(2)
    # Expert and learner batches have unequal sizes but equal class weight.
    @test discriminator.weight ≈ Float32[0.125 0; -0.125 0]
    rewards = log1p.(exp.([0.125, -0.125]))
    @test stats.rewards ≈ rewards
    @test stats.returns ≈ Float32.(rewards)
    @test stats.policy_loss ≈ sum(rewards) * log(2) / 2 atol=1e-6
    @test policy.weight ≈ Float32[0.03125 0; -0.03125 0]
    @test gail_rewards(Dense(Float32[1000 0; -1000 0], false), samples) ≈ [1000, 0]

    episodes = [Transition(x, 1, 20, y, false), Transition(y, 2, 30, terminal, true), samples[1]]
    second = gail_update!(policy, discriminator, po, dopt, demo, episodes; discount=0.5)
    r = gail_rewards(discriminator, episodes)
    @test second.rewards == r
    @test second.returns ≈ Float32[r[1] + 0.5r[2], r[2], r[3]]
    before = copy.(Flux.trainables((policy, discriminator)))
    @test_throws ArgumentError gail_update!(policy, discriminator, po, dopt, demo, episodes[1:1])
    @test_throws ArgumentError gail_update!(policy, policy, po, dopt, demo, episodes)
    @test_throws ArgumentError gail_update!(policy, discriminator, po, dopt, demo, episodes; discount=NaN)
    @test_throws ArgumentError gail_update!(policy, discriminator, po, dopt, demo, episodes; entropy_coefficient=-1)
    @test_throws DimensionMismatch gail_update!(policy, Dense(2 => 3), po, dopt, demo, samples)
    @test_throws BoundsError gail_update!(policy, discriminator, po, dopt, demo,
                                         [Transition(x, 3, 0, terminal, true)])
    @test Flux.trainables((policy, discriminator)) == before
end
