using Test, Flux

@testset "Discrete CQL stable penalty and TD gradient" begin
    q = reshape([2., 1.], 2, 1)
    terms = cql_loss(q, [1], [1.5]; alpha=2)
    @test terms.td_loss ≈ 0.125
    @test terms.penalty ≈ log1p(exp(-1))
    @test terms.loss ≈ terms.td_loss + 2 * terms.penalty
    g = only(Flux.gradient(x -> cql_loss(x, [1], [1.5]; alpha=2).loss, q))
    p = 1 / (1 + exp(1))
    @test vec(g) ≈ [0.5 - 2p, 2p]
    @test cql_loss(fill(1f30, 2, 1), [1], [1f30]).penalty ≈ log(2)
    @test cql_loss(reshape(Float32[1e4, -1e4], 2, 1), [2], [0]).penalty ≈ 2e4
    @test cql_loss(q, [1], [0]; alpha=0).loss == first(dqn_loss(q, [1], [0]))
    @test_throws BoundsError cql_loss(q, [3], [0])
    @test_throws DimensionMismatch cql_loss(q, [1], [0, 1])
    @test_throws ArgumentError cql_loss(fill(Inf, 2, 1), [1], [0])
    @test_throws ArgumentError cql_loss(zeros(2, 0), Int[], Float64[])
    for bad in (-1, NaN, Inf, false)
        @test_throws ArgumentError cql_loss(q, [1], [0]; alpha=bad)
    end
end

@testset "IQL asymmetric regression and detached actor weights" begin
    @test expectile_loss([-1., 2.]; expectile=0.75) ≈ (0.25 + 3) / 2
    @test only(Flux.gradient(r -> expectile_loss(r; expectile=0.75), [-1., 2.])) ≈ [-0.25, 1.5]
    @test_throws ArgumentError expectile_loss(Float32[])
    @test_throws ArgumentError expectile_loss([NaN])
    for bad in (0, 1, NaN, Inf)
        @test_throws ArgumentError expectile_loss([1.]; expectile=bad)
    end
    q1, q2 = reshape([3., 9.], 2, 1), reshape([2., 8.], 2, 1)
    logits = zeros(2, 1)
    args = (q1, q2, [1.], logits, [1.], [3.])
    result = iql_loss(q1, q2, [1.], logits, [1], [1.], [3.]; expectile=0.75, beta=1e4, max_weight=4)
    @test result.q_loss ≈ 2.5
    @test result.value_loss ≈ 3
    @test result.actor_loss ≈ 4log(2)
    @test result.loss ≈ 5.5 + 4log(2)
    # Use an uncapped weight so the V gradient would differ if actor weights were live.
    grads = Flux.gradient(args...) do a, b, v, l, t, lower
        iql_loss(a, b, v, l, [1], t, lower; expectile=0.75, beta=log(2)).loss
    end
    @test vec(grads[1]) ≈ [2., 0.]
    @test vec(grads[2]) ≈ [1., 0.]
    @test grads[3] ≈ [-3.]
    @test vec(grads[4]) ≈ [-2., 2.]
    @test isnothing(grads[5]) && isnothing(grads[6])
    @test iql_loss(q1, q2, [1.], logits, [1], [1.], [3.]; beta=0).actor_loss ≈ log(2)
    for kwargs in ((; beta=-1), (; beta=Inf), (; max_weight=0), (; max_weight=NaN))
        @test_throws ArgumentError iql_loss(q1, q2, [1.], logits, [1], [1.], [3.]; kwargs...)
    end
    @test_throws DimensionMismatch iql_loss(q1, q2, [1., 1.], logits, [1], [1.], [3.])
    @test_throws DimensionMismatch iql_loss(q1, q2, [1.], zeros(3, 1), [1], [1.], [3.])
end

function offline_fixture()
    s1, s2 = Float32[1, 0], Float32[0, 1]
    data = [Transition(s1, 1, 1, s2, false; n_steps=3),
            Transition(s2, 2, -0.25, fill(NaN32, 2), true)]
    network() = Dense(zeros(Float32, 2, 2), false)
    models = (q1=network(), q2=network(), value=Dense(Float32[1 4], false), actor=network())
    target = (q1=Dense(Float32[3 4; 0 6], false), q2=Dense(Float32[4 0; 0 2], false))
    return models, target, data
end

@testset "Offline n-step backups, one SGD update and Polyak targets" begin
    models, target, data = offline_fixture()
    saved = deepcopy(data)
    before = deepcopy(target)
    opt = Flux.setup(Descent(0.1f0), models)
    stats = iql_update!(models, target, opt, data; discount=0.5, expectile=0.75,
                        beta=1, max_weight=4, tau=0.25)
    @test stats.targets == Float32[1.5, -0.25]
    @test stats.value_loss ≈ 2
    @test stats.actor_loss ≈ (4 + exp(-2)) * log(2) / 2
    @test models.q1.weight ≈ models.q2.weight ≈ Float32[0.075 0; 0 -0.0125]
    @test models.value.weight ≈ Float32[1.15 3.95]
    @test models.actor.weight ≈ Float32[0.1 -0.025exp(-2); -0.1 0.025exp(-2)]
    @test target.q1.weight ≈ 0.75f0 * before.q1.weight + 0.25f0 * models.q1.weight
    @test target.q2.weight ≈ 0.75f0 * before.q2.weight + 0.25f0 * models.q2.weight
    @test all(isequal(a.state, b.state) && isequal(a.next_state, b.next_state) for (a, b) in zip(data, saved))

    models, target, data = offline_fixture()
    old_target = copy(target.q1.weight)
    q = models.q1
    opt = Flux.setup(Descent(0.1f0), q)
    config = DQNConfig(discount=0.5)
    terms = cql_update!(q, target.q1, opt, data; config, alpha=1, tau=0.25)
    @test terms.targets == Float32[1.5, -0.25]  # online chooses action 1, not the target argmax
    @test terms.penalty ≈ log(2)
    @test q.weight ≈ Float32[0.075 -0.025; -0.025 0.0125]
    @test target.q1.weight ≈ 0.75f0 * old_target + 0.25f0 * q.weight

    models, target, data = offline_fixture()
    inactive = [Transition(Float32[1, 0], 1, 0.75, Float32[NaN, Inf], false)]
    opt = Flux.setup(Descent(0.1f0), models)
    @test iql_update!(models, target, opt, inactive; discount=0).targets == Float32[0.75]
    opt = Flux.setup(Descent(0.1f0), models.q1)
    @test cql_update!(models.q1, target.q1, opt, inactive; config=DQNConfig(discount=0)).targets == Float32[0.75]
end

@testset "Offline validation precedes parameter updates" begin
    m, target, data = offline_fixture()
    opt = Flux.setup(Descent(0.1f0), m)
    qopt = Flux.setup(Descent(0.1f0), m.q1)
    saved = copy.(Flux.trainables((m, target)))
    for tau in (0, -1, NaN, 1.1)
        @test_throws ArgumentError iql_update!(m, target, opt, data; tau)
        @test_throws ArgumentError cql_update!(m.q1, target.q1, qopt, data; tau)
    end
    @test_throws ArgumentError iql_update!(m, target, opt, data; expectile=1.5)
    @test_throws ArgumentError iql_update!(m, target, opt, data[1:0])
    @test_throws ArgumentError iql_update!(m, (; m.q1, m.q2), opt, data)
    @test_throws ArgumentError cql_update!(m.q1, m.q1, qopt, data)
    @test_throws DimensionMismatch cql_update!(m.q1, Dense(2 => 3), qopt, data)
    data[1].next_state[1] = NaN32
    @test_throws ArgumentError cql_update!(m.q1, target.q1, qopt, data)
    @test_throws ArgumentError iql_update!(m, target, opt, data)
    @test Flux.trainables((m, target)) == saved
end
