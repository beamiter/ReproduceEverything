using Test, Flux, Random

@testset "IQN cosine features, paired state columns and risk quadrature" begin
    build() = IQNNetwork(2, 3; hidden_dim=8, n_cos=4, rng=MersenneTwister(812))
    model = build()
    x = Float32[1 0; 0 1]
    taus = Float32[0.1 1; 0.3 0.4; 0.9 0]
    z = model(x, taus)
    @test size(z) == (3,3,2)
    @test z == build()(x, taus)
    for b in 1:2, j in 1:3
        basis = [cospi(k * taus[j,b]) for k in 1:4]
        reference = model.head(model.features(x[:,b]) .* model.embedding(basis))
        @test z[j,:,b] ≈ reference atol=1e-6
    end
    @test model(x[:,1], taus[:,1])[:,:,1] ≈ z[:,:,1]
    @test iqn_values(model, x, taus) ≈ quantile_expected_values(z)
    @test model(x, taus[:,1]) == model(x, repeat(taus[:,1], 1, 2))
    @test_throws ArgumentError IQNNetwork(2,3; n_cos=0)
    @test_throws ArgumentError IQNNetwork(2,3; hidden_dim=true)
    @test_throws DimensionMismatch model(x, zeros(3,1))
    @test_throws DimensionMismatch model(x, Float32[])
    for t in (-0.01, 1.01, Inf, NaN, true)
        @test_throws ArgumentError model(x, [t])
    end
end

@testset "IQN sampled fractions weight every target within each sample" begin
    z = reshape([-1., 2., 0.2, 0.8, 0.1, 0.2, -0.5, 0.75], 2,2,2)
    actions = [2, 1]
    y = [-1. 2.; 0.4 0.5; 1.5 -0.3]
    taus = [0.05 0.95; 0.8 0.4]
    weights = [1., 3.]
    loss = 0.
    expected = zeros(size(z))
    for b in 1:2, i in 1:2, j in 1:3
        u = y[j,b] - z[i,actions[b],b]
        factor = weights[b] / sum(weights) / 3 * abs(taus[i,b] - (u < 0))
        loss += factor * (abs(u) <= 0.5 ? u^2 : abs(u) - 0.25)
        expected[i,actions[b],b] -= factor * clamp(u / 0.5, -1, 1)
    end
    objective(q) = iqn_loss(q, actions, y, taus; delta=0.5, weights)
    @test objective(z) ≈ loss
    @test only(Flux.gradient(objective, z)) ≈ expected
    @test iqn_loss(z, actions, y, [0.25,0.75]) == quantile_dqn_loss(z, actions, y)
    @test_throws ArgumentError iqn_loss(z, actions, y, taus; weights=zeros(2))
    @test_throws DimensionMismatch iqn_loss(z, actions, y, [0.3])
    @test_throws BoundsError iqn_loss(z, [1,3], y, taus)
end

@testset "Double IQN independently samples selectors and target distributions" begin
    x, y = Float32[1,0], Float32[0,1]
    invalid = fill(NaN32, 2)
    data = [Transition(x, 1, 1, y, false; n_steps=2),
            Transition(y, 2, -1, invalid, true),
            Transition(x, 2, 0, x, false)]
    rng = MersenneTwister(813)
    expected_rng = copy(rng)
    nt, ns = 4, 3
    target_taus = rand(expected_rng, Float32, nt, 2)
    select_taus = rand(expected_rng, Float32, ns, 2)
    function target(states, taus)
        @test states == hcat(y, x)
        @test taus == target_taus
        return cat(reshape(taus .+ 4, nt,1,2), reshape(taus, nt,1,2); dims=2)
    end
    function online(states, taus)
        @test states == hcat(y, x)
        @test taus == select_taus
        # The first column chooses action 2. The second ties and takes action 1.
        return cat(reshape(Float32[0 0; 0 0; 0 0], ns,1,2),
                   reshape(Float32[-1 0; 3 0; -1 0], ns,1,2); dims=2)
    end
    result = iqn_targets(online, target, data; n_target=nt, n_select=ns, discount=0.5, rng)
    @test result ≈ hcat(1 .+ 0.25 .* target_taus[:,1], fill(-1, nt), 0.5 .* (target_taus[:,2] .+ 4))
    unused = (s,t) -> error("masked successor was evaluated")
    @test iqn_targets(unused, unused, data[2:2]; n_target=2, rng) == fill(-1,2,1)
    @test iqn_targets(unused, unused, data; discount=0, n_target=2, rng) == [1 -1 0; 1 -1 0]
    @test rand(rng) == rand(expected_rng)
    @test_throws ArgumentError iqn_targets(online, target, data; n_select=0)
    @test_throws ArgumentError iqn_targets(online, target, data; n_target=true)
    wrong_count(x,t) = zeros(Float32,1,2,size(x,2))
    @test_throws DimensionMismatch iqn_targets(wrong_count, wrong_count, data; n_target=1, n_select=2)
    @test_throws DimensionMismatch iqn_targets(wrong_count, wrong_count, data; n_target=2, n_select=1)
end

@testset "IQN optimizer uses fixed targets and fresh prediction fractions" begin
    rng = MersenneTwister(814)
    model = IQNNetwork(2,2; n_cos=5, hidden_dim=8, rng)
    target = deepcopy(model)
    opt = Flux.setup(Flux.Descent(0.1f0), model)
    x, y = Float32[1,0], Float32[0,1]
    data = [Transition(x, 1, 1, y, false), Transition(y, 2, -1, fill(NaN32,2), true)]
    ref = copy(rng)
    targets = iqn_targets(model, target, data; n_target=3, n_select=4, rng=ref)
    taus = rand(ref, Float32, 5, 2)
    loss = iqn_loss(model(hcat(x,y), taus), [1,2], targets, taus)
    initial = copy.(Flux.trainables(model))
    result = iqn_update!(model, target, opt, data; n_target=3, n_select=4, n_quantiles=5, rng)
    @test result.taus == taus && result.targets == targets
    @test result.loss ≈ loss
    @test rand(rng) == rand(ref)
    @test Flux.trainables(model) != initial
    @test Flux.trainables(target) == initial
    @test all(p -> all(isfinite, p), Flux.trainables(model))
    @test_throws ArgumentError iqn_update!(model, model, opt, data)
    @test_throws ArgumentError iqn_update!(model, target, opt, data; n_quantiles=0)
end
