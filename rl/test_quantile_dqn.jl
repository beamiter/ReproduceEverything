using Test, Flux

@testset "QR-DQN all-pairs loss and selected-action gradients" begin
    z = reshape([-1.2, 0.1, 2.0, 0.3, 1.1, 0.7, -0.1, 0.6], 2, 2, 2)
    targets = [-1.8 -0.13; 1.7 0.23; 0.35 1.9]
    actions = [1, 2]
    weights = [3.0, 1.0]
    δ = 0.75
    # Independent scalar pinball-Huber definition: each predicted quantile
    # sees every target sample of its own transition.
    function reference(x)
        total = 0.0
        for b in 1:2, i in 1:2, j in 1:3
            u = targets[j,b] - x[i,actions[b],b]
            huber = abs(u) <= δ ? u^2 / 2 : δ * (abs(u) - δ / 2)
            total += weights[b] * abs((i-0.5)/2 - (u < 0)) * huber / δ
        end
        return total / (3sum(weights))
    end
    objective(x) = quantile_dqn_loss(x, actions, targets; delta=δ, weights)
    @test objective(z) ≈ reference(z)
    @test quantile_huber_loss(hcat(z[:,1,1], z[:,2,2]), targets[[3,1,2],:];
                              delta=δ, weights=weights .* 1e307) ≈ reference(z)
    grad = only(Flux.gradient(objective, z))
    for i in eachindex(z)
        dx = zeros(size(z))
        dx[i] = 1e-6
        @test grad[i] ≈ (reference(z+dx) - reference(z-dx)) / 2e-6 atol=1e-8
    end
    @test iszero(grad[:,2,1]) && iszero(grad[:,1,2])
    @test quantile_huber_loss(fill(0.0,1,2), [1.0 9.0]; weights=[1,0]) == 0.25
    @test isfinite(quantile_huber_loss(fill(floatmax(Float32),1,1), fill(-floatmax(Float32),1,1)))
    for weights in ([NaN,1], [0,0], [1,-1], [1,Inf])
        @test_throws ArgumentError quantile_dqn_loss(z, actions, targets; weights)
    end
    for delta in (0, -1, Inf, NaN, true)
        @test_throws ArgumentError quantile_huber_loss(zeros(1,2), targets; delta)
    end
    @test_throws DimensionMismatch quantile_huber_loss(zeros(1,2), zeros(1,1))
    @test_throws DimensionMismatch quantile_huber_loss(zeros(1,2), targets; weights=[1])
    @test_throws DimensionMismatch quantile_dqn_loss(z, [1], targets)
    @test_throws BoundsError quantile_dqn_loss(z, [2,3], targets)
    @test_throws ArgumentError quantile_dqn_loss(z, [true,false], targets)
    @test_throws ArgumentError quantile_huber_loss(fill(NaN,1,2), targets)
end

@testset "Double QR-DQN selects by the mean, backs up the whole distribution" begin
    target = cat(Float32[1 2; 9 4], fill(NaN32,2,2), Float32[-1 3; 3 7]; dims=3)
    online = cat(Float32[0 5; 8 5], fill(Inf32,2,2), Float32[3 2; 1 2]; dims=3)
    @test quantile_expected_values(target[:,:,[1,3]]) == [5 1; 3 5]
    @test quantile_expected_values(fill(floatmax(Float32), 3,1,1)) == fill(floatmax(Float32),1,1)
    rewards, flags = Float32[1, 2, 3], [0, 1, 0]
    options = (;discount=0.5, n_steps=[2,3,1])
    double = quantile_dqn_targets(rewards, flags, target; online_next=online, options...)
    @test double == Float32[1.5 2 2.5; 2 2 4.5]
    @test eltype(double) == Float32
    @test quantile_dqn_targets(rewards, flags, target; options...) == [1.25 2 4.5; 3.25 2 6.5]
    @test quantile_dqn_targets([4], [false], fill(NaN,2,1,1); discount=0) == fill(4,2,1)
    @test quantile_dqn_targets([2], [true], fill(Inf,2,1,1)) == fill(2,2,1)
    @test_throws ArgumentError quantile_dqn_targets(rewards, [0,0,0], target)
    @test_throws ArgumentError quantile_dqn_targets(rewards, flags, target; n_steps=[1,0,1])
    @test_throws ArgumentError quantile_dqn_targets(rewards, flags, target; discount=1.5)
    @test_throws ArgumentError quantile_dqn_targets(rewards, [0,0.1,0], target)
    @test_throws DimensionMismatch quantile_expected_values(zeros(0,1,1))
    @test_throws DimensionMismatch quantile_dqn_targets([1], [false], target)
    @test_throws DimensionMismatch quantile_dqn_targets(rewards, flags, target; online_next=zeros(2,1,3))
end

@testset "QR-DQN Flux updates use detached targets and respect terminal masks" begin
    head(w) = Flux.Chain(Flux.Dense(w, false), x -> reshape(x, 2, 2, :))
    x = Float32[1,0]
    next = Float32[0,1]
    padded = Float32[NaN,Inf]
    transitions = [Transition(x, 1, 0, next, false; n_steps=2),
                   Transition(x, 2, -1, padded, true)]
    online = head(Float32[0 0; 0 2; 0 2; 0 2])
    target = head(Float32[0 4; 0 4; 0 1; 0 3])
    saved = copy(target[1].weight)
    opt = Flux.setup(Flux.Descent(1f0), online)
    config = DQNConfig(discount=0.5)
    loss, errors = quantile_dqn_update!(online, target, opt, transitions; config, weights=[3,1])
    # Double selection picks action 2, giving target samples 1/4 and 3/4.
    # For the second transition the terminal target is -1 for both quantiles.
    @test loss ≈ 0.75*(0.25^2+0.75^2)/4 + 0.25*0.5
    @test online[1].weight[:,1] ≈ [0.09375, 0.28125, -0.1875, -0.0625]
    @test online[1].weight[:,2] == [0, 2, 2, 2]
    @test errors ≈ [-0.3125, 0.875]
    @test target[1].weight == saved

    # A symmetric two-outcome return has zero mean but different lower
    # and upper estimates. With delta=2, one SGD step reaches the exact
    # Huber-smoothed solutions 2τ-1 at τ=1/4 and 3/4.
    model = head(zeros(Float32,4,2))
    data = [Transition(x,1,r,padded,true) for r in (-1,1)]
    state = Flux.setup(Flux.Descent(4f0), model)
    unused(_) = error("terminal successor was evaluated")
    quantile_dqn_update!(model, unused, state, data; config=DQNConfig(huber_delta=2))
    @test model[1].weight[:,1] == [-0.5,0.5,0,0]
    zero_data = [Transition(next,2,0,padded,false)]
    _, td = quantile_dqn_update!(model, unused, state, zero_data; config=DQNConfig(discount=0))
    @test td == [0]
    before = copy(model[1].weight)
    @test_throws ArgumentError quantile_dqn_update!(model, target, state, data; weights=[0,0])
    @test_throws ArgumentError quantile_dqn_update!(model, target, state, zero_data)
    @test model[1].weight == before
end
