using Test, Flux

@testset "Supervised behavior cloning" begin
    x = Float32[1 0; 0 1]
    labels = [1, 2]
    policy = Dense(zeros(Float32, 2, 2), false)
    opt = Flux.setup(Descent(0.2f0), policy)
    @test bc_actions(policy(x)) == [1, 1]
    @test bc_update!(policy, opt, x, labels) ≈ log(2)
    @test policy.weight ≈ Float32[0.05 -0.05; -0.05 0.05]
    @test bc_actions(policy(x)) == labels
    @test bc_loss(policy(x), permutedims(labels)) < log(2)
    @test bc_loss(reshape([1e4, -1e4], 2, 1), [2]) ≈ 2e4
    @test bc_loss(fill(1f30, 3, 2), labels) ≈ log(3)
    initial = copy(policy.weight)
    @test_throws ArgumentError bc_update!(policy, opt, x, Bool[1, 1])
    @test_throws BoundsError bc_update!(policy, opt, x, [2, 3])
    @test_throws DimensionMismatch bc_update!(policy, opt, x, [1])
    @test_throws ArgumentError bc_update!(policy, opt, fill(NaN32, 2, 2), labels)
    @test_throws DimensionMismatch bc_loss(zeros(3, 4), ones(Int, 2, 2))
    @test_throws DimensionMismatch bc_actions(zeros(3, 0))
    @test policy.weight == initial
end

@testset "BCQ relative support and ties" begin
    q = [10 3; 2 4; 5 4]
    scores = [log(0.1) -1e4; 0. 1e4; log(0.5) 1e4]
    # In the first column action 3 has only 0.3125 probability but
    # exactly half the modal probability, so the inclusive test admits it.
    @test bcq_actions(q, scores; threshold=0.5) == [3, 2]
    @test bcq_actions(q, scores; threshold=0.6) == [2, 2]
    @test bcq_actions(q, scores; threshold=0) == [1, 2]
    @test bcq_actions(q, scores; threshold=1) == [2, 2]
    @test bcq_actions(q, scores .+ 1e5; threshold=0.3) == [3, 2]
    @test bcq_actions(reshape([1., 2.], 2, 1), zeros(2, 1); threshold=1) == [2]
    for invalid in (-0.1, 1.1, Inf, NaN, true)
        @test_throws ArgumentError bcq_actions(q, scores; threshold=invalid)
    end
    @test_throws ArgumentError bcq_actions(q, fill(NaN, 3, 2))
    @test_throws ArgumentError bcq_actions(fill(Inf, 3, 2), scores)
    @test_throws DimensionMismatch bcq_actions(q, scores[:, 1:1])
end

function bcq_fixture()
    x, y = Float32[1, 0], Float32[0, 1]
    data = [Transition(x, 1, 1, copy(y), false; n_steps=3),
            Transition(y, 3, -0.25, fill(NaN32, 2), true)]
    q = Dense(Float32[0 10; 0 5; 0 4], false)
    behavior = Dense(Float32[0 -3; 0 -0.5; 0 0], false)
    target = Dense(Float32[0 50; 0 4; 0 11], false)
    return (; q, behavior), target, data
end

@testset "BCQ action selection and n-step masking" begin
    models, target, data = bcq_fixture()
    # At state 2 action 1 is excluded. Online prefers 2 to 3, while the
    # target critic prefers 3 to 2. The correct evaluation uses Q_target[2].
    @test bcq_targets(models, target, data; discount=0.5) == Float32[1.5, -0.25]
    @test bcq_targets(models, target, data; discount=0.5, threshold=0) == Float32[7.25, -0.25]
    @test bcq_targets(models, target, data; discount=0.5, threshold=1) == Float32[2.375, -0.25]
    unused(_) = error("masked successors should never reach the model")
    @test bcq_targets(nothing, unused, data[2:2]) == Float32[-0.25]
    @test bcq_targets(nothing, unused, data; discount=0) == Float32[1, -0.25]
    @test_throws ArgumentError bcq_targets(models, target, data; discount=1.2)
    @test_throws ArgumentError bcq_targets(models, target, data; threshold=-1)
    @test_throws DimensionMismatch bcq_targets(models, _ -> zeros(2, 1), data)
    data[1].next_state .= NaN32
    @test_throws ArgumentError bcq_targets(models, target, data)
end

@testset "BCQ joint SGD and target synchronization" begin
    models, target, data = bcq_fixture()
    opt = Flux.setup(Descent(0.2f0), models)
    old = deepcopy(models)
    frozen = copy(target.weight)
    stats = bcq_update!(models, target, opt, data; discount=0.5, logit_penalty=0.06, tau=0.25)
    @test stats.targets == Float32[1.5, -0.25]
    @test stats.td_loss ≈ (1 + 3.75) / 2
    @test stats.bc_loss ≈ (log(3) + log(1 + exp(-3) + exp(-0.5))) / 2
    @test stats.regularizer ≈ 0.06 * 9.25 / 6
    @test stats.loss ≈ stats.td_loss + stats.bc_loss + stats.regularizer
    @test models.q.weight ≈ Float32[0.1 10; 0 5; 0 3.9]
    z = old.behavior.weight
    grad = (softmax(z; dims=1) .- Float32[1 0; 0 0; 0 1]) ./ 2 .+ 0.02f0 .* z
    @test models.behavior.weight ≈ z .- 0.2f0 .* grad
    @test target.weight ≈ 0.75f0 .* frozen .+ 0.25f0 .* models.q.weight
    hard = bcq_update!(models, target, opt, data; tau=1, logit_penalty=0, discount=0)
    @test hard.regularizer == 0 && hard.targets == Float32[1, -0.25]
    @test target.weight == models.q.weight && target.weight !== models.q.weight
end

@testset "BCQ validation before parameter updates" begin
    models, target, data = bcq_fixture()
    opt = Flux.setup(Descent(0.1f0), models)
    initial = copy.(Flux.trainables((models, target)))
    for kwargs in ((; tau=0), (; tau=1.2), (; delta=0), (; discount=-1), (; threshold=NaN),
                   (; logit_penalty=-1), (; logit_penalty=Inf))
        @test_throws ArgumentError bcq_update!(models, target, opt, data; kwargs...)
    end
    @test_throws ArgumentError bcq_update!(models, target, opt, data[1:0])
    @test_throws ArgumentError bcq_update!(models, models.q, opt, data)
    @test_throws ArgumentError bcq_update!((q=models.q, behavior=models.q), target, opt, data)
    @test_throws DimensionMismatch bcq_update!(models, Dense(2 => 2), opt, data)
    @test Flux.trainables((models, target)) == initial
end
