@testset "Bounded bandit feedback and untried arms" begin
    for create in (UCB1, BernoulliThompson, EXP3)
        @test_throws ArgumentError create(0)
        @test_throws ArgumentError create(true)
        b = create(3)
        @test_throws BoundsError bandit_update!(b,4,0)
        @test_throws ArgumentError bandit_update!(b,true,1)
        for r in (-0.01,1.01,NaN,Inf)
            @test_throws ArgumentError bandit_update!(b,2,r)
        end
    end
    b = UCB1(3)
    for (i,r) in enumerate([1,0.5,0])
        @test select_action(b) == i
        @test bandit_update!(b,i,r) === b
    end
    @test select_action(b) == 1
    bandit_update!(b,1,0)
    @test b.means == [0.5,0.5,0]
    @test select_action(b) == 2
    @test b.counts == [2,1,1]
end

@testset "Bernoulli posterior selection" begin
    b = BernoulliThompson(2)
    @test_throws ArgumentError bandit_update!(b,2,0.5)
    for r in (1,true,0)
        bandit_update!(b,1,r)
    end
    @test b.alpha == [3,1] && b.beta == [2,1]
    # P(Beta(3,2) > Uniform(0,1)) = E[Beta(3,2)] = 3/5.
    draw(rng,n) = [select_action(b; rng) for _ in 1:n]
    outcomes = draw(MersenneTwister(441),20_000)
    @test outcomes[1:100] == draw(MersenneTwister(441),100)
    @test count(==(1),outcomes)/length(outcomes) ≈ 0.6 atol=0.015
    @test b.alpha == [3,1] && b.beta == [2,1]
end

@testset "EXP3 corrects by the sampling probability" begin
    for g in (0,-1,1.01,NaN,true)
        @test_throws ArgumentError EXP3(2;gamma=g)
    end
    b = EXP3(2;gamma=0.4)
    @test bandit_probabilities(b) == [0.5,0.5]
    bandit_update!(b,2,1)
    p = 0.2 + 0.6/(1+exp(-0.4))
    @test bandit_probabilities(b) ≈ [1-p,p]
    bandit_update!(b,1,0.7)
    @test b.logweights[2] - b.logweights[1] ≈ 0.4 - 0.2*0.7/(1-p)
    @test_throws ArgumentError bandit_update!(b,2,-1)
    for _ in 1:10_000
        bandit_update!(b,1,1)
    end
    @test bandit_probabilities(b) ≈ [0.8,0.2]
    @test maximum(b.logweights) == 0
    @test bandit_probabilities(bandit_update!(EXP3(3;gamma=1),2,1)) == fill(1/3,3)
    rng = MersenneTwister(97)
    @test count(_ -> select_action(b; rng)==1, 1:5000)/5000 ≈ 0.8 atol=0.025
end
