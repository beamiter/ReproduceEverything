@testset "Shared linear bandit posterior" begin
    x = [1. 1 2 -1;0 2 -1 1;1 3 -1 3]
    r = [1.5,-0.5,0.7,1.1]
    arms = [1. 2 3 1;1 -1 2 1;1 -1 1 1]
    ucb = LinUCB(3;ridge=0.7,alpha=0.3)
    ts = LinearThompson(3;ridge=0.7,scale=1.2)
    saved = copy(x)
    for i in 1:4
        bandit_update!(ucb,x,i,r[i])
        col = x[:,i]
        bandit_update!(ts,col,r[i])
        @test col==saved[:,i]
    end
    @test x==saved
    a = x*x' + 0.7I
    mu = a \ (x*r)
    radius = [sqrt(dot(c,a \ c)) for c in eachcol(arms)]
    @test contextual_scores(ucb,arms) ≈ arms'*mu + 0.3 .* radius
    rng = MersenneTwister(903)
    expected = arms'*(mu + 1.2*(cholesky(a).U \ randn(rng,3)))
    scores = contextual_scores(ts,arms;rng=MersenneTwister(903))
    @test scores ≈ expected
    @test scores[1]==scores[4]
    @test select_action(ts,arms;rng=MersenneTwister(903))==argmax(scores)
    @test contextual_scores(ucb,arms[:,2:3]) ≈ contextual_scores(ucb,arms)[2:3]
    for b in (LinUCB(3;alpha=0),LinearThompson(3;scale=0))
        stream = MersenneTwister(21)
        @test select_action(b,arms;rng=stream)==1
        @test rand(stream)==rand(MersenneTwister(21))
        bad = copy(arms)
        bad[:,1] .= NaN
        @test contextual_scores(b,bad;legal=Bool[0,1,0,1])==[-Inf,0,-Inf,0]
        @test select_action(b,bad;legal=Bool[0,1,0,1])==2
        @test_throws ArgumentError select_action(b,bad)
        @test_throws ArgumentError select_action(b,arms;legal=falses(4))
        @test_throws DimensionMismatch select_action(b,arms;legal=[true])
        @test_throws DimensionMismatch bandit_update!(b,[1,2],1)
        @test_throws BoundsError bandit_update!(b,arms,5,1)
        @test_throws ArgumentError bandit_update!(b,arms,true,1)
        @test_throws ArgumentError bandit_update!(b,bad,1,1)
        @test_throws ArgumentError bandit_update!(b,arms,2,Inf)
        @test_throws ArgumentError bandit_update!(b,arms,2,floatmax())
        @test contextual_scores(b,arms)==zeros(4)
    end
    @test_throws ArgumentError LinUCB(0)
    @test_throws ArgumentError LinUCB(2;ridge=0)
    @test_throws ArgumentError LinUCB(2;alpha=-1)
    @test_throws ArgumentError LinearThompson(true)
    @test_throws ArgumentError LinearThompson(2;scale=NaN)
end
