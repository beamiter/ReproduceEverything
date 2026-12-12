# Exercise both public APIs with the same fixtures.
@testset "Independent GAE columns and masked gaps" begin
    r = Float32[1 10; 2 20; 3 30]
    zero_values = zeros(Float32,3,2)
    terminal = Bool[0 0; 0 0; 1 1]
    a,y = generalized_advantages(r,zero_values,zero_values,terminal;
                                 discount=1,lambda=1,normalize=false)
    @test a == y == Float32[6 60;5 50;3 30]
    @test size(a) == size(y) == size(r)
    # An interior gap cuts a trace, as does the truncation in column two.
    reward = Float32[1 10; NaN 20; 3 30]
    critic = Float32[1 1; NaN 1; 1 1]
    future = Float32[2 4; NaN 1; Inf NaN]
    mask = Bool[1 1;0 1;1 1]
    truncated = Bool[0 1;0 0;0 0]
    a,y = generalized_advantages(reward,critic,future,terminal;discount=0.5,lambda=1,
                                 valid=mask,truncated,normalize=false)
    @test y == Float32[2 12;0 35;3 30]
    @test a == Float32[1 11;0 34;2 29]
    normalized,targets = generalized_advantages(reward,critic,future,terminal;
        discount=0.5,lambda=1,valid=mask,truncated)
    @test targets==y
    @test normalized[2,1]==0
    @test sum(normalized[mask]) ≈ 0 atol=1e-6
    @test sum(abs2,normalized[mask]) ≈ count(mask) atol=1e-6
    padding = fill(NaN,2,3)
    @test generalized_advantages(padding,padding,padding,falses(2,3);valid=falses(2,3)) ==
          (zeros(Float32,2,3),zeros(Float32,2,3))
    @test_throws DimensionMismatch generalized_advantages(r,vec(critic),future,terminal)
    @test_throws DimensionMismatch generalized_advantages(r,critic,future,terminal;valid=trues(6))
    @test_throws ArgumentError generalized_advantages(r,critic,future,terminal;valid=fill(2,3,2))
end

@testset "GAE preserves returns across a large matching critic bootstrap" begin
    r = [1.,2.,3.]
    v = fill(1e30,3)
    next = [1e30,1e30,NaN]
    terminal = [false,false,true]
    a,y = generalized_advantages(r,v,next,terminal;discount=1,lambda=1,normalize=true)
    @test y==Float32[6,5,3]
    centered = [6.,5.,3.] .- 14/3
    @test a ≈ centered ./ sqrt(sum(abs2,centered)/3)
    @test generalized_advantages(r,v,next,terminal;discount=1,lambda=1,normalize=false)[2]==y
    @test generalized_advantages([1.],[1e30],[Inf],[true])[2]==[1f0]
end
