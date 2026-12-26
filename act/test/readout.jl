@testset "Full ACT shared readout" begin
    for (d,n) in ((3,12),(12,3))
        x = randn(Random.Xoshiro(82),Float32,d,n)
        y = randn(Random.Xoshiro(9),Float32,2,n)
        w,b = ACT.ridge_head(x,y,0.01)
        # The ridge residual is orthogonal to the unpenalized intercept.
        err = w'*x .+ b .- y
        @test maximum(abs,sum(err,dims=2)) < 2e-5
        @test maximum(abs,x*err' .+ 0.01*w) < 2e-5
        @test_throws DimensionMismatch ACT.ridge_head(x,y[:,1:end-1],0.01)
        @test_throws ArgumentError ACT.ridge_head(x,y,0)
    end
    x = randn(Random.Xoshiro(19),Float32,512,10)
    y = randn(Random.Xoshiro(30),Float32,14,10)
    weights = ACT.Weights("action_head.weight"=>zeros(Float32,512,14),
                          "action_head.bias"=>zeros(Float32,14))
    stats = ACT.Weights("action.mean"=>ones(Float32,14),"action.std"=>fill(2f0,14))
    p = Policy(:random,weights,stats,zeros(Float32,512,302))
    @test fit_full_head!(p,x,y) === p
    @test maximum(abs,2 .* ACT.dense(p,"action_head",x) .+ 1 .- y) < 1e-5
    @test_throws DimensionMismatch fit_full_head!(p,x[1:511,:],y)
    @test_throws DimensionMismatch fit_full_head!(p,x,y[1:1,:])
    @test_throws ArgumentError fit_full_head!(p,x,fill(NaN,size(y)))
    @test_throws ArgumentError fit_full_head!(Policy(:original,weights,stats,p.positions),x,y)
end
