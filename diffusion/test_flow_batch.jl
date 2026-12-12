using Test, Random
using .JuliaFunDiffusion

@testset "Last-axis interpolation and replay times" begin
    for dims in ((3,),(1,3),(3,3),(3,3,3),(1,2,1,3))
        target = reshape(Float32.(1:prod(dims)),dims)
        for times in (Float32[0,.5,1],Float32[0 .5 1],reshape(Float32[0,.5,1],1,1,3))
            y = rf_interpolate(-target,target,times)
            @test size(y) == dims
            cols, ref = reshape(y,:,3),reshape(target,:,3)
            @test cols[:,1] == -ref[:,1] && iszero(cols[:,2]) && cols[:,3] == ref[:,3]
        end
    end
    x = ones(Float32,3,3)
    model = FlowVectorField(3,1;hidden_dim=4,time_emb_dim=2,n_hidden=1,rng=MersenneTwister(62))
    z, p, q = -x, zeros(Float32,1,3), ones(Float32,1,3)
    t = Float32[0,.5,1]
    expected = rf_batch_sample(x;noise=z,times=reshape(t,1,:))
    @test rf_batch_sample(x;noise=z,times=t) == expected
    @test flow_matching_objective(zero(x),x,z,t) == 4
    @test rf_eval_loss(model,x,p,q;noise=z,times=t) ==
          rf_train_step!(model,x,p,q;noise=z,times=reshape(t,1,1,:))
    for invalid in (ones(3,1),ones(3,3),ones(1,1,2),ones(1,2,3))
        @test_throws ArgumentError rf_interpolate(z,x,invalid)
        @test_throws ArgumentError rf_batch_sample(x;noise=z,times=invalid)
    end
end
