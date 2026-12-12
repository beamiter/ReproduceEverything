using Test, Random
using .JuliaFunExperiments

@testset "Batch times never expand a feature dimension" begin
    rng = MersenneTwister(601)
    snapshot = copy(rng)
    for shape in ((3,),(1,3),(3,3),(3,4,3),(2,2,1,3))
        target = reshape(Float32.(1:prod(shape)),shape)
        z = -target
        for times in (Float32[0,.5,1],Float32[0 .5 1],reshape(Float32[0,.5,1],1,1,3))
            pair = flow_matching_pair(rng,target;noise=z,times)
            @test size(pair.input) == size(pair.target_velocity) == shape
            @test pair.target_velocity == 2target
            @test size(pair.times) == ntuple(i->i==length(shape) ? 3 : 1,length(shape))
            out, expected = reshape(pair.input,:,3), reshape(target,:,3)
            @test out[:,1] == -expected[:,1] && all(iszero,out[:,2]) && out[:,3] == expected[:,3]
        end
    end
    @test rand(rng,5) == rand(snapshot,5)
    # Keep support for explicitly varying per-feature times at full rank.
    data = ones(Float32,2,4,3)
    times = reshape(Float32.(0:5)./5,2,1,3)
    @test flow_matching_pair(rng,data;noise=zero(data),times).input == times .* data
    for times in (zeros(2),ones(4,3),ones(1,3,3),ones(1,4,3,3),ones(3,1))
        @test_throws DimensionMismatch flow_matching_pair(rng,data;times)
    end
    @test_throws DimensionMismatch flow_matching_pair(rng,data;noise=ones(2,4))
    @test_throws ArgumentError flow_matching_pair(rng,data;noise=fill(Inf32,size(data)))
    @test_throws ArgumentError flow_matching_pair(rng,data;times=[0,NaN,1])
    @test rand(rng,4) == rand(snapshot,4)
    @test size(flow_matching_pair(rng,ones(Int,2,3);times=[0,.5,1]).input) == (2,3)
end

@testset "Fixed flow buffers, stages and scalar times" begin
    x = zeros(2,4,3)
    scratch = similar(x)
    for (method,n) in ((:euler,1),(:heun,2),(:midpoint,2),(:rk4,4))
        f(y,t) = (scratch .= t)
        @test integrate_flow(f,x;steps=1,method) == fill(method===:euler ? 0. : .5,size(x))
        g(y,t) = (scratch .= y .+ cos(t))
        @test integrate_flow(g,x;steps=5,method) == integrate_flow((y,t)->y .+ cos(t),x;steps=5,method)
        @test only(integrate_flow((y,t)->fill(floatmax(Float64),1),[0.];steps=1,method)) == floatmax(Float64)
        for bad in 1:n
            calls = Ref(0)
            function wrong(y,t)
                calls[] += 1
                return calls[]==bad ? zeros(2,4) : y
            end
            @test_throws DimensionMismatch integrate_flow(wrong,x;steps=1,method)
            @test calls[] == bad
        end
    end
    @test all(iszero,x)
end
