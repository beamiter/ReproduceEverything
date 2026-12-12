using Test, Random, Flux
using .JuliaFunE2E

@testset "Transport uses the last axis for times and can replay a draw" begin
    for dims in ((3,),(1,3),(3,3),(2,5,3),(2,4,1,3))
        rng = MersenneTwister(344)
        before = copy(rng)
        x = reshape(Float32.(1:prod(dims)),dims)
        z = fill(-1f0,dims)
        for times in (Float32[0,.25,1],Float32[0 .25 1],reshape(Float32[0,.25,1],1,1,3))
            y,v,t,n = sample_optimal_transport(x;rng,noise=z,times)
            @test size(y) == size(x) == size(v) == size(n)
            @test t == vec(times) && n == z && v == x-z
            cols = reshape(y,:,3)
            @test all(==(-1f0),cols[:,1])
            @test cols[:,2] == -.75f0 .+ .25f0 .* reshape(x,:,3)[:,2]
            @test cols[:,3] == reshape(x,:,3)[:,3]
        end
        @test rand(rng,10) == rand(before,10)
    end
    x = ones(Float32,2,5,3)
    rng = MersenneTwister(101)
    before = copy(rng)
    for t in ([0.1,0.2],ones(3,1),ones(2,3))
        @test_throws DimensionMismatch sample_optimal_transport(x;rng,times=t)
    end
    for t in ([0,0,-.1],[1,2,0],[1,0,NaN])
        @test_throws ArgumentError sample_optimal_transport(x;rng,times=t)
    end
    @test_throws DimensionMismatch sample_optimal_transport(x;rng,noise=ones(2,5))
    @test_throws ArgumentError sample_optimal_transport(x;rng,noise=fill(1e80,size(x)))
    @test rand(rng,4) == rand(before,4)
    r = sample_optimal_transport(x;rng)
    @test r == sample_optimal_transport(x;times=r[3],noise=r[4])
end

@testset "Velocity stages retain distinct values and require the entire batch" begin
    x = zeros(Float32,2,3,4)
    scratch = similar(x)
    encoding = Ref(:feature)
    function timefield(y,t,context)
        @assert context === encoding && length(t)==4
        scratch .= reshape(t,1,1,:)
        return scratch
    end
    for (method,stages) in ((:euler,1),(:heun,2),(:midpoint,2),(:rk4,4))
        answer = integrate_velocity(timefield,x,encoding;n_steps=1,method)
        @test answer == fill(method === :euler ? 0f0 : .5f0,size(x))
        huge(y,t,c) = fill(floatmax(Float32),size(y))
        @test integrate_velocity(huge,x,encoding;n_steps=1,method) == fill(floatmax(Float32),size(x))
        for wrong in 1:stages
            calls = Ref(0)
            function malformed(y,t,context)
                calls[] += 1
                return calls[] == wrong ? ones(Float32,2,3) : y
            end
            @test_throws DimensionMismatch integrate_velocity(malformed,x,encoding;n_steps=1,method)
            @test calls[] == wrong
        end
        # A constant linear field has a known discrete Jacobian. Copying
        # slopes between calls must preserve its reverse-mode derivative.
        scalar = .25f0
        response = only(integrate_velocity((y,t,a)->a.*y,ones(Float32,1),scalar;n_steps=2,method))
        loss(state) = sum(integrate_velocity((y,t,a)->a.*y,state,scalar;n_steps=2,method))
        gradient = Flux.gradient(loss,x)[1]
        @test gradient ≈ fill(response,size(x)) atol=2f-6
    end
    @test all(iszero,x)
end
