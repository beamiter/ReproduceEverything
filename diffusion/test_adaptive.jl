using Test, Random
using .JuliaFunDiffusion

@testset "Fixed integration retains a field's reusable output" begin
    x = [1. 0.; -2. 3.]
    baseline = copy(x)
    scratch = similar(x)
    fresh(y,t) = sin.(y) .+ t
    reusable(y,t) = (scratch .= sin.(y) .+ t)
    for method in (:euler,:midpoint,:heun,:rk4)
        @test integrate_field(reusable,x;method,K=12) ==
              integrate_field(fresh,x;method,K=12)
        @test x == baseline
        @test_throws DimensionMismatch integrate_field((y,t)->zeros(1,1),x;method)
        @test_throws DimensionMismatch integrate_field((y,t)->1.,x;method)
        @test only(integrate_field((y,t)->ones(Float16,1,1),zeros(Float16,1,1);method,K=8192)) == 1
        @test only(integrate_field((y,t)->fill(typemax(Int),1,1),zeros(1,1);method,K=1)) ≈ Float64(typemax(Int))
    end
    z = zeros(1,1)
    work = similar(z)
    for method in (:heun,:rk4)
        @test only(integrate_field((y,t)->(work .= t),z;K=1,method)) == .5
        @test only(integrate_field((y,t)->fill(floatmax(Float64),1,1),z;K=1,method)) == floatmax(Float64)
    end
end

@testset "Exact order conditions for 5(4) stages and continuous extension" begin
    J = JuliaFunDiffusion
    Q = Rational{BigInt}
    A,c,e,p = Q.(J._DP_A),Q.(J._DP_C),Q.(J._DP_E),Q.(J._DP_P)
    b = A[end,:]
    @test vec(sum(A;dims=2)) == c
    @test vec(sum(p;dims=2)) == b
    @test p[:,1] == [1,0,0,0,0,0,0]
    @test p * [1,2,3,4] == [0,0,0,0,0,0,1]
    # Each pair is a stage elementary weight and its rooted-tree density.
    ac = A*c
    trees = (((one.(c),1),),
             ((c,2),),
             ((c.^2,3),(ac,6)),
             ((c.^3,4),(c.*ac,8),(A*(c.^2),12),(A*ac,24)),
             ((c.^4,5),(c.^2 .* ac,10),(ac.^2,20),(c.*(A*(c.^2)),15),
              (c.*(A*ac),30),(A*(c.^3),20),(A*(c.*ac),40),
              (A*(A*(c.^2)),60),(A*(A*ac),120)))
    for (order,group) in enumerate(trees), (weights,density) in group
        @test sum(b.*weights) == 1//density
        if order<=4
            @test sum((b-e).*weights) == 1//density
            @test transpose(p)*weights == [(j==order ? 1 : 0)//density for j in 1:4]
        end
    end
end

@testset "Adaptive solve, reverse times, rejection and dense samples" begin
    x = [1. 0.25; -3. 2.]
    saved_x = copy(x)
    opts = (;rtol=1e-9,atol=1e-12,initial_step=1)
    grid = vcat(0., collect(range(0.,1.;length=301)),1.)
    storage = similar(x)
    calls = Ref(0)
    function scratch(y,t)
        calls[] += 1
        @assert size(t)==(1,2) && t[1]==t[2] && 0<=t[1]<=1
        return copyto!(storage,y)
    end
    r = @inferred adaptive_integrate_field(scratch,x;opts...,saveat=grid)
    @test x == saved_x
    @test r.accepted > 1 && r.rejected > 0 && 0 < r.max_error_ratio <= 1
    @test calls[] == r.evaluations == 1+6*(r.accepted+r.rejected)
    @test r.time == 1 && r.times == grid
    @test size(r.saved) == (2,2,length(grid))
    @test r.saved[:,:,1] == r.saved[:,:,2] == x
    @test r.saved[:,:,end] == r.saved[:,:,end-1] == r.state
    @test maximum(abs,r.saved .- reshape(exp.(grid),1,1,:).*x) < 5e-9
    @test r.state ≈ exp(1)*x rtol=4e-10
    # No derivative evaluations or controller changes are due to saveat.
    plain = adaptive_integrate_field((y,t)->y,x;opts...)
    @test plain.state == r.state && plain.evaluations == r.evaluations
    @test size(plain.saved) == (2,2,0)
    same = adaptive_integrate_field((out,y,t)->copyto!(out,y),x;opts...,saveat=grid,inplace=true)
    @test same == r
    back = adaptive_integrate_field((y,t)->y,r.state;opts...,saveat=reverse(grid),tspan=(1,0))
    @test back.time == 0 && back.state ≈ x
    @test maximum(abs,reverse(back.saved;dims=3)-r.saved)<7e-9
    @test r.state == r.saved[:,:,end]
    r.saved[1,1,end] += 1
    @test r.state == plain.state && x == saved_x
    zero_span = adaptive_integrate_field((y,t)->error("no calls"),x;tspan=(2,2),saveat=[2,2])
    @test zero_span.state == x && zero_span.state !== x
    @test zero_span.evaluations == zero_span.accepted == zero_span.rejected == 0
    @test zero_span.saved[:,:,2] == x
    # One active component forces the same step sequence in a padded batch.
    scalar = adaptive_integrate_field((y,t)->y,ones(1,1);opts...)
    batch = adaptive_integrate_field((y,t)->y,hcat(ones(1,1),zeros(1,1000));opts...)
    @test scalar.accepted == batch.accepted && scalar.rejected == batch.rejected
    for T in (Float32,Float64), n in (10,31,100,1003), tspan in ((0,1),(1,0))
        capped = adaptive_integrate_field((y,t)->t,zeros(T,1,1);tspan,
                                          initial_step=1/n,max_step=1/n,max_steps=n)
        @test capped.time == last(tspan) && capped.accepted == n
        @test capped.rejected == 0 && capped.evaluations == 1+6n
    end
    @test batch.state[1] == only(scalar.state) && all(iszero,batch.state[2:end])
end

@testset "Time dependence, precision and conditioning" begin
    for T in (Float16,Float32,Float64)
        x = T[0.2 0.5 0.8]
        f(y,t) = cos.(t) .* y .* (1 .- y)
        times = range(-.25,1.5;length=41)
        r = adaptive_integrate_field(f,x;tspan=(-.25,1.5),saveat=times,
                                      atol=1e-9,rtol=1e-7,max_step=.25)
        @test eltype(r.state) === promote_type(Float32,T)
        @test r.accepted >= 7
        for (i,t) in enumerate(times)
            truth = 1 ./ (1 .+ (1 ./ Float64.(x) .- 1).*exp(sin(-.25)-sin(t)))
            @test r.saved[:,:,i] ≈ truth atol=6e-7
        end
    end
    r = adaptive_integrate_field((x,t)->t,zeros(Int,1,3);initial_step=1.,saveat=[.25,.5,1.])
    @test r.state ≈ fill(.5,1,3)
    @test r.saved[1,1,:] ≈ [.03125,.125,.5]
    @test r.accepted == 1 && r.evaluations == 7
    setprecision(BigFloat,160) do
        f(y,t) = 4 .* t.^3
        r = adaptive_integrate_field(f,zeros(BigFloat,1,1);initial_step=1,rtol=big"1e-30",atol=0,
                                     saveat=[.375,1])
        @test r.state[1] ≈ 1 atol=big"1e-40"
        @test r.saved[1,1,1] ≈ big".375"^4 atol=big"1e-40"
    end
    rng = MersenneTwister(46)
    model = FlowVectorField(4,2;hidden_dim=8,time_emb_dim=6,n_hidden=1,rng)
    z, a, b = randn(rng,Float32,4,3), randn(rng,Float32,2,3), randn(rng,Float32,2,3)
    field = (x,t)->model(x,t,a,b)
    result = adaptive_integrate_field(field,z;rtol=1e-6,atol=1e-7)
    @test result.state ≈ rk4_integrate_field(field,z;K=128) rtol=2e-6
    @test result.evaluations < 4*128
end

@testset "Adaptive failure is explicit and preserves its input" begin
    x = ones(1,2)
    f(y,t) = y
    calls = Ref(0)
    for kwargs in ((;rtol=Inf),(;atol=-1),(;atol=0,rtol=0),(;max_steps=0),(;max_steps=true),
                   (;initial_step=0),(;max_step=-1),(;max_step=NaN),(;tspan=(1,NaN)),
                   (;tspan=(1,)),(;saveat=[1.2]),(;saveat=[.2,.1]),
                   (;tspan=(1,0),saveat=[.2,.5]),(;saveat=[NaN]))
        @test_throws ArgumentError adaptive_integrate_field((x,t)->(calls[]+=1),x;kwargs...)
    end
    @test calls[] == 0
    @test_throws ArgumentError adaptive_integrate_field(f,Float32[1 1];tspan=(1.,1+eps()))
    @test_throws ArgumentError adaptive_integrate_field(f,zeros(3,0))
    @test_throws ArgumentError adaptive_integrate_field(f,[1 Inf])
    @test_throws DimensionMismatch adaptive_integrate_field((y,t)->zeros(2,1),x)
    @test_throws DimensionMismatch adaptive_integrate_field((y,t)->t[1]==0 ? y : zeros(2,1),x)
    function failure(field,x;kwargs...)
        try
            adaptive_integrate_field(field,x;kwargs...)
            error("unexpected success")
        catch e
            @test e isa FlowIntegrationError
            @test occursin("Flow integration stopped",sprint(showerror,e))
            return e
        end
    end
    denied = failure(f,x;initial_step=1.,atol=1e-13,rtol=0,max_steps=1)
    @test denied.reason == :budget && denied.time == 0
    @test denied.accepted == 0 && denied.rejected == 1 && denied.evaluations == 7
    limit = failure((x,t)->zero(x),x;initial_step=.5,max_step=.25,max_steps=2)
    @test limit.reason == :budget && limit.time == .5 && limit.accepted == 2
    @test failure(f,x;tspan=(1e15,1e15+1),initial_step=.001).reason == :stalled
    @test failure((x,t)->x.*NaN,x).reason == :nonfinite
    @test failure((out,x,t)->(out[1]=0),x;inplace=true).reason == :nonfinite
    # An overlong explicit trial briefly leaves the field's finite domain.
    result = adaptive_integrate_field((y,t)->ifelse.(y .< 0,NaN,-20 .* y),x;
                                     initial_step=1.,rtol=1e-6,atol=1e-12)
    @test result.rejected > 0 && result.evaluations < 1+6*(result.accepted+result.rejected)
    @test result.state ≈ exp(-20)*x atol=1e-12
    @test x == ones(1,2)
end

@testset "Component tolerances and mixed-scale flow" begin
    # The principal formula integrates t^4 exactly in a single unit step.
    # The embedded quadrature's signed defect is 71/270000. Activate each
    # component separately so neither a transpose nor averaging can hide.
    x = [1. -2.; -3. 4.]
    ab = [1e-2, 2e-3]
    rel = [1e-4 1e-3]
    for col in 1:2, row in 1:2
        amplitude = zeros(2,2)
        amplitude[row,col] = 2.
        result = adaptive_integrate_field((y,t) -> amplitude .* t.^4, x;
            atol=ab, rtol=rel, initial_step=1., max_steps=1)
        goal = x .+ amplitude ./ 5
        magnitude = max(abs(x[row,col]), abs(goal[row,col]))
        ratio = (2 * 71 / 270000) / (ab[row] + rel[col]*magnitude)
        @test result.state ≈ goal
        @test result.evaluations == 7 && result.accepted == 1
        @test result.max_error_ratio ≈ ratio rtol=1e-12
    end

    # One small, rapidly growing feature is hidden by a single absolute
    # tolerance. Compare every saved state to the exact exponential.
    initial = [1e-12 -2e-12 3e-12; 1. -2. 3.]
    field(y,t) = [9.,0.] .* y
    atol, rtol = [1e-23,1e-7], [1e-9 1e-7 1e-6]
    grid = range(0.,1.; length=21)
    opts = (;initial_step=1., saveat=grid)
    loose = adaptive_integrate_field(field,initial;opts...,atol=1e-7,rtol)
    @test abs(loose.state[1,1] / (initial[1,1]*exp(9)) - 1) > .5
    r = @inferred adaptive_integrate_field(field,initial;opts...,atol,rtol)
    @test r.rejected > 0 && 0 < r.max_error_ratio <= 1
    @test r.evaluations == 1 + 6*(r.accepted+r.rejected)
    for (i,t) in enumerate(grid)
        @test r.saved[1,:,i] ≈ exp(9t) .* initial[1,:] rtol=3e-9
        @test r.saved[2,:,i] == initial[2,:]
    end
    inplace(out,y,t) = (out .= [9.,0.] .* y)
    @test r == adaptive_integrate_field(inplace,initial;opts...,inplace=true,
        atol=reshape(atol,:,1),rtol=repeat(rtol,2,1))
    @test r == adaptive_integrate_field(field,initial;opts...,
        atol=repeat(atol,1,3),rtol=view(rtol,:,:))
    back = adaptive_integrate_field(field,r.state;atol,rtol,tspan=(1,0))
    @test back.state[1,:] ≈ initial[1,:] rtol=6e-9

    # A uniform array gives exactly the original scalar step sequence.
    for T in (Float32, Float64)
        y0 = T.(x)
        scalar = adaptive_integrate_field(field,y0;opts...)
        @test scalar == adaptive_integrate_field(field,y0;opts...,atol=fill(1e-7,2))
        @test scalar == adaptive_integrate_field(field,y0;opts...,rtol=fill(1e-5,1,2))
        @test scalar == adaptive_integrate_field(field,y0;opts...,
            atol=fill(1e-7,2,2),rtol=fill(1e-5,2,2))
    end
end

@testset "Tolerance validation precedes field evaluation" begin
    calls = Ref(0)
    increment(y,t) = (calls[] += 1; y)
    x = ones(Float32,2,3)
    for atol in (ones(3),ones(1,2),ones(2,4),ones(0,3),zeros(2,0))
        @test_throws DimensionMismatch adaptive_integrate_field(increment,x;atol)
    end
    for kwargs in ((;atol=[NaN, 1.]), (;rtol=[1. Inf 0.]), (;atol=[1. -1e-100 0.]),
                   (;atol=[1.,1e100]), (;rtol=[0.,1e-100],atol=[1.,0.]),
                   (;rtol=[1. 0. 1.],atol=[0.,1.]), (;atol=0,rtol=[1 1 1;1 0 1]))
        @test_throws ArgumentError adaptive_integrate_field(increment,x;kwargs...)
    end
    @test calls[] == 0
end

@testset "Streaming dense output uses one isolated matrix" begin
    for T in (Float32, Float64), tspan in ((0,1), (1,0))
        x = T[1 2 3; -1 -2 -3]
        grid = T[0,0,.125,.3,.3,.6,.75,1,1]
        first(tspan) == 1 && reverse!(grid)
        opts = (;tspan,saveat=grid,initial_step=1.,inplace=true,
                atol=T[1e-7,1e-8],rtol=T[1e-6 1e-6 1e-6])
        field!(out,y,t) = copyto!(out,y)
        full = adaptive_integrate_field(field!,x;opts...)
        @test full.rejected > 0
        received = similar(full.saved)
        times = T[]
        buffers = Matrix{T}[]
        function consume(i,t,sample)
            push!(times,t)
            push!(buffers,sample)
            received[:,:,i] .= sample
            fill!(sample,T(NaN))  # Must never overwrite a stage or endpoint.
        end
        result = @inferred adaptive_integrate_field(field!,x;opts...,on_sample=consume)
        @test times == result.times == grid
        @test all(b -> b === first(buffers), buffers)
        @test received == full.saved
        @test result == merge(full,(;saved=Array{T}(undef,2,3,0)))
        @test x == T[1 2 3; -1 -2 -3]
    end
end

@testset "Streaming edge cases and partial delivery" begin
    x = ones(1,1)
    seen = Tuple{Int,Float64,Float64}[]
    record(i,t,s) = push!(seen,(i,t,only(s)))
    field(y,t) = y
    no_samples = adaptive_integrate_field(field,x;on_sample=record)
    @test isempty(seen) && isempty(no_samples.saved)
    @test_throws ArgumentError adaptive_integrate_field(field,x;on_sample=identity,saveat=[0])
    @test_throws ArgumentError adaptive_integrate_field(field,x;on_sample=record,saveat=[0,2])
    @test isempty(seen)
    flat = adaptive_integrate_field(field,x;on_sample=record,tspan=(2,2),saveat=[2,2])
    @test flat.evaluations == 0 && isempty(flat.saved)
    @test seen == [(1,2.,1.),(2,2.,1.)]
    empty!(seen)
    @test_throws FlowIntegrationError adaptive_integrate_field(field,x;
        on_sample=record, saveat=[0,.5,1], initial_step=1., rtol=1e-9, max_steps=1)
    @test seen == [(1,0.,1.)]  # A rejected trial cannot emit samples.
    empty!(seen)
    function abort(i,t,s)
        record(i,t,s)
        i == 2 && throw(InterruptException())
    end
    @test_throws InterruptException adaptive_integrate_field(field,x;
        on_sample=abort,saveat=[0,.1,.2,1])
    @test first.(seen) == [1,2]
end

@testset "Forced boundaries resolve a compact pulse between stages" begin
    c, w = 3/8, 1/4096
    pulse(y,t) = max.(0., 1 .- abs.(t .- c) ./ w) ./ w
    grid = [0., c-w, c-w/2, c, c, c+w/2, c+w, 1.]
    knots = [c-w, c, c+w]
    truth = [0., 0., 1/8, 1/2, 1/2, 7/8, 1., 1.]
    x = zeros(1,1)
    opts = (; initial_step=1., rtol=1e-9, atol=1e-11)
    # Sampling the interpolant alone cannot recover an unsampled forcing.
    missed = adaptive_integrate_field(pulse,x;opts...,saveat=grid)
    @test iszero(only(missed.state)) && missed.evaluations == 7
    r = @inferred adaptive_integrate_field(pulse,x;opts...,saveat=grid,tstops=knots)
    @test vec(r.saved) ≈ truth atol=1e-10
    @test r.time == 1 && r.state == r.saved[:,:,end]
    @test r.evaluations == 1 + 6*(r.accepted + r.rejected)
    @test r.evaluations < 100
    @test r == adaptive_integrate_field(pulse,x;opts...,saveat=grid,
                                       tstops=[0.,0.,c-w,c,c,c+w,1.,1.])
    values = Float64[]
    callback(i,t,s) = push!(values,only(s))
    back = adaptive_integrate_field(pulse,r.state;opts...,tspan=(1,0),
        tstops=Iterators.reverse(knots),saveat=reverse(grid),on_sample=callback)
    @test values ≈ reverse(truth) atol=1e-10
    @test back.times == reverse(grid) && isempty(back.saved)
    @test abs(only(back.state)) < 1e-10
end

@testset "Forced steps respect the global budget and do not add samples" begin
    for T in (Float32,Float64), tspan in ((0,1),(1,0))
        x = zeros(T,1,2)
        times = T[]
        function velocity!(out,y,t)
            push!(times,first(t))
            fill!(out,one(T))
        end
        knots = T[.25,.5,.75]
        first(tspan) == 1 && reverse!(knots)
        r = adaptive_integrate_field(velocity!,x;tspan,tstops=knots,initial_step=1,
                                     max_steps=4,inplace=true,saveat=[.5])
        @test r.times == T[.5] && size(r.saved) == (1,2,1)
        @test r.accepted == 4 && r.rejected == 0
        @test times[7:6:end] == [knots; last(tspan)]
        @test r.evaluations == length(times) == 25
        @test all(==(last(tspan)-first(tspan)), r.state)
        e = try
            adaptive_integrate_field(velocity!,x;tspan,tstops=knots,initial_step=1,
                                     max_steps=3,inplace=true)
        catch err
            err
        end
        @test e isa FlowIntegrationError && e.reason == :budget &&
              e.time == last(knots) && e.accepted == 3 && e.evaluations == 19
    end
    f(y,t) = 5 .* y
    r = adaptive_integrate_field(f,ones(1,1);tstops=(.4,.65),saveat=[.4,.65],
                                 rtol=1e-10,atol=1e-12,initial_step=1.)
    @test r.rejected > 0 && r.evaluations == 1+6*(r.accepted+r.rejected)
    @test vec(r.saved) ≈ exp.(5 .* r.times) rtol=1e-8
    @test only(r.state) ≈ exp(5) rtol=1e-8
end

@testset "Reject invalid step boundaries before field or callback evaluation" begin
    fail(args...) = error("unexpected evaluation")
    x = ones(Float32,1,1)
    for marks in ([-.1], [1.1], [.8,.7], [NaN], [Inf], [false], ["t"],
                  [.5,.5+eps()], [1-eps()], [1e-100])
        @test_throws ArgumentError adaptive_integrate_field(fail,x;tstops=marks,
                                                           saveat=[0],on_sample=fail)
    end
    @test_throws ArgumentError adaptive_integrate_field(fail,x;tspan=(1,0),tstops=[.2,.8])
    flat = adaptive_integrate_field(fail,x;tspan=(2,2),tstops=(2,2))
    @test flat.evaluations == 0 && flat.time == 2
end

@testset "Piecewise fields use both sides of the same boundary" begin
    for T in (Float32, Float64), backward in (false, true)
        edges = T[0, .25, .625, 1]
        speeds = T[2, -1, 3]
        integral(t) = 2min(t,T(.25)) - clamp(t-T(.25),zero(T),T(.375)) +
                      3max(t-T(.625),zero(T))
        grid = T[0, .125, .25, .25, .5, .625, .75, 1]
        if backward
            reverse!(grid)
            reverse!(edges)
        end
        seen = Tuple{T,Int}[]
        function velocity!(out, x, t, segment)
            push!(seen, (first(t), segment))
            fill!(out, speeds[segment])
        end
        # Repeated boundaries and endpoints do not consume segment indices.
        opts = (;tspan=(first(edges),last(edges)), tstops=repeat(edges;inner=2),
                piecewise=true, inplace=true, initial_step=1, saveat=grid)
        initial = fill(integral(first(grid)),1,2)
        r = @inferred adaptive_integrate_field(velocity!,initial; opts...,max_steps=3)
        @test r.accepted == 3 && r.rejected == 0 && r.max_error_ratio == 0
        @test r.evaluations == length(seen) == 21
        @test last.(seen) == repeat(backward ? [3,2,1] : [1,2,3];inner=7)
        @test first.(seen[1:7:end]) == edges[1:3]
        @test first.(seen[6:7:end]) == first.(seen[7:7:end]) == edges[2:4]
        @test r.saved[1,1,:] == r.saved[1,2,:] == integral.(grid)
        @test r.state == r.saved[:,:,end]
        @test all(==(integral(first(grid))),initial)

        # A global budget of two steps stops before the next segment's
        # first derivative. Only the accepted prefix has been emitted.
        emitted = T[]
        capture(i,t,x) = push!(emitted, t)
        empty!(seen)
        err = try
            adaptive_integrate_field(velocity!,initial; opts...,max_steps=2,on_sample=capture)
        catch ex
            ex
        end
        @test err isa FlowIntegrationError && err.reason == :budget && err.time == edges[3]
        @test err.accepted == 2 && err.rejected == 0 && err.evaluations == length(seen) == 14
        @test emitted == filter(t -> backward ? t >= edges[3] : t <= edges[3], grid)
    end
end

@testset "Piecewise rejection, dense output and segment restart" begin
    x = [1. -2.; 0.5 3.]
    rate(j) = j == 1 ? 3.0 : -5.0
    field(y,t,j) = rate(j) .* y
    truth(t) = x .* exp(3min(t,.5) - 5max(t-.5,0.))
    opts = (;rtol=[1e-9 1e-10], atol=[1e-12,1e-11], max_step=.2)
    grid = 0.:.025:1.
    r = adaptive_integrate_field(field,x; opts...,piecewise=true,tstops=(.5,),saveat=grid)
    @test r.rejected > 0 && r.max_error_ratio <= 1
    @test r.evaluations == 2 + 6*(r.accepted+r.rejected)
    @test all(isapprox(r.saved[:,:,i],truth(t);rtol=2e-9) for (i,t) in enumerate(grid))
    # With default initial steps the same field should produce the same
    # trajectory and evaluation counts as two independent smooth solves.
    a = adaptive_integrate_field((y,t)->field(y,t,1),x; opts...,tspan=(0,.5))
    b = adaptive_integrate_field((y,t)->field(y,t,2),a.state; opts...,tspan=(.5,1))
    @test r.state == b.state && r.evaluations == a.evaluations + b.evaluations
    @test r.accepted == a.accepted+b.accepted && r.rejected == a.rejected+b.rejected
    samples = Matrix{Float64}[]
    back = adaptive_integrate_field(field,r.state; opts...,piecewise=true,tstops=(.5,),
        tspan=(1,0),saveat=reverse(grid),on_sample=(i,t,s)->push!(samples,copy(s)))
    @test isempty(back.saved) && length(samples) == length(grid)
    @test all(isapprox(s,truth(t);rtol=3e-9) for (s,t) in zip(samples,reverse(grid)))

    err = try
        adaptive_integrate_field((y,t,j)->j==1 ? zero(y) : fill(Inf,size(y)),x;
                                 piecewise=true,tstops=[.5],initial_step=1.)
    catch ex
        ex
    end
    @test err isa FlowIntegrationError && err.reason == :nonfinite && err.time == .5
    @test err.evaluations == 8 && err.accepted == 1 && err.rejected == 0
    @test_throws ArgumentError adaptive_integrate_field((y,t)->y,x;piecewise=true,
        saveat=[0],on_sample=(args...)->error("callback before validation"))
end

@testset "Piecewise automatic starts at adjacent times" begin
    for T in (Float32, Float64), backward in (false, true)
        mid = T(.5)
        lo, hi = prevfloat(mid), nextfloat(mid)
        edges = backward ? [hi,mid,lo] : [lo,mid,hi]
        x = zeros(T,1,1)
        speed(y,t,j) = fill(T(j),size(y))
        opts = (;tspan=(first(edges),last(edges)),tstops=(mid,),piecewise=true)
        r = adaptive_integrate_field(speed,x;opts...,saveat=edges)
        @test r.accepted == 2 && r.rejected == 0 && r.evaluations == 14
        @test only(r.state) == (backward ? -1 : 1)*((mid-lo)+2*(hi-mid))
        # A one-ulp interior segment can also follow a long smooth solve.
        inner = adaptive_integrate_field(speed,x;piecewise=true,
            tspan=backward ? (1,0) : (0,1), tstops=backward ? (hi,mid) : (mid,hi))
        @test inner.time == (backward ? 0 : 1)
        @test inner.evaluations == 3+6*inner.accepted && inner.rejected == 0

        # Neither an explicit step/cap nor a rejected step may be enlarged.
        tiny = (mid-lo)/4
        for control in ((;initial_step=tiny),(;max_step=tiny))
            err = try
                adaptive_integrate_field(speed,x;opts...,control...)
            catch ex
                ex
            end
            @test err isa FlowIntegrationError && err.reason == :stalled && err.time == first(edges)
        end
        err = try
            adaptive_integrate_field((y,t,j)->T.(t .!= first(edges)),x;opts...,rtol=0,atol=eps(T)^2)
        catch ex
            ex
        end
        @test err isa FlowIntegrationError && err.reason == :stalled && err.rejected == 1
    end
end
