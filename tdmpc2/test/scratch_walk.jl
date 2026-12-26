using Random

@testset "ScratchWalk actor and checkpoint" begin
    sw = ScratchWalk
    p = sw.Net(Xoshiro(17),3)
    o = randn(Xoshiro(21),24)
    mirrored = o[[1:2;9:14;3:8;15:18;22:24;19:21]]
    t = 2
    a = sw.action(p,o,t)
    @test all(x->-1<=x<=1,a)
    @test sw.action(p,o,t+sw.PERIOD) ≈ a atol=1e-6
    @test sw.action(p,mirrored,t+sw.PERIOD÷2) ≈ a[[4:6;1:3]] atol=1e-6
    @test sw.shape(mirrored,t+sw.PERIOD÷2,1.) ≈ sw.shape(o,t,1.)
    @test_throws ArgumentError sw.action(p,o,500)
    @test_throws ArgumentError sw.action(p,o[1:23],0)
    @test_throws ArgumentError sw.action(p,fill(NaN,24),0)
    mktempdir() do dir
        path = joinpath(dir,"actor.bin")
        sw.save_policy(path,sw.Policy(p))
        data = read(path)
        @test sw.policy_bytes(sw.load_policy(path)) == data == sw.policy_bytes(sw.Policy(p))
        @test sw.action(sw.load_policy(path).gait,o,t) == a
        data[16] ⊻= 0x01
        write(path,data)
        @test_throws ErrorException sw.load_policy(path)
        write(path,data[1:end-1])
        @test_throws ErrorException sw.load_policy(path)
    end
    p.b[3][1] = Inf32
    @test_throws ArgumentError sw.policy_bytes(sw.Policy(p))
end

@testset "ScratchWalk PPO gradients and return boundaries" begin
    # Environment 1 resets between actions and bootstraps at the buffer edge.
    # Environment 2 propagates GAE through both actions and ends at the edge.
    values = Float32[0.2 0.4 2; 0.6 0.8 99]
    adv,target = ScratchWalk.advantages(Float32[1 2;3 4],Bool[1 0;0 1],values)
    returns = [1,3+0.98*(0.8+0.95*(4-0.8)),2+0.98*2,4]
    @test target ≈ returns atol=1e-6
    centered = returns .- vec(values[:,1:2])
    centered .-= sum(centered)/4
    @test vec(adv) ≈ centered ./ sqrt(sum(abs2,centered)/4+1e-8) atol=1e-6

    # Both signs of the advantage, both sides of the clip, shuffled transitions.
    ids = [3,2,4,1]
    A = Float32[1,-1,-0.5,0.25]
    sigma = 0.5f0
    mu = zeros(Float32,6,4)
    z = repeat(Float32[0.20 0.21 0.22 0.19],6,1)
    means = repeat(Float32[0.08 -0.08 0.08 -0.08],6,1)[:,ids]
    g = copy(means)
    ScratchWalk.policy_gradient!(g,z,mu,ids,sigma,A)
    @test all(iszero,g[:,[2,4]])
    function loss(y)
        total = 0.
        for (j,id) in enumerate(ids)
            ratio = exp((sum(abs2,mu[:,id]-z[:,id])-sum(abs2,y[:,j]-z[:,id]))/(2sigma^2))
            total -= min(ratio*A[id],clamp(ratio,0.8,1.2)*A[id])
        end
        total/length(ids)
    end
    fd = map(eachindex(means)) do i
        δ = zeros(size(means))
        δ[i] = 1e-5
        (loss(means+δ)-loss(means-δ))/2e-5
    end
    @test vec(g) ≈ fd rtol=1e-5
    @test_throws ArgumentError ScratchWalk.train(envs=2,horizon=4,minibatch=3)
end

@testset "ScratchWalk fresh training and causal action replay" begin
    if mj
        sw = ScratchWalk
        cfg = (;seed=73,iterations=2,envs=2,horizon=4,minibatch=4)
        counts = Int[]
        p = sw.train(;cfg...,callback=(_,s)->push!(counts,s.decisions))
        @test counts == [0,8,16]
        @test sw.policy_bytes(sw.Policy(p)) != sw.policy_bytes(sw.Policy(sw.Net(Xoshiro(cfg.seed),3)))
        @test sw.policy_bytes(sw.Policy(p)) == sw.policy_bytes(sw.Policy(sw.train(;cfg...)))
        policy = mktempdir() do dir
            path = joinpath(dir,"combined.walk")
            rise = sw.Rise.train(generations=1,population=2)
            sw.save_policy(path,sw.Policy(p,rise))
            saved = sw.load_policy(path)
            @test saved.rise.params == rise.params
            saved
        end
        ep = sw.rollout(policy;seed=901)
        @test ep.steps == ep.config.policy_calls == ep.config.env_steps == 500
        @test ep.config.preview_steps == 0 && !ep.config.official_weights
        @test ep.config.policy_sha256 == bytes2hex(TDMPC2.SHA.sha256(sw.policy_bytes(policy)))
        w = World(ControlTask("walker-walk");seed=ep.seed)
        try
            matched = observe(w) == ep.observations[1]
            state = sw.State()
            for i in 1:500
                a = sw.action!(state,policy,ep.observations[i],i-1)
                o,r = step!(w,a)
                matched &= a == ep.actions[i] && o == ep.observations[i+1] && r == ep.rewards[i]
            end
            @test matched && w.steps == 500
        finally
            close(w)
        end
    else
        @test_skip mj
    end
end

@testset "ScratchWalk get-up latch and gait clock" begin
    r = ScratchWalk.Rise
    rows = ntuple(k -> repeat([2.,-2.,k/8],r.SIZES[k]÷3),4)
    p = r.Policy(rows)
    @test_throws DimensionMismatch r.Policy(ntuple(_ -> zeros(3),4))
    @test_throws ArgumentError r.Policy(map(v -> fill(NaN,length(v)),rows))
    for k in 1:4, delayed in (false,true)
        q = (-1.571,2.248,-0.08,0.981)[k]
        x = [repeat([cos(q),sin(q)],7); 1.0; zeros(9)]
        x[24] = delayed ? 0.01 : 0.0
        start = delayed ? (49,44,52,52)[k] : 28
        first_gait = start + (14,20,8,8)[k]
        phase = (1,3,5,1)[k]
        s, calls = r.State(), Int[]
        gait = (_,j) -> (push!(calls,j); zeros(6))
        actions = map(0:first_gait+1) do t
            # A different posture after launch must not reselect the option.
            o = t<=start ? x : [1.;zeros(23)]
            r.action!(s,p,o,t,gait)
        end
        @test (s.pose,s.start) == (k,start)
        @test all(==(r.tuck()),actions[1:start])
        @test actions[start+1] == actions[start+2] == repeat([1.,-1.,k/8],2)
        @test calls == [phase,phase+1]
        @test actions[first_gait+1] == zeros(6)
        @test r.action!(s,p,x,0,gait) == r.tuck() && s.pose==0
    end
end

@testset "ScratchWalk CMA-ES and rise training budget" begin
    r = ScratchWalk.Rise
    @test_throws ArgumentError r.train(generations=0)
    @test_throws ArgumentError r.train(population=1)
    seen = Vector{Float64}[]
    best = r.optimize(4,3,6,r.Xoshiro(123)) do v
        push!(seen,v)
        -sum(abs2,v)
    end
    @test length(seen) == 18
    @test best == argmin(v -> sum(abs2,v),seen)
    if mj
        p = r.train(generations=2,population=4)
        @test p.params == r.train(generations=2,population=4).params
        @test all(v -> any(!iszero,v),p.params)
        w = World(ControlTask("walker-walk");seed=1000)
        try
            counts = map(1:4) do k
                @test isfinite(r.fitness(w,r.TRAIN_SEEDS[k],p.params[k]))
                w.steps
            end
            @test counts == [53,57,49,49]
            @test sum(counts)*45*18 == 168480
        finally
            close(w)
        end
    else
        @test_skip mj
    end
end

# Keep the measured loop inside a specialized method, excluding the construction
# of the controller and the caller-owned action buffer.
function replay_controller!(out,controller,observations)
    for (i,o) in enumerate(observations)
        ScratchWalk.action!(out,controller,o,i-1)
    end
end

@testset "Buffered scratch inference on published policies" begin
    sw = ScratchWalk
    root = joinpath(@__DIR__,"..","results","scratch")
    policy = sw.load_policy(joinpath(root,"trained.walk"))
    rise = sw.Rise.Policy(JSON3.read(read(joinpath(root,"td","rise.json"))))
    model = load_policy(joinpath(root,"td","gait.tdm"))
    task = ControlTask("walker-walk")
    @test_throws ArgumentError sw.Controller(rise,Learner(ControlTask("walker-stand")).model)
    reference = function (o,t)
        x = sw.gait_input!(zeros(Float32,24),o,t)
        sw.control(o,prior(model,task,encode(model,task,x)),t)
    end
    rng = Xoshiro(713)
    observations = [randn(rng,24) for _ in 1:500]
    original = deepcopy(observations)
    out = zeros(6)
    for controller in (sw.Controller(policy),sw.Controller(rise,model))
        o = first(observations)
        @test_throws DimensionMismatch sw.action!(zeros(5),controller,o,0)
        @test_throws ArgumentError sw.action!(view(o,1:6),controller,o,0)
        @test_throws ArgumentError sw.action!(out,controller,o[1:23],0)
        @test_throws ArgumentError sw.action!(out,controller,fill(Inf,24),0)
        @test_throws ArgumentError sw.action!(out,controller,o,500)
        # Reuse after an episode and force every posture, including the two
        # options with a PD settling interval between launch and gait.
        for angle in (-1.571,2.248,-0.08,0.981)
            for i in 1:53
                observations[i][1:2] .= (cos(angle),sin(angle))
            end
            state = sw.State()
            matched = true
            for (i,obs) in enumerate(observations)
                expected = if controller.buffer isa sw.PPOBuffer
                    sw.action!(state,policy,obs,i-1)
                else
                    sw.Rise.action!(state,rise,obs,i-1,reference)
                end
                matched &= sw.action!(out,controller,obs,i-1) === out && isequal(out,expected)
            end
            @test matched
        end
        observations = deepcopy(original)
        replay_controller!(out,controller,observations)
        # Julia 1.12 -O1 may allocate temporary scalar references in BLAS.
        bytes = @allocated replay_controller!(out,controller,observations)
        @test bytes <= 500*1024
        @test observations == original
    end
end
