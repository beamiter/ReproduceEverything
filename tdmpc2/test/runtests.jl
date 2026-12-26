using Test, TDMPC2, LinearAlgebra, JSON3
BLAS.set_num_threads(1)
const full = get(ENV,"TDMPC_REQUIRE_FULL","0")=="1"
const fixtures = JSON3.read(read(joinpath(@__DIR__,"reference.json")))
const offline_tests = get(ENV,"REPRODUCE_OFFLINE","0") == "1"
const mj = !offline_tests && isfile(TDMPC2.LIB)
const official = TDMPC2.SHA_MODEL
const available = [k for k in keys(official) if !offline_tests && isfile(joinpath(TDMPC2.ASSETS,TDMPC2.modelname(k)))]

@testset "Task metadata and offline math" begin
    @test length(TASKS)==length(unique(TASKS))==12
    @test length(fixtures)==36
    @test [ControlTask(k).act for k in TASKS]==[6,6,6,6,2,2,1,1,1,1,1,1]
    @test [ControlTask(k).obs for k in TASKS]==[24,24,24,17,6,6,6,3,5,5,5,5]
    @test_throws ArgumentError ControlTask("walker-fly")
    @test_throws ArgumentError load_model(:mt5)
    @test_throws ErrorException load_model(:mt30;file=@__FILE__)
    @test_throws ArgumentError Planner(ControlTask(TASKS[1]),PlanConfig(samples=4))
    @test_throws ArgumentError Planner(ControlTask(TASKS[1]),PlanConfig(min_std=3))
    @test_throws ArgumentError TDMPC2.LegacyRNG(-1)
    @test TDMPC2.uniform!(TDMPC2.LegacyRNG(1))==0.417022004702574
    @test TDMPC2.gaussian!(TDMPC2.LegacyRNG(1))≈1.6243453636632417
    x = repeat(reshape(Float32.(-15:16),16,2),1,2)
    @test TDMPC2.mish.(x)≈x.*tanh.(log1p.(exp.(x))) atol=3e-6
    @test_throws DimensionMismatch TDMPC2.simnorm!(zeros(Float32,7,1))
    @test all(v->abs(v-1)<1e-6,sum(reshape(TDMPC2.simnorm!(x),8,:);dims=1))
    logits = fill(-Inf32,101,3)
    logits[46,1] = logits[51,2] = logits[56,3] = 0
    @test TDMPC2.decode_logits(logits)≈[-expm1(1),0,expm1(1)] atol=2e-6
    if full
        @test length(available)==14
        @test mj
    end
end

@testset "Control Suite" begin
    if mj
        for c in fixtures[1:12]
            t = ControlTask(c.task)
            w = World(t)
            try
                @test isopen(w)
                @test observe(w)≈c.observation atol=1e-11
                @test_throws DimensionMismatch step!(w,zeros(t.act+1))
                @test_throws ArgumentError step!(w,fill(NaN,t.act))
                @test w.steps==0
                a = fill(0.2,t.act)
                firststep = step!(w,a)
                @test 0<=firststep[2]<=2
                @test length(firststep[1])==t.obs
                @test all(isfinite,pose(w))
                @test reset!(w;seed=2)!=c.observation
                @test reset!(w)≈c.observation atol=1e-11
                @test firststep==step!(w,a)
                if t.id==1
                    for _ in 2:500
                        step!(w,a)
                    end
                    @test_throws ArgumentError step!(w,a)
                end
            finally
                close(w)
            end
            @test !isopen(w)
            @test_throws ArgumentError observe(w)
            @test_throws ArgumentError reset!(w)
            @test_throws ArgumentError pose(w)
            @test_throws ArgumentError step!(w,zeros(t.act))
            close(w)
        end
    else
        @info "Run scripts/setup.jl to enable MuJoCo tests"
        @test_skip mj
    end
end

@testset "Published PyTorch tensors" begin
    for key in available
        m = load_model(key)
        for c in fixtures
            String(key)==c.model || continue
            t = ControlTask(c.task)
            z = encode(m,t,c.observation)
            @test vec(z)≈c.latent atol=1e-5
            @test maximum(abs.(sum(reshape(z,8,:);dims=1).-1))<1e-6
            a = prior(m,t,z)
            @test vec(a)≈c.prior atol=5e-4
            @test prior(m,t,z;noise=zeros(Float32,t.act,1))==a
            @test vec(transition(m,t,z,a))≈c.next atol=3e-5
            @test only(predict_reward(m,t,z,a))≈c.reward atol=2e-5
            @test [only(v) for v in qvalues(m,t,z,a)]≈c.q atol=2e-3
            @test_throws DimensionMismatch encode(m,t,zeros(t.obs+1))
            @test_throws ArgumentError encode(m,t,fill(Inf,t.obs))
            @test_throws DimensionMismatch transition(m,t,z,zeros(t.act+1,1))
            if t.id==2
                cfg = PlanConfig(samples=16,elites=4,policy=2,iterations=2)
                p = Planner(t,cfg)
                b = plan!(p,m,c.observation;t0=true)
                @test all(x->-1<=x<=1,b)
                @test b==plan!(Planner(t,cfg),m,c.observation)
                @test any(!iszero,p.previous)
                cfg0 = PlanConfig(samples=4,elites=1,policy=0,iterations=1,horizon=1)
                @test length(plan!(Planner(t,cfg0),m,c.observation))==6
                if mj
                    ep = rollout(m,t;steps=4,config=cfg)
                    @test length(ep.poses)==length(ep.observations)==5
                    @test ep.actions[1]==b
                    @test ep.score==sum(ep.rewards)
                    @test rollout(m,t;steps=4,config=cfg,record=false).score==ep.score
                    @test_throws ArgumentError rollout(m,t;steps=501)
                end
                if key==Symbol("walker-walk")
                    @test_throws ArgumentError encode(m,ControlTask("walker-run"),c.observation)
                end
            end
        end
    end
    if isempty(available)
        @info "Run scripts/setup.jl --single to enable all checkpoint tests"
        @test_skip !isempty(available)
    end
end

include("learning.jl")
include("training.jl")
include("walking.jl")
include("scratch_walk.jl")
