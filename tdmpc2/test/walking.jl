using Test, TDMPC2, LinearAlgebra
BLAS.set_num_threads(1)
@testset "Walker model-based launch" begin
    path = joinpath(TDMPC2.ASSETS,"walker-run-1.pt")
    if isfile(path) && isfile(TDMPC2.LIB)
        model = load_model(Symbol("walker-run"))
        @test_throws ArgumentError WalkController(;model,candidates=0)
        w = World(ControlTask("walker-walk");seed=102)
        proxy = World(ControlTask("walker-walk");seed=105)
        try
            x = observe(w)
            TDMPC2.walk_state!(proxy,x)
            @test observe(proxy)≈x atol=1e-12
            c = WalkController(;model,candidates=1)
            action = walk_action!(c,x)
            @test length(action)==6 && all(a->-1<=a<=1,action)
            @test c.proposals==1
            @test observe(w)==x && w.steps==0
            @test action==vec(prior(model,c.task,encode(model,c.task,x)))
            u,r = step!(w,action)
            v,s = step!(proxy,action)
            @test u≈v atol=1e-11
            @test r≈s atol=1e-11
            b = walk_action!(c,u)
            @test b==vec(prior(model,c.task,encode(model,c.task,u)))
            @test c.proposals==1
        finally
            close(w)
            close(proxy)
        end
        ep = walk_rollout(;model,seed=102,steps=4,candidates=1)
        @test ep.mode=="launch" && ep.task=="walker-walk"
        @test ep.config.proposals==1
        @test length(ep.poses)==length(ep.observations)==5
        @test ep.score==sum(ep.rewards)
        @test_throws ArgumentError walk_rollout(;model,steps=501)
    else
        @test_skip isfile(path) && isfile(TDMPC2.LIB)
    end
end

@testset "Walker receding-horizon feedback" begin
    path = joinpath(TDMPC2.ASSETS,"walker-walk-1.pt")
    if isfile(path) && isfile(TDMPC2.LIB)
        model = load_model(Symbol("walker-walk"))
        @test_throws ArgumentError TDMPC2.WalkPlanner(;model,candidates=0)
        w = World(ControlTask("walker-walk");seed=102)
        p = TDMPC2.WalkPlanner(;model,candidates=1,launch_candidates=1)
        try
            x = observe(w)
            for k in 1:31
                a = walk_action!(p,x)
                @test a==vec(prior(model,p.task,encode(model,p.task,x)))
                @test w.steps==k-1
                x,_ = step!(w,a)
            end
            @test p.replans==2
            @test 50<=p.simulated<=76
        finally
            close(w)
            close(p)
        end
        @test_throws ArgumentError walk_action!(p,zeros(24))
        ep = TDMPC2.walk_mpc_rollout(;model,seed=102,steps=3,launch_candidates=1)
        @test ep.mode=="walk_mpc" && ep.config.replans==1
        @test ep.config.simulated==48
        @test ep.score==sum(ep.rewards)
    else
        @test_skip isfile(path) && isfile(TDMPC2.LIB)
    end
end
