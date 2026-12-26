@testset "G1 simulator, resets and replay" begin
    actor = load_actor(checkpoint())
    clearance = load_clearance(g1_root())
    sim = Simulator()
    try
        x = MN_DANCE[50]
        @test state_row(reset!(sim,x)) ≈ state_row(x)
        clips = [MN_WALK[1:101]]
        c = Curriculum([101];warmup=0)
        run = evaluate(sim,actor,only(clips);clearance,curriculum=c)
        @test run.stats.steps == 100
        @test !run.stats.failed
        @test .8 < run.stats.norm_return <= 1
        @test run.stats.body_rmse < .06
        @test length(run.states) == 101 && length(run.actions) == 100
        @test c.carried[2].frame==51
        plan = ResetPlan(:base,1,51,0,0,56,c.carried[2].state)
        tail = evaluate(sim,actor,only(clips);clearance,curriculum=c,plan)
        @test tail.stats.steps==5
        @test tail.initial_action==run.actions[50]
        @test length(tail.lookahead)==9
        @test state_row(tail.states[1]) ≈ state_row(run.states[51]) atol=1e-6
        mktempdir() do dir
            path = joinpath(dir,"replay.npz")
            save_replay(path,tail)
            a = npzread(path)
            @test size(a["lookahead"]) == (9,76)
            @test size(a["states"]) == (6,76)
            @test a["initial_action"] == run.actions[50]
        end
        m,_ = fit_world([run];hidden=(16,),steps=5)
        result = screen_world!(c,m,actor,clips)
        @test 0 <= only(result.risk) <= 1
    finally
        close(sim)
    end
    @test_throws ErrorException advance!(sim,zeros(29))
    close(sim)
end
