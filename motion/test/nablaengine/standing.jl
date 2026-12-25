# Optional CPU integration test with the mjlab 1.6.2 G1 XML only.
# julia --project=motion motion/test/nablaengine/standing.jl G1.xml
module NativeStandingTests

using Test, MotionControl, Random
include("../../scripts/nabla_references.jl")
include("../../scripts/nabla_recovery.jl")
include("../../scripts/nabla_trace.jl")
include("../../scripts/check_g1_balance.jl")
const SM = SuperMimic
const A = NablaRecovery.NablaAblation

@testset "G1 standing feedback without meshes or external simulators" begin
    xml = only(ARGS)
    @test CheckG1Balance.check(xml).passed
    mktempdir() do dir
        refs = joinpath(dir,"clips")
        NablaReferences.main([xml,refs,"--long-tests"])
        @test_throws "fresh output" NablaReferences.main([xml,refs])
        files = [joinpath(refs,m*".npz") for m in ("left","right","both","left_slow","right_slow","both_slow")]
        env = NablaEngine.Env(NablaEngine.load_g1(xml;dt=1f0/60))
        lib = SM.MotionLibrary([SM.load_motion(f,env) for f in files])
        @test size.(lib.clips,2) == [46,106,76,121,151,181]

        # A zero residual isolates the fixed head, without training a network.
        cfg = SM.TrainingConfig(actor_hidden=(8,),wm_hidden=(8,),critic_hidden=(8,),
            latent_dim=4,goal_frames=3,goal_stride=2,replay_capacity=64)
        base = SM.Trainer(env.task,lib;config=cfg,rng=MersenneTwister(46)).policy
        decoder = last(values(base.parameters.decoder))
        fill!(decoder.weight,0)
        fill!(decoder.bias,0)
        policy = Mimic.Policy(base,Mimic.Residual(env.task.neutral_position,env.task.action_scale),:nablamimic)
        path = Mimic.save_policy(joinpath(dir,"policy.jls"),policy)
        folder = joinpath(dir,"ablation")
        args = [xml,path,folder,files...]
        @test_throws "duplicate reference" A.options([args;files[1]])
        @test_throws ErrorException A.options([args;"--unknown"])
        report = A.main(args)
        @test_throws "fresh output" A.options(args)
        @test !hasproperty(report,:mujoco) && report.native_reload_matches
        @test report.native.plain == report.native.reference
        @test report.native.balanced == report.native.controller
        @test report.native.controller.completed == 6
        @test report.native.controller.mean_return > 0.98
        @test report.native.controller_delta > 0.3
        @test report.native.residual_delta == 0

        balanced = joinpath(folder,"balanced.jls")
        trace = NablaTrace.main([xml,joinpath(dir,"trace.json"),balanced,files[2]])
        @test trace.balance && trace.evaluation_matches && trace.stop.reason == :completed
        @test trace.evaluation.steps == 105
        @test maximum(r.height_error_m for r in trace.trace) < 0.01

        options = [xml,balanced,joinpath(dir,"recovery.json")]
        @test_throws ErrorException NablaRecovery.options([options;"--mujoco";"--mujoco"])
        recovery = NablaRecovery.main(options)
        @test_throws "fresh output" NablaRecovery.options(options)
        @test !hasproperty(recovery,:mujoco) && recovery.evaluation_matches
        plain,assisted = recovery.native
        @test length(plain.trials) == length(assisted.trials) == 13
        @test !first(plain.trials).completed
        @test all(t.recovered for t in assisted.trials if abs(t.speed_m_s) <= 0.1)
        for t in assisted.trials
            @test !t.unstable
            @test t.recovered == (t.completed &&
                all(values(t.tail_peak) .< values(recovery.protocol.limits)))
        end
    end
end
end
