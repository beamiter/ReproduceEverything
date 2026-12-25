# Optional acceptance test. Replay the actual 30th update on G1, never the
# validation winner. Run from motion/ with trusted checkpoints only.
# julia -O0 --project=. test/nablaengine/learning.jl G1.xml CLIPS RUNS OUT
module NablaLearningTests

using Test, MotionControl, JSON3
include("../../scripts/nabla_drift.jl")
include("../../scripts/nabla_references.jl")

function check(xml,clips,runs,out)
    ispath(out) && error("choose a fresh output directory")
    names = ("left","right","both","left_slow","right_slow","both_slow")
    files = [joinpath(clips,name*".npz") for name in names]
    seeds = sort(filter(x->occursin(r"^seed[1-9][0-9]*$",x),readdir(runs)))
    "seed1" in seeds || error("include seed1 and the matched legacy run")
    env = NablaEngine.Env(NablaEngine.load_g1(xml;dt=1f0/60))
    for (file,steps,arms) in zip(files,(45,105,75,120,150,180),
                                 Iterators.cycle((("left",),("right",),("left","right"))))
        @test SuperMimic.load_motion(file,env) == NablaReferences.reference(env,steps,arms)
    end
    function run(name)
        folder = joinpath(runs,name,"nablamimic")
        report = JSON3.read(read(joinpath(folder,"report.json"),String))
        initial, final = joinpath(folder,"initial.jls"), joinpath(folder,"policy.jls")
        data = NablaDrift.main([xml,joinpath(out,name*".json"),initial,final,files...])
        a,b = data.closed_loop.initial, data.closed_loop.final
        @test report.name == "nablamimic" && report.controller == "g1_balance" && report.engine == "native"
        @test report.fps == 60 && report.updates == length(report.history) == 30
        @test report.world_updates == 0 && report.reload_matches
        @test report.nabla_update.objective == (name == "legacy" ? "bootstrap" : "window")
        @test report.nabla_update.seed == (name == "legacy" ? 1 : parse(Int,name[5:end]))
        @test report.selection.source == "validation" && report.selection.clips == ["both.npz"]
        @test !data.policy.same_parameters && data.reference.drift.rms_rad > 0
        @test data.reference.steps == 675
        @test a.completed == 6
        for (replay,training,validation,i) in ((a,report.before,first(report.selection.candidates),0),
                                             (b,report.evaluations,last(report.selection.candidates),30))
            @test validation.iteration == i
            for (trial,saved) in zip(replay.evaluations[1:3],(training[1],training[2],only(validation.evaluations)))
                @test (trial.steps,trial.requested,trial.failed) == (saved.steps,saved.requested,saved.failed)
                @test trial.normalized_return == Float32(saved.normalized_return)
            end
        end
        return data
    end
    legacy = run("legacy")
    for name in seeds
        fixed = run(name)
        @test fixed.closed_loop.final.completed == 6
        @test fixed.closed_loop.final.mean_return >= 0.98
        @test fixed.closed_loop.mean_return_delta >= -0.01
        if name == "seed1"
            @test fixed.initial_sha256 == legacy.initial_sha256
            @test fixed.closed_loop.initial == legacy.closed_loop.initial
            @test fixed.closed_loop.final.mean_return > legacy.closed_loop.final.mean_return + 0.05
        end
    end
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    @testset "NablaMimic 30-update native closed-loop regression" begin
        check(ARGS...)
    end
end
end
