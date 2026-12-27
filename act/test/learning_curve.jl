# Standalone CPU checks. No MuJoCo libraries, saved models, or external checkpoints.
module LearningCurveTests
using Test, LinearAlgebra, BimanualACT
include(joinpath(@__DIR__,"..","scripts","curve_report.jl"))
const LC = LearningCurve
BLAS.set_num_threads(1)

@testset "Offline checkpoint report evidence" begin
    stage = (;epoch=120,updates=840,valid_mae=(raw=0.01,readout=0.0))
    @test isnothing(check_stage(stage,14))
    @test_throws ErrorException check_stage((;stage...,updates=84),14)
    for invalid in (nothing,false,-1,Inf,NaN)
        @test_throws ErrorException check_stage((;stage...,valid_mae=(raw=0,readout=invalid)),14)
    end
    mat = zeros(Float32,38,301)
    mat[38,293:end] .= 4
    mat[19,293:end] .= 0.2
    row = (;steps=300,first_success=292,hold_steps=9,left_hold=false)
    @test curve_trial(row,mat).rewards[292] == 4
    @test_throws ErrorException curve_trial((;row...,hold_steps=8.5),mat)
    @test_throws ErrorException curve_trial((;row...,first_success=293),mat)
    for (i,j,value) in ((38,1,1),(38,300,3),(19,293,0.05))
        bad = copy(mat)
        bad[i,j] = value
        @test_throws ErrorException curve_trial(row,bad)
    end
end

@testset "Compact ACT stage schedule and pairing" begin
    for invalid in (Int[],[0,2],[2,2],[3,1])
        @test_throws ArgumentError LC.check_settings(invalid,0,1)
    end
    @test_throws ArgumentError LC.check_settings([1],-1,1)
    @test_throws ArgumentError LC.check_settings([1],0,0)
    @test_throws ArgumentError LC.check_settings([1],Int(typemax(UInt32)),2)
    @test isnothing(LC.check_settings([1],Int(typemax(UInt32)),1))
    mktempdir() do dir
        @test_throws ArgumentError LC.new_directory(dir)
    end
    rows(flags) = [(seed=i, pass=f) for (i,f) in enumerate(flags)]
    a,b = rows([false,true,true,false]), rows([true,false,true,true])
    @test LC.transitions(a,b,:pass) == (raw=2,readout=3,gained=2,lost=1)
    @test_throws ArgumentError LC.transitions(a,reverse(b),:pass)
    @test_throws ArgumentError LC.transitions(a,b[1:3],:pass)
    @test_throws ArgumentError LC.transitions([a;a],[b;b],:pass)
end

@testset "Checkpoint evaluations leave the optimizer and deployment unchanged" begin
    mktempdir() do dir
        path = joinpath(dir,"staged")
        snapshots = LC.snapshots(path,[1,3];grid=3,validation=4)
        (;models,data,final) = snapshots
        @test [m.step for m in models] == [0,1,3]
        @test !haskey(models[1].params,:skip)
        @test models[1].params != models[2].params != models[3].params
        for m in models
            before = deepcopy(m)
            policies = LC.variants(m,data)
            @test policies.raw.model === m
            @test m.params == before.params
            @test m.first == before.first && m.second == before.second
            @test haskey(policies.readout.model.params,:calibration)
            @test all(policies.readout.model.params[k] == v for (k,v) in m.params)
            @test_throws ArgumentError LC.variants(policies.readout.model,data)
            @test isfinite(prediction_mae(policies.readout,data.validX,data.validY))
        end
        # An independent continuous run uses exactly the same learning-rate schedule.
        continuous = joinpath(dir,"continuous")
        LC.train(continuous;epochs=3,grid=3,validation=4)
        for file in ("training.json","policy.zip")
            @test open(LC.SHA.sha256,joinpath(continuous,file)) == open(LC.SHA.sha256,joinpath(path,file))
        end
        @test LC.variants(last(models),data).readout.model.params == final.model.params

        # Readout-only is a separate fit. It must not read or publish an Adam checkpoint.
        baseline = joinpath(dir,"readout-only")
        LC.train(baseline;epochs=0,grid=3,validation=4)
        initial = LC.json(joinpath(baseline,"training.json"))
        @test initial.updates == initial.epochs == 0
        @test initial.adam === nothing
        @test length(initial.history) == 2
        @test !isfile(joinpath(baseline,"progress.jls"))
        deployed = load_handoff(joinpath(baseline,"policy.zip"))
        @test deployed.model.params == LC.variants(first(models),data).readout.model.params
        @test_throws ArgumentError LC.train(baseline;epochs=0)
        @test_throws ArgumentError LC.train(baseline;epochs=0,resume=true)
    end
end

end
