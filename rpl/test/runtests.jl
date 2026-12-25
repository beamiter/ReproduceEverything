using Test, Random, LinearAlgebra, Statistics, RPL
const R = RPL
BLAS.set_num_threads(1)
@testset "RPL" verbose=true begin
    include("observations.jl")
    include("teleop.jl")
    include("commands.jl")
    include("curriculum.jl")
    include("assessment.jl")
    include("terrain.jl")
    include("randomization.jl")
    include("rewards.jl")
    include("forces.jl")
    include("contacts.jl")
    include("student.jl")
    include("experts.jl")
    include("export.jl")
    if haskey(ENV,"RPL_ROOT")
        include("../scripts/verify.jl")
        @testset "Released models vs independent oracles" begin
            report = RPLVerification.verify(ENV["RPL_ROOT"])
            @test length(report.students)==2 && length(report.experts)==4
            @test all(r.sim2sim.count == 11600 && r.sim2sim.max_abs < 5f-5 for r in report.students)
            @test all(r.action.max_abs < 5f-5 for r in (report.students...,report.experts...))
            @test all(r.value.max_abs < 5f-5 for r in report.experts)
        end
        if haskey(ENV,"MUJOCO_LIBRARY")
            include("simulation.jl")
            include("snapshot.jl")
            include("terminal.jl")
            include("terrain_alignment.jl")
        end
    end
end
