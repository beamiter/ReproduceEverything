using Test

@testset "MotionControl" verbose=true begin
    @testset "SuperMimic" begin
        include("supermimic/runtests.jl")
    end
    @testset "Native Julia engine" begin
        include("nablaengine/runtests.jl")
    end
    @testset "Mimic and XSoma" begin
        include("mimic/runtests.jl")
    end
    @testset "Watch Your Step" begin
        include("watch_your_step/runtests.jl")
    end
    include("terrain_grounded_imagination/runtests.jl")
end
