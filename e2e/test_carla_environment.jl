module CarlaEnvironmentTests
using Test
include("experiment_environment.jl")

@testset "Versioned Julia environment archive" begin
    mktempdir() do tmp
        dest = joinpath(tmp,"environment")
        files = archive_carla_environment(@__DIR__,dest)
        @test basename.(files) == ("Project.toml","Manifest-v1.12.toml")
        @test all(f -> read(f)==read(joinpath(@__DIR__,basename(f))),files)
        @test_throws ArgumentError archive_carla_environment(@__DIR__,dest)
        project = mkpath(joinpath(tmp,"project"))
        write(joinpath(project,"Project.toml"),"project")
        @test_throws ArgumentError archive_carla_environment(project,joinpath(tmp,"absent"))
        @test !isdir(joinpath(tmp,"absent"))
        write(joinpath(project,"Manifest.toml"),"generic")
        generic = archive_carla_environment(project,joinpath(tmp,"legacy"))
        @test read(last(generic),String)=="generic"
        write(joinpath(project,"Manifest-v1.12.toml"),"pinned")
        preferred = archive_carla_environment(project,joinpath(tmp,"both"))
        @test read(last(preferred),String)=="pinned"
    end
end
end
