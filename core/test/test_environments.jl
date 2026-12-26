@testset "Versioned project manifests" begin
    root = normpath(joinpath(@__DIR__,"..",".."))
    for project in ("dl","rl","exp","diffusion","embedding","bicycle","e2e","astar","traj",
                    "motion","motion/benchmarks","unitree","rpl","supervisualmimic","holosoma",
                    "mimicnow","playground","pusht","act","tdmpc2")
        @testset "$project" begin
            directory = joinpath(root, project)
            requested = TOML.parsefile(joinpath(directory,"Project.toml"))["deps"]
            lock = TOML.parsefile(joinpath(directory,"Manifest-v1.12.toml"))
            version = VersionNumber(lock["julia_version"])
            @test version.major == 1 && version.minor == 12
            @test lock["manifest_format"] == "2.0"
            packages = lock["deps"]
            # Match by UUID too, as different packages can share a name.
            @test all(requested) do (name, uuid)
                haskey(packages,name) && any(entry -> entry["uuid"] == uuid,packages[name])
            end
            # Mandatory dependencies must be available. Weak dependencies
            # and extension triggers may intentionally remain outside the graph.
            @test all(entries -> all(entries) do entry
                deps = get(entry,"deps",String[])
                names = deps isa AbstractDict ? keys(deps) : deps
                all(name -> haskey(packages,name),names)
            end, values(packages))
            @test all(entries -> all(entry -> !isabspath(get(entry,"path","")),entries),
                      values(packages))
        end
    end
end
