include(joinpath(@__DIR__, "..", "..", "scripts", "repository_walk.jl"))

@testset "Repository scans ignore generated files" begin
    root = normpath(joinpath(@__DIR__, "..", ".."))
    entries = ["src", "runs", "test", ".venv", "depot", ".upgrade_loop", "artifacts"]
    @test prune_generated_dirs!(copy(entries), root, joinpath(root, "motion")) == ["src", "test"]
    @test prune_generated_dirs!(copy(entries), root, joinpath(root, "other")) == ["src", "runs", "test"]
    @test prune_generated_dirs!(copy(entries), root, root) == ["src", "runs", "test"]
    for package in ("unitree", "rpl", "supervisualmimic", "holosoma", "mimicnow",
                    "pusht", "act", "tdmpc2")
        directory = joinpath(root, package)
        entries = ["assets", "runs", "src", "test", "models", "lib", "results"]
        @test prune_generated_dirs!(copy(entries), root, directory) == ["src", "test", "models", "results"]
        @test prune_generated_dirs!(copy(entries), root, joinpath(directory, "src")) == entries
    end
    directory = joinpath(root, "playground")
    @test prune_generated_dirs!(["assets", "traces", "src"], root, directory) == ["assets", "src"]
    @test prune_generated_dirs!(["mujoco", "onnx", "models"], root, joinpath(directory, "assets")) == ["onnx"]
end

function syntax_errors(expression)
    expression isa Expr || return false
    expression.head in (:error, :incomplete) && return true
    return any(syntax_errors, expression.args)
end

@testset "Repository syntax and notebook metadata" begin
    root = normpath(joinpath(@__DIR__, "..", ".."))
    notebooks = 0
    for (directory, directories, files) in walkdir(root)
        prune_generated_dirs!(directories, root, directory)
        for file in files
            endswith(file, ".jl") || continue
            path = joinpath(directory, file)
            source = read(path, String)
            @testset "$(relpath(path, root))" begin
                @test !syntax_errors(Meta.parseall(source; filename=path))
                project = match(r"PLUTO_PROJECT_TOML_CONTENTS\s*=\s*\"\"\"(.*?)\"\"\""s, source)
                manifest = match(r"PLUTO_MANIFEST_TOML_CONTENTS\s*=\s*\"\"\"(.*?)\"\"\""s, source)
                if project !== nothing
                    notebooks += 1
                    @test haskey(TOML.parse(project.captures[1]), "deps")
                    @test manifest !== nothing
                    @test haskey(TOML.parse(manifest.captures[1]), "julia_version")
                end
                # Pluto's body cells and ordering footer must stay synchronized.
                if occursin(r"^### A Pluto.jl notebook ###"m, source)
                    body = [m.captures[1] for m in eachmatch(r"^# ╔═╡ ([a-f0-9-]{36})$"m, source)]
                    order = [m.captures[1] for m in eachmatch(r"^# [╠╟][═─]([a-f0-9-]{36})$"m, source)]
                    @test length(body) == length(unique(body))
                    @test length(order) == length(unique(order))
                    @test Set(body) == Set(order)
                end
            end
        end
    end
    @test notebooks >= 1
end
