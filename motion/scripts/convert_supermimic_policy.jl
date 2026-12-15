#!/usr/bin/env julia
# One-shot conversion for trusted version-1 policies from before the package move.
# Run in a fresh process so the temporary package identity never affects training.
using MotionControl: SuperMimic
using SHA: sha256

function convert_policy(source, destination)
    isfile(source) || error("No such policy: $source")
    (ispath(destination) || islink(destination)) && error("Choose a new output path: $destination")

    # Serialization records the original package UUID, module and type names.
    # Make just the old module path resolve to the unchanged SuperMimic types.
    # No legacy source, registry, depot changes or binary rewriting are needed.
    mktempdir() do dir
        write(joinpath(dir, "Project.toml"), """
            name = "LifeAI"
            uuid = "97d4aa85-b24f-40f3-9546-923fb8deb5c5"
            [deps]
            MotionControl = "1b863b2e-08e7-4a02-b9d3-84786b059adb"
            """)
        write(joinpath(mkdir(joinpath(dir, "src")), "LifeAI.jl"), """
            __precompile__(false)
            module LifeAI
            import MotionControl: SuperMimic
            end
            """)
        pushfirst!(LOAD_PATH, dir)
        try
            @eval import LifeAI
        finally
            popfirst!(LOAD_PATH)
        end
    end
    # Julia 1.12 must see the new module binding during deserialization.
    policy = Base.invokelatest(SuperMimic.load_policy, source)
    mkpath(dirname(abspath(destination)))
    SuperMimic.save_policy(destination, policy)
    println(policy.representation, "  ", bytes2hex(open(sha256, destination)), "  ", destination)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("Usage: convert_supermimic_policy.jl TRUSTED_OLD.jls NEW.jls")
    convert_policy(ARGS...)
end
