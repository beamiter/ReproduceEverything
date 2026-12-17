"""Entry points for the full-size Lux/Reactant runs. Python is only needed at runtime."""
module XLA

using JSON3, SHA

const ROOT = normpath(@__DIR__, "..", "..")
const SCRIPTS = joinpath(ROOT, "xla")
const METHODS = (:instanttrack, :blinkmimic, :xmimic, :xmimic2, :xsoma, :xsoma2, :nablamimic)
canonical(method::Symbol) = method === :deltamimic ? :nablamimic : method

"""Which interpreters own the simulator and the independent release evaluator."""
function runtimes(method::Symbol)
    method = canonical(method)
    method in METHODS || throw(ArgumentError("unknown motion method: $method"))
    standard = get(ENV, "JAX_PYTHON", "python3")
    if method === :nablamimic
        python = get(ENV, "NABLA_PYTHON", "python3")
        return (; train=python, evaluate=python)
    end
    train = method in (:xsoma2, :xmimic2) ? get(ENV, "FAST_PYTHON", "python3") : standard
    evaluate = method in (:instanttrack, :blinkmimic) ? get(ENV, "TORCH_PYTHON", "python3") : standard
    return (; train, evaluate)
end

"""Export the Lux forward and Enzyme backward graphs once, outside the simulator process."""
function export_kernels(directory::AbstractString)
    dir = abspath(directory)
    source = joinpath(SCRIPTS, "export.jl")
    manifest = joinpath(dir, "manifest.json")
    if !isfile(manifest)
        # Keep the exporter in a separate Julia process. Its compiler and XLA client
        # release all their memory before the simulator allocates its replay buffer.
        project = joinpath(ROOT, "benchmarks")
        run(`$(Base.julia_cmd()) --startup-file=no --project=$project $source $dir`)
    end
    spec = JSON3.read(read(manifest, String))
    spec.source == bytes2hex(sha256(read(source))) || error("stale Lux export in $dir")
    for (name, sha) in pairs(spec.hashes)
        path = joinpath(dir, string(name) * ".mlir")
        sha == bytes2hex(sha256(read(path))) || error("corrupt Lux graph $path")
    end
    return dir
end

function command(method::Symbol, sources, kernels, output; seed=0, minutes=nothing, iterations=nothing,
                 njmax=nothing, protocol=nothing)
    method = canonical(method)
    py = runtimes(method)
    seed isa Integer && 0 <= seed <= typemax(UInt32) || throw(ArgumentError("seed must fit in UInt32"))
    !isnothing(minutes) && !isnothing(iterations) && throw(ArgumentError("choose a single budget"))
    if !isnothing(minutes)
        method in (:blinkmimic, :nablamimic) && throw(ArgumentError("$method takes iterations"))
        minutes isa Real && isfinite(minutes) && minutes > 0 || throw(ArgumentError("invalid minute budget"))
    end
    if !isnothing(iterations)
        method in (:xsoma, :xsoma2) && throw(ArgumentError("$method takes minutes"))
        iterations isa Integer && iterations > 0 || throw(ArgumentError("invalid iteration budget"))
    end
    opts = String["--seed", string(seed)]
    if !isnothing(protocol)
        valid = (method in (:instanttrack, :blinkmimic) && protocol in (:aot, :fine)) ||
                (method === :instanttrack && protocol === :main) ||
                (method === :xsoma && protocol === :matched) ||
                (method === :xsoma2 && protocol === :strict)
        valid || throw(ArgumentError("unsupported protocol $protocol for $method"))
        protocol === :main && !isnothing(iterations) && throw(ArgumentError("InstantTrack main uses a time budget"))
        append!(opts, ("--protocol", string(protocol)))
    end
    if !isnothing(njmax)
        method === :xmimic && njmax isa Integer && njmax > 0 ||
            throw(ArgumentError("njmax must be positive and is only available for XMimic v1"))
        append!(opts, ("--njmax", string(njmax)))
    end
    isnothing(minutes) || append!(opts, ("--minutes", string(minutes)))
    isnothing(iterations) || append!(opts, ("--iterations", string(iterations)))
    src, graphs, dest = abspath.((sources, kernels, output))
    train = `$(py.train) $(joinpath(SCRIPTS, "train.py")) $(string(method)) $src $graphs $dest $opts`
    evaluate = `$(py.evaluate) $(joinpath(SCRIPTS, "evaluate.py")) $src $dest`
    report = `$(py.evaluate) $(joinpath(SCRIPTS, "report.py")) $dest`
    return (; train, evaluate, report)
end

"""
    train(method, sources, kernels, output; seed=0, minutes=nothing, iterations=nothing, njmax=nothing, protocol=nothing)

Train on GPU, evaluate the resulting checkpoints in a separate process and return
a validated summary. The release's training budget is used unless overridden.
InstantTrack and BlinkMimic include learner compilation in the training budget.
Use `protocol=:aot` to time 50-step chunks after compilation as in XMimic.
InstantTrack defaults to the fine grid. Use `protocol=:main` for its 30-minute single-replica study.
Use `protocol=:matched` for XSoma v1 and `protocol=:strict` for XSoma v2 to compare their fine grids.
Use `XLA.runtimes(method)` to inspect the Python environments.
"""
function train(method::Symbol, sources, kernels, output; log::Union{Nothing,IO}=nothing, kwargs...)
    ispath(output) && throw(ArgumentError("choose a fresh output directory"))
    cmds = command(method, sources, kernels, output; kwargs...)
    export_kernels(kernels)
    for cmd in cmds
        run(isnothing(log) ? cmd : pipeline(cmd; stdout=log, stderr=log))
    end
    return JSON3.read(read(joinpath(output, "summary.json"), String))
end

"""
    train_seeds(method, sources, kernels, output, seeds; kwargs...)

Run an inclusive range of seeds sequentially on a single GPU. Each run has a
separate console log and full release evaluation. Return the combined results
after checking the curves and hashes, including any seeds that missed target.
"""
function train_seeds(method::Symbol, sources, kernels, output, seeds::AbstractUnitRange{<:Integer}; kwargs...)
    !isempty(seeds) && 0 <= first(seeds) <= last(seeds) <= typemax(UInt32) ||
        throw(ArgumentError("expected an increasing range of UInt32 seeds"))
    haskey(kwargs, :seed) && throw(ArgumentError("choose seed or seeds"))
    method = canonical(method)
    root = abspath(output)
    ispath(root) && throw(ArgumentError("choose a fresh study directory"))
    # Check the method and training budget before creating any output.
    command(method, sources, kernels, root; seed=first(seeds), kwargs...)
    mkpath(dirname(root))
    mkdir(root)
    runs = String[]
    for seed in seeds
        dir = joinpath(root, "$method-s$seed")
        log = dir * ".log"
        println("Starting $method seed $seed. Log: $log")
        flush(stdout)
        open(log, "w") do io
            train(method, sources, kernels, dir; seed, log=io, kwargs...)
        end
        mv(log, joinpath(dir, "console.log"))
        push!(runs, dir)
    end
    results = joinpath(root, "results")
    python = runtimes(method).evaluate
    run(`$python $(joinpath(SCRIPTS, "study.py")) --out $results $runs`)
    return JSON3.read(read(joinpath(results, "metrics.json"), String))
end

end # module XLA
