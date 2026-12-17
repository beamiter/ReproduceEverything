#!/usr/bin/env julia
using MotionControl

function main(args)
    length(args) >= 4 && iseven(length(args)) || error(
        "usage: mimic_xla.jl METHOD SOURCES KERNELS OUT [--seed N | --seeds A:B] [--minutes M | --iterations N] [--njmax N] [--protocol fine|main|aot|matched|strict]")
    method, src, graphs, dest = args[1:4]
    options = Dict{Symbol,Any}()
    for i in 5:2:length(args)
        flag = args[i]
        flag in ("--seed", "--seeds", "--minutes", "--iterations", "--njmax", "--protocol") || error("unknown option $flag")
        name = Symbol(flag[3:end])
        haskey(options, name) && error("duplicate option $flag")
        if name === :seeds
            parts = split(args[i+1], ':')
            length(parts) == 2 || error("expected --seeds FIRST:LAST")
            options[name] = parse(Int, parts[1]):parse(Int, parts[2])
        elseif name === :protocol
            options[name] = Symbol(args[i+1])
        else
            options[name] = parse(name === :minutes ? Float64 : Int, args[i+1])
        end
    end
    if haskey(options, :seeds)
        seeds = pop!(options, :seeds)
        return Mimic.XLA.train_seeds(Symbol(method), src, graphs, dest, seeds; options...)
    end
    return Mimic.XLA.train(Symbol(method), src, graphs, dest; options...)
end

main(ARGS)
