module PlaygroundSim

using LinearAlgebra
import Libdl, SHA

export robots, assets_root, load_policy, predict, Simulator, reset!, step!, state, set_goal!

const robots = (:go1, :g1, :bh, :t1, :apollo, :leap_reorient)
const DIMS = Dict(:go1 => (48, 12), :g1 => (103, 29), :bh => (52, 12),
                  :t1 => (85, 23), :apollo => (112, 32), :leap_reorient => (57, 16))
assets_root() = abspath(get(ENV, "PLAYGROUND_ROOT", joinpath(@__DIR__, "..", "assets")))
const MANIFEST = joinpath(@__DIR__, "..", "assets.tsv")
include_dependency(MANIFEST)
const ASSETS = [split(line, '\t') for line in eachline(MANIFEST)]
const HASHES = Dict(path => hash for (hash, path, _) in ASSETS)

include("policy.jl")
include("physics.jl")
include("control.jl")

end
