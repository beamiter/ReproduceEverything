using MimicNow, Test, NPZ, LinearAlgebra, Random, JSON3

BLAS.set_num_threads(1)
const MN_DATA = joinpath(@__DIR__,"..","data")
const MN_WALK = load_motion(joinpath(MN_DATA,"g1_ppo.npy"))
const MN_DANCE = load_motion(joinpath(MN_DATA,"dance_ppo.npy"))

include("actor.jl")
include("clearance.jl")
include("curriculum.jl")
include("dynamics.jl")

if haskey(ENV,"MUJOCO_LIBRARY") && haskey(ENV,"MIMICNOW_ROOT")
    include("simulation.jl")
end
