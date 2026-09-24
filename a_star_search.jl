# Compatibility shim — prefer `astar/astar_final.jl`.
#
# The former Pluto notebook lived here (search + plots + embedded Manifest).
# Algorithm now lives in module `JuliaFunAStar` with no include side effects.

include(joinpath(@__DIR__, "astar", "astar_final.jl"))
using .JuliaFunAStar
