# Explicit interactive demo using the current master module/environment.
# Run: julia --startup-file=no --compiled-modules=existing --project=. examples/bicycle_demo.jl
include(joinpath(@__DIR__, "..", "bicycle", "bicycle_final.jl"))
using .JuliaFunBicycle
include(joinpath(@__DIR__, "..", "bicycle", "viz.jl"))
loop_for_display()
