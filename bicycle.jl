# Compatibility shim: core module + optional Plots visualization.
#
# Headless / CI:
#   include("bicycle/bicycle_final.jl"); using .JuliaFunBicycle
# Interactive demo:
#   include("bicycle.jl"); loop_for_display()

include(joinpath(@__DIR__, "bicycle", "bicycle_final.jl"))
using .JuliaFunBicycle

using Plots
using Plots: plot, plot!

include(joinpath(@__DIR__, "bicycle", "viz.jl"))
