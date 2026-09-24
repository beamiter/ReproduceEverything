#!/usr/bin/env julia
# Headless bicycle suite. Prefer running from this repo root:
#   julia --startup-file=no --compiled-modules=existing --project=. runtests.jl
#
# Or directly:
#   julia --startup-file=no --compiled-modules=existing --project=. bicycle/bicycle_final_test.jl

include(joinpath(@__DIR__, "bicycle", "bicycle_final_test.jl"))
