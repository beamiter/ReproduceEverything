module NativeEngineTests

using Test, MotionControl, LinearAlgebra, Random, ForwardDiff, StaticArrays
import Zygote
const NE = NablaEngine
const SM = SuperMimic

include("dynamics.jl")
include("centroidal.jl")
include("contact.jl")
include("g1.jl")
include("integration.jl")
include("windows.jl")
include("ema.jl")
include("averaging.jl")
include("reselection.jl")
include("motion.jl")
include("references.jl")
include("trace.jl")
include("drift.jl")

end
