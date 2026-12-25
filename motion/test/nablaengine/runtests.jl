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
include("motion.jl")
include("trace.jl")
include("drift.jl")

end
