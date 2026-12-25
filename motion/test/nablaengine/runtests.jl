module NativeEngineTests

using Test, MotionControl, LinearAlgebra, Random, ForwardDiff, StaticArrays
import Zygote
const NE = NablaEngine
const SM = SuperMimic

include("dynamics.jl")
include("contact.jl")
include("g1.jl")
include("integration.jl")

end
