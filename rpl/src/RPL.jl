"""Per-terrain locomotion experts and the two-camera G1 student of amazon-far/RPL."""
module RPL

using LinearAlgebra, Random, Statistics
import NNlib, Zygote, Optimisers, JSON3, SHA, Serialization
import ZipArchives, Libdl

include("observations.jl")
include("commands.jl")
include("curriculum.jl")
include("teleop.jl")
include("student.jl")
include("weights.jl")
include("export.jl")
include("experts.jl")
include("terrain.jl")
include("rewards.jl")
include("distillation.jl")
include("randomization.jl")
include("simulator.jl")
include("contacts.jl")
include("policy.jl")
include("forces.jl")
include("training.jl")
include("snapshot.jl")

end
