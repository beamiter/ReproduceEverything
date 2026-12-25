"""Julia deployment of the official Unitree RL Gym recurrent locomotion policies."""
module UnitreeRLGym

using LinearAlgebra, SHA
import ZipArchives, Libdl

const ROBOTS = (:g1,:h1,:h1_2)
const REVISION = "276801e46c5d433564f24658bac64f254b7d2d4b"

function policy_path(robot::Symbol)
    robot in ROBOTS || throw(ArgumentError("unknown Unitree robot $robot"))
    return normpath(joinpath(@__DIR__,"..","models",string(robot)*".pt"))
end

function scene_path(root,robot::Symbol)
    robot in ROBOTS || throw(ArgumentError("unknown Unitree robot $robot"))
    name = robot === :g1 ? "g1_description" : string(robot)
    return abspath(root,"resources","robots",name,"scene.xml")
end

include("control.jl")
include("policy.jl")
include("simulator.jl")
include("tracking.jl")
include("rollout.jl")

end
