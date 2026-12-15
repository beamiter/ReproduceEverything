"""G1 motion tracking, foothold prediction and terrain-aware dynamics."""
module MotionControl

export SuperMimic, WatchYourStep, TerrainGroundedImagination

include("supermimic/SuperMimic.jl")
include("watch_your_step/WatchYourStep.jl")
include("terrain_grounded_imagination/TerrainGroundedImagination.jl")

end
