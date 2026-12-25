"""G1 motion tracking, foothold prediction and terrain-aware dynamics."""
module MotionControl

export SuperMimic, NablaEngine, WatchYourStep, TerrainGroundedImagination, Mimic, XSoma

include("supermimic/SuperMimic.jl")
include("watch_your_step/WatchYourStep.jl")
include("terrain_grounded_imagination/TerrainGroundedImagination.jl")
include("nablaengine/NablaEngine.jl")
include("mimic/Mimic.jl")
include("xsoma/XSoma.jl")

end
