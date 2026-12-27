"""
Numerical helpers shared by the JuliaFun research notebooks.

Loading this module never starts training, downloads data, or opens plots.
See the repository README for the independent notebook environments.
"""
module JuliaFun

include("geometry.jl")
include("trajectory.jl")
include("vehicle.jl")
include("learning.jl")

using .GeometryHelpers
using .TrajectoryHelpers
using .VehicleHelpers
using .LearningHelpers

export nearest_segment_index, get_line_segments_points, revise_id
export compensate_global, evolve_waypoints, rotate_state, simplify_setp, construct_setp_struct
export bicycle_velocity, bicycle_step, bicycle_step_jacobian, bicycle_rollout
export bicycle_rollout_pullback, bicycle_rollout_pullback!
export ellipse_value, ellipse_gradient
export sinusoidal_time_embedding

end
