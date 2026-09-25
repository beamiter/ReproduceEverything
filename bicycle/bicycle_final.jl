"""
    JuliaFunBicycle

Bicycle kinematics, geometric stage constraints, path sampling, and ALTRO
problem construction — unified from the former root-level `bicycle_*.jl` /
`constraints_sampler.jl` files.

## Layout

| file | role |
| --- | --- |
| `model.jl` | `MyBicycleModel`, `BicycleCar` |
| `constraints.jl` | ellipse / circle / line / linear stage constraints |
| `sampler.jl` | path projection + `generate_constraints` |
| `viz.jl` | optional Plots helpers (not loaded by this module) |

`include("bicycle_final.jl")` has **no** side effects: no solver runs, no plots,
no global RNG. Interactive demos live in `viz.jl`.
"""
module JuliaFunBicycle

using Altro
using RobotZoo
using StaticArrays
using LinearAlgebra
using TrajectoryOptimization
using ForwardDiff
using FiniteDiff
using RobotDynamics

const TO = TrajectoryOptimization
const RD = RobotDynamics

import TrajectoryOptimization: StageConstraint, ConstraintSense

export
    # model / problem
    MyBicycleModel,
    BicycleCar,
    front_overhang,
    front_to_cg,
    wheelbase,
    rear_to_cg,
    sideslip_angle,
    path_curvature,
    turning_radius,
    yaw_rate,
    steer_for_curvature,
    steer_for_yaw_rate,
    course_angle,
    lateral_acceleration,
    steer_for_lateral_acceleration,
    max_speed_for_lateral_acceleration,
    min_turning_radius_for_speed,
    MAX_BICYCLE_HORIZON,
    # geometry helpers used by tests
    constraint_state_indices,
    validate_segment_points,
    _geometric_segment_length,
    _point_segment_distance_squared,
    _closest_segment_id,
    _validate_line_segments,
    MAX_GEOMETRY_PRECISION_BITS,
    MAX_LINE_SEGMENT_POINTS,
    MAX_SAMPLED_TRAJECTORY_STATES,
    # constraints
    OffsetEllipseConstraint,
    EllipseConstraint,
    OffsetCircleConstraint,
    OffsetLineSegmentConstraint,
    LineSegmentConstraint,
    OffsetLinearConstraint,
    # sampler / scenario
    revise_id,
    get_line_segments_points,
    generate_constraints,
    # re-exports commonly needed by callers / tests
    RD,
    TO,
    SA,
    SA_F64,
    SA_F32,
    SVector,
    SMatrix,
    KnotPoint,
    ALTROSolver,
    states,
    controls,
    get_constraints,
    Inequality,
    BoundConstraint,
    GoalConstraint,
    CircleConstraint,
    LinearConstraint

include("constraints.jl")
include("model.jl")
include("sampler.jl")

end # module
