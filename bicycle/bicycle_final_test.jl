using Test
using FiniteDiff
using StaticArrays

include("bicycle_final.jl")
using .JuliaFunBicycle

function finite_difference_constraint_jacobian(constraint, state)
  FiniteDiff.finite_difference_jacobian(x -> RD.evaluate(constraint, x), collect(state))
end

function analytic_constraint_jacobian(constraint, state; control = zeros(RD.control_dim(constraint)))
  value = RD.evaluate(constraint, state)
  # Constraint implementations must overwrite the complete output, including
  # columns outside custom state indices.
  jacobian = fill(42.0, length(value), RD.state_dim(constraint))
  point = KnotPoint(collect(state), collect(control), 0.0, 0.1)
  RD.jacobian!(constraint, jacobian, value, point)
  return jacobian
end

@testset "bicycle dynamics" begin
  model = MyBicycleModel(; ref = :cg, L = 2.7, lr = 1.5)
  @test front_overhang(model) ≈ 1.2
  @test front_to_cg(model) == front_overhang(model)
  @test wheelbase(model) == 2.7
  @test rear_to_cg(model) == 1.5
  state = SA[0.0, 0.0, 0.3, 0.4, 5.0, 0.2]
  control = SA[0.1, -0.2]
  beta = sideslip_angle(model, state[4])
  @test beta ≈ atan((model.lr / model.L) * tan(state[4]))
  @test sideslip_angle(model, 0.0) == 0.0
  @test_throws ArgumentError sideslip_angle(model, Inf)
  @test path_curvature(model, 0.0) == 0.0
  @test path_curvature(model, state[4]) ≈
        cos(beta) * tan(state[4]) / model.L
  @test turning_radius(model, state[4]) ≈ 1 / path_curvature(model, state[4])
  @test isinf(turning_radius(model, 0.0))
  @test yaw_rate(model, state[5], state[4]) ≈
        state[5] * path_curvature(model, state[4])
  @test yaw_rate(model, state[5], state[4]) ≈
        RD.dynamics(model, state, control)[3]
  @test yaw_rate(model, 0.0, 0.4) == 0.0
  @test_throws ArgumentError yaw_rate(model, Inf, 0.1)
  @test_throws ArgumentError yaw_rate(model, true, 0.1)
  δ_yaw = steer_for_yaw_rate(model, state[5], yaw_rate(model, state[5], state[4]))
  @test δ_yaw ≈ state[4] atol = 1e-10
  @test_throws ArgumentError steer_for_yaw_rate(model, 0.0, 1.0)
  @test_throws ArgumentError steer_for_yaw_rate(model, 5.0, Inf)
  # steer ↔ curvature round-trip for each reference frame
  for (ref, δ) in ((:cg, 0.4), (:rear, 0.4), (:front, 0.3))
    mref = MyBicycleModel(; ref = ref, L = 2.7, lr = 1.5)
    κ = path_curvature(mref, δ)
    @test steer_for_curvature(mref, κ) ≈ δ atol = 1e-10
    @test path_curvature(mref, steer_for_curvature(mref, κ)) ≈ κ atol = 1e-10
  end
  @test steer_for_curvature(model, 0.0) == 0.0
  @test_throws ArgumentError steer_for_curvature(model, Inf)
  @test_throws ArgumentError steer_for_curvature(
    MyBicycleModel(; ref = :front, L = 2.7, lr = 1.5),
    2.0 / 2.7,
  )  # |κL| > 1
  rear = MyBicycleModel(; ref = :rear, L = 2.7, lr = 1.5)
  @test path_curvature(rear, 0.4) ≈ tan(0.4) / 2.7
  front = MyBicycleModel(; ref = :front, L = 2.7, lr = 1.5)
  @test path_curvature(front, 0.4) ≈ sin(0.4) / 2.7
  @test course_angle(rear, 0.5, 0.4) ≈ 0.5
  @test course_angle(front, 0.5, 0.4) ≈ 0.5 + 0.4
  @test course_angle(model, 0.5, state[4]) ≈ 0.5 + beta
  # velocity direction from dynamics matches course_angle
  xdot_cg = RD.dynamics(model, state, control)
  ψ = course_angle(model, state[3], state[4])
  @test xdot_cg[1] ≈ state[5] * cos(ψ)
  @test xdot_cg[2] ≈ state[5] * sin(ψ)
  @test_throws ArgumentError course_angle(model, Inf, 0.0)
  @test lateral_acceleration(model, state[5], state[4]) ≈
        state[5]^2 * path_curvature(model, state[4])
  @test lateral_acceleration(model, 0.0, 0.4) == 0.0
  @test_throws ArgumentError lateral_acceleration(model, Inf, 0.1)
  δ_lat = steer_for_lateral_acceleration(model, state[5], lateral_acceleration(model, state[5], state[4]))
  @test δ_lat ≈ state[4] atol = 1e-10
  @test_throws ArgumentError steer_for_lateral_acceleration(model, 0.0, 1.0)
  @test_throws ArgumentError steer_for_lateral_acceleration(model, 5.0, Inf)
  # |a_y| = v²|κ| ≤ budget → v ≤ sqrt(budget/|κ|)
  ay_budget = abs(lateral_acceleration(model, state[5], state[4]))
  @test max_speed_for_lateral_acceleration(model, state[4], ay_budget) ≈ abs(state[5]) atol = 1e-10
  @test isinf(max_speed_for_lateral_acceleration(model, 0.0, 5.0))
  @test max_speed_for_lateral_acceleration(model, 0.4, 0.0) == 0.0
  @test_throws ArgumentError max_speed_for_lateral_acceleration(model, 0.1, Inf)
  Rmin = min_turning_radius_for_speed(model, state[5], ay_budget)
  @test Rmin ≈ state[5]^2 / ay_budget atol = 1e-10
  @test isinf(min_turning_radius_for_speed(model, 5.0, 0.0))
  @test min_turning_radius_for_speed(model, 0.0, 5.0) == 0.0
  @test_throws ArgumentError min_turning_radius_for_speed(model, Inf, 1.0)
  expected = SA[
    state[5] * cos(state[3] + beta),
    state[5] * sin(state[3] + beta),
    state[5] * cos(beta) * tan(state[4]) / model.L,
    control[2],
    state[6],
    control[1],
  ]
  @test RD.dynamics(model, state, control) ≈ expected

  in_place = zeros(6)
  RD.dynamics!(model, in_place, state, control)
  @test in_place ≈ expected

  # δ = 0: planar kinematics agree across reference frames (β = 0, ω = 0).
  straight = SA[1.0, 2.0, 0.5, 0.0, 3.0, 0.0]
  u0 = SA[0.0, 0.0]
  for ref in (:cg, :rear, :front)
    mref = MyBicycleModel(; ref = ref, L = 2.7, lr = 1.5)
    xdot = RD.dynamics(mref, straight, u0)
    @test xdot[1] ≈ 3.0 * cos(0.5)
    @test xdot[2] ≈ 3.0 * sin(0.5)
    @test xdot[3] ≈ 0.0 atol = 1e-12
  end

  # Independent hand-computed oracle: tan(δ)=1 and lr/L=1/2 give
  # β=atan(1/2), hence cos(β)=2/√5 and sin(β)=1/√5.
  oracle_model = MyBicycleModel(; ref = :cg, L = 4.0, lr = 2.0)
  oracle_state = SA[0.0, 0.0, 0.0, π / 4, sqrt(5.0), 0.0]
  oracle_control = SA[0.0, 0.0]
  oracle_dynamics = RD.dynamics(oracle_model, oracle_state, oracle_control)
  @test oracle_dynamics[1:3] ≈ SA[2.0, 1.0, 0.5] atol = 1e-12

  axle_state = SA[0.0, 0.0, 0.0, π / 4, 4.0, 0.0]
  rear_oracle = MyBicycleModel(; ref = :rear, L = 4.0, lr = 2.0)
  front_oracle = MyBicycleModel(; ref = :front, L = 4.0, lr = 2.0)
  @test RD.dynamics(rear_oracle, axle_state, oracle_control)[1:3] ≈
        SA[4.0, 0.0, 1.0] atol = 1e-12
  @test RD.dynamics(front_oracle, axle_state, oracle_control)[1:3] ≈
        SA[2sqrt(2.0), 2sqrt(2.0), sqrt(2.0) / 2] atol = 1e-12

  for ref in (:cg, :front, :rear)
    jacobian_model = MyBicycleModel(; ref)
    knot = KnotPoint(collect(state), collect(control), 0.0, 0.1)
    forward_jacobian = zeros(6, 8)
    finite_jacobian = zeros(6, 8)
    output = zeros(6)
    RD.jacobian!(
      RD.StaticReturn(), RD.ForwardAD(), jacobian_model,
      forward_jacobian, output, knot,
    )
    RD.jacobian!(
      RD.StaticReturn(), RD.FiniteDifference(), jacobian_model,
      finite_jacobian, output, knot,
    )
    @test forward_jacobian ≈ finite_jacobian atol = 2e-6

    in_place_jacobian = zeros(6, 8)
    RD.jacobian!(
      RD.InPlace(), RD.ForwardAD(), jacobian_model,
      in_place_jacobian, output, knot,
    )
    @test in_place_jacobian ≈ finite_jacobian atol = 2e-6
  end

  # With the reference point at the rear axle (lr=0), the CG and rear
  # formulations reduce to the same kinematics.
  zero_lr = MyBicycleModel(; ref = :cg, L = 4.0, lr = 0.0)
  rear = MyBicycleModel(; ref = :rear, L = 4.0, lr = 0.0)
  @test RD.dynamics(zero_lr, state, control) ≈ RD.dynamics(rear, state, control)

  @test_throws ArgumentError MyBicycleModel(; ref = :unknown)
  @test_throws ArgumentError MyBicycleModel(; L = 0)
  @test_throws ArgumentError MyBicycleModel(; L = 2.0, lr = 2.0)
  @test_throws ArgumentError MyBicycleModel(; lr = -0.1)
  @test_throws ArgumentError MyBicycleModel(; L = big"1e10000")
  @test_throws ArgumentError MyBicycleModel(; L = big"1e10000", lr = big"1e9999")
  @test_throws ArgumentError MyBicycleModel(; ref = "rear")
  @test_throws ArgumentError MyBicycleModel(; L = true)
  @test_throws ArgumentError MyBicycleModel(; lr = false)
end

@testset "ellipse constraint Jacobians" begin
  n, m = 6, 2
  state = SA[0.0, 1.2, -0.4, 2.1, 0.7, 0.35]

  ellipse = EllipseConstraint(
    n,
    m,
    SA[0.3, -1.0],
    SA[-0.2, 0.8],
    SA[2.5, 1.2],
    SA[0.7, 3.1],
    SA[0.25, -0.4],
    SA[2, 5],
  )
  @test analytic_constraint_jacobian(ellipse, state) ≈
        finite_difference_constraint_jacobian(ellipse, state) atol = 2e-6

  offset = OffsetEllipseConstraint(
    n,
    m,
    SA[0.3, -1.0],
    SA[-0.2, 0.8],
    SA[2.5, 1.2],
    SA[0.7, 3.1],
    SA[0.25, -0.4],
    1.8,
    SA[2, 4, 6],
  )
  @test analytic_constraint_jacobian(offset, state) ≈
        finite_difference_constraint_jacobian(offset, state) atol = 2e-6

  @test_throws ArgumentError EllipseConstraint(
    n, m, SA[0.0], SA[0.0], SA[0.0], SA[1.0], SA[0.0],
  )
  @test_throws DimensionMismatch EllipseConstraint(
    n, m, SA[0.0], SA[0.0, 1.0], SA[1.0], SA[1.0], SA[0.0],
  )

  ellipse32 = EllipseConstraint(
    n,
    m,
    SA_F32[0.3],
    SA_F32[-0.2],
    SA_F32[2.5],
    SA_F32[0.7],
    SA_F32[0.25],
  )
  @test eltype(RD.evaluate(ellipse32, SA_F32[0, 1, 2, 3, 4, 5])) == Float32

  ellipse_value = RD.evaluate(ellipse, state)
  ellipse_in_place = fill(NaN, length(ellipse_value))
  RD.evaluate!(ellipse, ellipse_in_place, state)
  @test ellipse_in_place ≈ ellipse_value

  offset_value = RD.evaluate(offset, state)
  offset_in_place = fill(NaN, length(offset_value))
  RD.evaluate!(offset, offset_in_place, state)
  @test offset_in_place ≈ offset_value

  simple_ellipse = EllipseConstraint(
    n, m, SA[0.0], SA[0.0], SA[2.0], SA[1.0], SA[0.0],
  )
  simple_state = SA[1.0, 0.5, 0.0, 0.0, 0.0, 0.0]
  @test RD.evaluate(simple_ellipse, simple_state) ≈ SA[0.5]
  simple_in_place = fill(NaN, 1)
  RD.evaluate!(simple_ellipse, simple_in_place, simple_state)
  @test simple_in_place ≈ SA[0.5]
  @test analytic_constraint_jacobian(simple_ellipse, simple_state)[:, 1:2] ≈
        [-0.5 -1.0] atol = 1e-12

  simple_offset = OffsetEllipseConstraint(
    n, m, SA[0.0], SA[0.0], SA[2.0], SA[1.0], SA[0.0], 1,
  )
  origin_state = zeros(6)
  @test RD.evaluate(simple_offset, origin_state) ≈ SA[0.75]
  simple_offset_in_place = fill(NaN, 1)
  RD.evaluate!(simple_offset, simple_offset_in_place, origin_state)
  @test simple_offset_in_place ≈ SA[0.75]
  @test analytic_constraint_jacobian(simple_offset, origin_state)[1, 1:3] ≈
        [-0.5, 0.0, 0.0] atol = 1e-12

  wide_ellipse = EllipseConstraint(
    n, m, BigFloat[0], BigFloat[0], BigFloat[2], BigFloat[1], BigFloat[0],
  )
  @test eltype(wide_ellipse.a) == BigFloat
  @test_throws ArgumentError EllipseConstraint{1,Float64}(
    n, m, BigFloat[0], BigFloat[0], BigFloat[big"1e-10000"], BigFloat[1],
    BigFloat[0],
  )
  @test_throws TypeError OffsetEllipseConstraint{1,Int}
  @test_throws TypeError EllipseConstraint{1,String}
  @test_throws TypeError OffsetCircleConstraint{1,Int}
  @test_throws TypeError OffsetLineSegmentConstraint{1,5,Int}
  @test_throws TypeError LineSegmentConstraint{1,5,Int}
  @test_throws TypeError OffsetLinearConstraint{typeof(Inequality()),1,2,Int}
  @test_throws ArgumentError EllipseConstraint{1,AbstractFloat}(
    n, m, [0.0], [0.0], [1.0], [1.0], [0.0],
  )
end

@testset "circle and linear constraint oracles" begin
  n, m = 6, 2
  state = SA[9.0, 1.0, -3.0, 2.0, 0.0, 0.0]
  circle = OffsetCircleConstraint(
    n, m, SA[0.0], SA[0.0], SA[5.0], 2, SA[2, 4, 6],
  )
  # The offset point is (3, 2), so r² - x² - y² = 25 - 9 - 4.
  @test RD.evaluate(circle, state) ≈ SA[12.0] atol = 1e-12
  @test analytic_constraint_jacobian(circle, state) ≈
        finite_difference_constraint_jacobian(circle, state) atol = 2e-6
  circle_in_place = fill(NaN, 1)
  RD.evaluate!(circle, circle_in_place, state)
  @test circle_in_place ≈ SA[12.0]

  linear = OffsetLinearConstraint(
    n,
    m,
    SA[1 0; 0 1],
    SA[0, 1],
    Inequality(),
    2.0f0,
    SA[2, 4, 6],
  )
  @test eltype(linear.A) == Float64
  @test RD.evaluate(linear, state) ≈ SA[3.0, 1.0] atol = 1e-12
  @test analytic_constraint_jacobian(linear, state) ≈
        finite_difference_constraint_jacobian(linear, state) atol = 2e-6
  linear_in_place = fill(NaN, 2)
  RD.evaluate!(linear, linear_in_place, state)
  @test linear_in_place ≈ SA[3.0, 1.0]
end

@testset "line constraints honor custom state indices" begin
  n, m = 6, 2
  state = SA[0.1, 1.2, -0.3, 2.4, 0.5, 0.7]
  points = SA[
    0.0 0.0 3.0 4.0 5.0
    2.0 -1.0 2.0 2.0 3.0
  ]

  line = LineSegmentConstraint(n, m, points, SA[2, 5]; side = :upper)
  @test analytic_constraint_jacobian(line, state) ≈
        finite_difference_constraint_jacobian(line, state) atol = 2e-6

  offset = OffsetLineSegmentConstraint(
    n, m, points, 1.4, SA[2, 4, 6]; side = :lower,
  )
  @test analytic_constraint_jacobian(offset, state) ≈
        finite_difference_constraint_jacobian(offset, state) atol = 2e-6

  bad_length = SA[0.0 0.0 0.0 0.0 0.0]
  @test_throws ArgumentError LineSegmentConstraint(n, m, bad_length)
  @test_throws ArgumentError LineSegmentConstraint(n, m, SA[0.0 0.0 0.0 0.0 1.0])
  @test_throws ArgumentError LineSegmentConstraint(n, m, SA[0.0 0.0 3.0 4.0 4.0])
  @test_throws ArgumentError LineSegmentConstraint(
    n, m, SA[1.0e308 0.0 -1.0e308 0.0 1.0],
  )
  @test_throws ArgumentError LineSegmentConstraint(n, m, points; side = :inside)
  @test_throws ArgumentError LineSegmentConstraint(n, m, points, SA[2, 2])
  @test_throws ArgumentError OffsetLineSegmentConstraint(
    n, m, points, 1.0, SA[2, 4, 7],
  )

  linear = OffsetLinearConstraint(
    n,
    m,
    SA[1.0 0.0; 0.0 1.0],
    SA[2.0, 3.0],
    Inequality(),
    1.2,
    SA[2, 4, 6],
  )
  linear_copy = copy(linear)
  @test linear_copy !== linear
  @test linear_copy.A == linear.A
  @test linear_copy.b == linear.b
  @test linear_copy.inds == linear.inds

  @test_throws DimensionMismatch OffsetLinearConstraint(
    n, m, ones(2, 2), ones(1), Inequality(), 1.0,
  )
  @test_throws DimensionMismatch OffsetLinearConstraint(
    n, m, ones(2, 3), ones(2), Inequality(), 1.0,
  )
  @test_throws ArgumentError OffsetLinearConstraint(
    n, m, [Inf 0.0], [1.0], Inequality(), 1.0,
  )
  @test_throws ArgumentError OffsetLinearConstraint(
    n, m, ones(1, 2), ones(1), Inequality(), NaN,
  )
  @test_throws ArgumentError LineSegmentConstraint(n, m, points, Bool[true, true])

  horizontal = SA[0 0 4 0 4]
  lower = LineSegmentConstraint(n, m, horizontal; side = :lower, dist = 1)
  upper = LineSegmentConstraint(n, m, horizontal; side = :upper, dist = 1)
  manual_state = SA[2.0, 3.0, 0.0, 0.0, 0.0, 0.0]
  @test eltype(lower.points) == Float64
  @test RD.evaluate(lower, manual_state) ≈ SA[4.0]
  @test RD.evaluate(upper, manual_state) ≈ SA[-2.0]
  lower_in_place = fill(NaN, 1)
  upper_in_place = fill(NaN, 1)
  RD.evaluate!(lower, lower_in_place, manual_state)
  RD.evaluate!(upper, upper_in_place, manual_state)
  @test lower_in_place ≈ SA[4.0]
  @test upper_in_place ≈ SA[-2.0]
  @test analytic_constraint_jacobian(lower, manual_state) ≈
        finite_difference_constraint_jacobian(lower, manual_state) atol = 2e-6
  @test analytic_constraint_jacobian(upper, manual_state) ≈
        finite_difference_constraint_jacobian(upper, manual_state) atol = 2e-6

  offset_upper = OffsetLineSegmentConstraint(
    n, m, horizontal, 2.0f0; side = :upper, dist = 1,
  )
  @test RD.evaluate(offset_upper, manual_state) ≈ SA[-2.0]
  offset_upper_in_place = fill(NaN, 1)
  RD.evaluate!(offset_upper, offset_upper_in_place, manual_state)
  @test offset_upper_in_place ≈ SA[-2.0]
  @test analytic_constraint_jacobian(offset_upper, manual_state) ≈
        finite_difference_constraint_jacobian(offset_upper, manual_state) atol = 2e-6

  @test_throws ArgumentError LineSegmentConstraint(n, -1, horizontal)
  @test_throws ArgumentError LineSegmentConstraint(true, m, horizontal)
  @test_throws ArgumentError LineSegmentConstraint(n, false, horizontal)
  @test_throws ArgumentError LineSegmentConstraint(n, m, zeros(0, 5))
  @test_throws ArgumentError LineSegmentConstraint(n, m, horizontal; dist = true)
  @test_throws ArgumentError OffsetLineSegmentConstraint(n, m, horizontal, false)
  @test_throws ArgumentError EllipseConstraint(
    n, m, Bool[true], [0.0], [1.0], [1.0], [0.0],
  )
  @test_throws ArgumentError EllipseConstraint(
    n, m, Real[0.0], Real[0.0], Real[1.0], Real[1.0], Real[0.0],
  )
  @test_throws ArgumentError constraint_state_indices(n, [big(typemax(Int)) + 1, 2], 2)
end

@testset "constraint sampler validation" begin
  state = [SA[0.0, 0.0, 0.0], SA[1.0, 0.0, 0.0]]
  @test_throws DimensionMismatch get_line_segments_points([0.0, 1.0], [0.0], state)
  @test_throws ArgumentError get_line_segments_points([0.0], [0.0], state)
  @test_throws ArgumentError get_line_segments_points([0.0, 0.0], [0.0, 0.0], state)
  @test_throws DimensionMismatch get_line_segments_points(
    [0.0, 1.0], [0.0, 0.0], [SA[0.0, 0.0]],
  )
  @test_throws ArgumentError get_line_segments_points(
    [0.0, 1.0], [0.0, 0.0], [SA[0.0, NaN, 0.0]],
  )
  @test_throws ArgumentError get_line_segments_points(
    [0.0, 1.0], [0.0, 0.0], state; l = Inf,
  )
  extreme_rear, extreme_front = get_line_segments_points(
    [1.0e308, -1.0e308], [0.0, 0.0], [SA[0.0, 0.0, 0.0]],
  )
  @test eltype(extreme_rear) == SVector{5,BigFloat}
  @test eltype(extreme_front) == SVector{5,BigFloat}
  @test extreme_rear[1][5] ≈ 2BigFloat(1.0e308)
  @test _point_segment_distance_squared(
    1.0e308, 0.0, -1.0e308, 0.0, 0.0, 0.0,
  ) == 0
  far_distance = _point_segment_distance_squared(
    -1.0, 0.0, 1.0, 0.0, 1.0e308, 0.0,
  )
  @test far_distance isa BigFloat
  @test sqrt(far_distance) ≈ BigFloat(1.0e308) - 1
  @test _point_segment_distance_squared(0, 0, 4, 0, 2, 3) ≈ 9
  @test _point_segment_distance_squared(0, 0, 4, 0, 6, 3) ≈ 13
  @test _geometric_segment_length(typemax(Int) - 1, 0, typemax(Int), 0) == 1
  @test _point_segment_distance_squared(
    typemax(Int) - 1, 0, typemax(Int), 0, typemax(Int), 1,
  ) == 1
  huge_integer = big(10)^1000
  @test _geometric_segment_length(
    huge_integer, 0, huge_integer + 1, 0,
  ) == 1
  @test _point_segment_distance_squared(
    huge_integer, 0, huge_integer + 1, 0, huge_integer + 1, 1,
  ) == 1
  huge_rear, huge_front = get_line_segments_points(
    [huge_integer, huge_integer + 1],
    [big(0), big(0)],
    [SA[huge_integer, big(0), big(0)]];
    l = big(0),
  )
  for point in (only(huge_rear), only(huge_front))
    @test point[3] - point[1] == 1
    @test point[5] == 1
    @test precision(point[1]) >= ndigits(huge_integer; base = 2)
    @test validate_segment_points(reshape(collect(point), 1, 5)) === nothing
  end
  overprecision_integer = big(1) << MAX_GEOMETRY_PRECISION_BITS
  @test_throws ArgumentError _geometric_segment_length(
    overprecision_integer, 0, overprecision_integer + 1, 0,
  )
  tiny_distance = _point_segment_distance_squared(
    0.0, 0.0, 1.0e-200, 0.0, 0.0, 1.0e-300,
  )
  @test tiny_distance isa BigFloat
  @test tiny_distance ≈ BigFloat(1.0e-300)^2
  eta = nextfloat(0.0)
  normalized_tiny_distance = _point_segment_distance_squared(
    0.0, 0.0, floatmax(Float64), eta, 0.0, eta,
  )
  @test normalized_tiny_distance isa BigFloat
  @test normalized_tiny_distance > 0
  @test revise_id([0, 1, 1], [0, 0, 1], 1, 0.5, 0.1) == 1
  @test revise_id([0, 1, 1], [0, 0, 1], 2, 0.8, 0.1) == 1
  @test_throws BoundsError revise_id([0, 1, 1], [0, 0, 1], 3, 0.0, 0.0)
  @test_throws ArgumentError revise_id([0, 1, 1], [0, 0, 1], true, 0.0, 0.0)
  @test _closest_segment_id([0, 1, 2], [0, 0, 0], 1, 1) == 1
  @test_throws ArgumentError get_line_segments_points(
    [0.0, 1.0], [0.0, 0.0], state; l = true,
  )
  @test_throws ArgumentError get_line_segments_points(
    [0.0, 1.0], [0.0, 0.0], [Any[true, 0.0, 0.0]],
  )

  oversized_path = Base.OneTo(MAX_LINE_SEGMENT_POINTS + 1)
  @test_throws ArgumentError _validate_line_segments(oversized_path, oversized_path)
  oversized_states = (
    SA[0.0, 0.0, 0.0] for _ in Base.OneTo(MAX_SAMPLED_TRAJECTORY_STATES + 1)
  )
  @test_throws ArgumentError get_line_segments_points(
    [0.0, 1.0], [0.0, 0.0], oversized_states,
  )
  budget_path = collect(0.0:1000.0)
  budget_states = fill(SA[0.0, 0.0, 0.0], 5001)
  @test_throws ArgumentError get_line_segments_points(
    budget_path, zero.(budget_path), budget_states,
  )

  rear, front = get_line_segments_points(
    [0.0, 2.0, 4.0],
    [0.0, 0.0, 0.0],
    state;
    l = 1.0,
  )
  @test length(rear) == length(state)
  @test length(front) == length(state)
  @test all(point -> point[5] > 0, rear)
  @test all(point -> point[5] > 0, front)

  typed_rear, typed_front = get_line_segments_points(
    Float32[0, 2, 4],
    Float32[0, 0, 0],
    [SA_F32[0, 0, 0]];
    l = 1.0f0,
  )
  @test eltype(typed_rear) == SVector{5,Float32}
  @test eltype(typed_front) == SVector{5,Float32}

  # The selected segment depends on path geometry, never on trajectory length.
  three_states = [
    SA[5.0, 3.0, 0.0],
    SA[1.0, 0.0, 0.0],
    SA[1.0, 0.0, 0.0],
  ]
  revised, _ = get_line_segments_points(
    [0.0, 5.0, 5.0, 10.0],
    [0.0, 0.0, 5.0, 5.0],
    three_states;
    l = 1.0,
  )
  @test revised[1][1:4] == [5.0, 0.0, 5.0, 5.0]
end

@testset "bicycle problem input contracts" begin
  x0 = SA_F64[0, 0, 0, 0, 1, 0]
  xf = SA_F64[1, 0, 0, 0, 1, 0]
  @test_throws DimensionMismatch BicycleCar(x0[1:5], xf, 3, 1.0)
  @test_throws ArgumentError BicycleCar(x0, xf, 1, 1.0)
  @test_throws ArgumentError BicycleCar(x0, xf, 3, Inf)
  @test_throws ArgumentError BicycleCar(x0, xf, 3, true)
  @test_throws ArgumentError BicycleCar(x0, xf, 3, nextfloat(0.0))
  @test_throws ArgumentError BicycleCar(x0, xf, 3, 1.0; i = 0)
  @test_throws ArgumentError BicycleCar(x0, xf, 3, 1.0; ref = "rear")
  @test_throws ArgumentError BicycleCar(x0, xf, MAX_BICYCLE_HORIZON + 1, 1.0)
  @test_throws DimensionMismatch BicycleCar(
    x0, xf, 3, 1.0; X0 = [x0],
  )
  @test_throws ArgumentError BicycleCar(
    x0, xf, 3, 1.0; U0 = SA_F64[NaN, 0],
  )
  @test_throws ArgumentError BicycleCar(
    x0, xf, 3, 1.0; U0 = Bool[true, false],
  )
  @test_throws DimensionMismatch BicycleCar(x0, xf, 3, 1.0; U0 = 1)
  @test_throws DimensionMismatch BicycleCar(
    x0, xf, 4, 1.0; U0 = [SA_F64[0, 0]],
  )
  @test_throws DimensionMismatch generate_constraints(5, 2, 3, 1.0, xf)
  @test_throws DimensionMismatch generate_constraints(6, 3, 3, 1.0, xf)
  @test_throws ArgumentError generate_constraints(6, 2, 3, true, xf)
  @test_throws ArgumentError generate_constraints(
    6, 2, 3, nextfloat(0.0), xf,
  )
  @test_throws ArgumentError generate_constraints(6.0, 2, 3, 1.0, xf)
  @test_throws ArgumentError generate_constraints(6, 2.0, 3, 1.0, xf)
  @test_throws ArgumentError generate_constraints(true, 2, 3, 1.0, xf)
  @test_throws ArgumentError generate_constraints(
    6, 2, 3, 1.0, xf; i = big(typemax(Int)) + 1,
  )
  bool_state = Any[true, 0.0, 0.0, 0.0, 1.0, 0.0]
  @test_throws ArgumentError BicycleCar(bool_state, xf, 3, 1.0)
  @test_throws DimensionMismatch BicycleCar(
    x0, xf, 2, 1.0; X0 = Any[1, 2],
  )
  huge_state = BigFloat[big"1e10000", 0, 0, 0, 1, 0]
  @test_throws ArgumentError BicycleCar(huge_state, xf, 3, 1.0)
  @test_throws ArgumentError BicycleCar(x0, huge_state, 3, 1.0)
  @test_throws ArgumentError BicycleCar(
    x0, xf, 2, 1.0; X0 = [huge_state, huge_state],
  )
  @test_throws ArgumentError BicycleCar(
    x0, xf, 2, 1.0; U0 = BigFloat[big"1e10000", 0],
  )
  @test_throws DimensionMismatch BicycleCar(x0, xf, 3, 1.0; constrained = true)

  constraints = generate_constraints(6, 2, 3, 1.0, xf)
  @test length(constraints.constraints) == 1
  @test constraints.inds == [1:2]
  bounds = constraints.constraints[1]
  @test TO.lower_bound(bounds)[3] == -Inf
  @test TO.upper_bound(bounds)[3] == Inf
  @test length(generate_constraints(6, 2, 3, 1.0, xf; i = typemax(Int))) == 1
  @test_throws ArgumentError generate_constraints(6, 2, 3, floatmax(Float64), xf)

  unconstrained_problem, _ = BicycleCar(x0, xf, 3, 1.0)
  warm_start = [x0, (x0 + xf) / 2, xf]
  constrained_problem, _ = BicycleCar(
    x0, xf, 3, 1.0; constrained = true, X0 = warm_start,
  )
  @test isempty(get_constraints(unconstrained_problem).constraints)
  @test length(get_constraints(constrained_problem).constraints) == 1
end

@testset "ellipse local frame and semiaxis range" begin
  # A common world translation must not change the constraint or Jacobian.
  for offset in (nothing, 0.4), angle in (0.3, 0.7, 1.1)
    make(center) = offset === nothing ?
      EllipseConstraint(6, 2, SA[center], SA[center], SA[2.0], SA[0.75], SA[angle]) :
      OffsetEllipseConstraint(6, 2, SA[center], SA[center], SA[2.0], SA[0.75], SA[angle], offset)
    local_constraint, world_constraint = make(0.0), make(1e16)
    local_state = [0., 0., 0.4, 0., 0., 0.]
    world_state = [1e16, 1e16, 0.4, 0., 0., 0.]
    expected = RD.evaluate(local_constraint, local_state)
    @test RD.evaluate(world_constraint, world_state) ≈ expected atol=1e-14
    inplace = fill(NaN, 1)
    RD.evaluate!(world_constraint, inplace, world_state)
    @test inplace ≈ expected atol=1e-14
    @test analytic_constraint_jacobian(world_constraint, world_state) ≈
          analytic_constraint_jacobian(local_constraint, local_state) atol=1e-14
  end

  # Differentiate in dimensionless coordinates so both tiny and large
  # semiaxes admit a meaningful, representable finite-difference step.
  for scale in (1e-200, 1e200), offset in (nothing, 0.2scale)
    con = offset === nothing ?
      EllipseConstraint(6, 2, SA[0.], SA[0.], SA[scale], SA[2scale], SA[0.7]) :
      OffsetEllipseConstraint(6, 2, SA[0.], SA[0.], SA[scale], SA[2scale], SA[0.7], offset)
    normalized = [0.4, -0.6, 0.4, 0., 0., 0.]
    physical(u) = [u[1]*scale, u[2]*scale, u[3], u[4], u[5], u[6]]
    state = physical(normalized)
    jac = analytic_constraint_jacobian(con, state)
    @test all(isfinite, jac)
    jac[:, 1:2] .*= scale
    numeric = FiniteDiff.finite_difference_jacobian(u -> RD.evaluate(con, physical(u)), normalized)
    @test jac ≈ numeric atol=2e-6 rtol=2e-6
    value = RD.evaluate(con, state)
    inplace = fill(NaN, 1)
    RD.evaluate!(con, inplace, state)
    @test inplace ≈ value
  end

  # Compare a subnormal but representable derivative to its closed form.
  con = EllipseConstraint(6, 2, SA[0.], SA[0.], SA[1e308], SA[1.], SA[0.])
  state = [1e308, 0., 0., 0., 0., 0.]
  jac = analytic_constraint_jacobian(con, state)
  @test jac[1,1] ≈ -2e-308 rtol=1e-14 atol=0
  @test all(isfinite, jac)
end
