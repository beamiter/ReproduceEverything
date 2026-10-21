using JuliaFun

boundary_x = [0.0, 10.0, 10.0]
boundary_y = [0.0, 0.0, 10.0]
states = [[4.0, 1.0, 0.0], [9.0, 3.0, pi/2]]
rear, front = get_line_segments_points(boundary_x, boundary_y, states; l=2.0)
println("Rear boundary segments: ", rear)
println("Front boundary segments: ", front)
println("Clockwise rotation: ", rotate_state(pi/2, [1.0, 2.0]))
println("CG velocity: ", bicycle_velocity(0.0, 0.2, 5.0; ref=:cg))
times, jerks = simplify_setp([1.0, 0.0, 2.0, 1.0], [1.0, 9.0, 1.0, -1.0])
println("Simplified duration/jerk: ", (times, jerks))
println("Time embedding size: ", size(sinusoidal_time_embedding(reshape(Float32[0, 0.5, 1], 1, :))))
