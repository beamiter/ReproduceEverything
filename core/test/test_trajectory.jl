@testset "Trajectory helpers" begin
    @testset "Global acceleration is nonmutating and shape-safe" begin
        state = [1 2 3; 4 5 6]
        original = copy(state)
        upper = [8 9; 10 11]
        lower = -upper
        upper_original, lower_original = copy(upper), copy(lower)
        for acceleration in ([0.5, -0.5], reshape([0.5, -0.5], 2, 1))
            output, max_output, min_output = compensate_global(state, acceleration, upper, lower)
            @test output == [1 2 3.5; 4 5 5.5]
            @test max_output == [8.5 9.5; 9.5 10.5]
            @test min_output == [-7.5 -8.5; -10.5 -11.5]
            @test output !== state
            @test state == original
            @test upper == upper_original && lower == lower_original
        end
        output, hi, lo = compensate_global(state, [0, 0], fill(Inf, 2, 1), fill(-Inf, 2, 1))
        @test output == state && hi == fill(Inf, 2, 1) && lo == fill(-Inf, 2, 1)
        @test_throws DimensionMismatch compensate_global(zeros(2, 2), zeros(2), upper, lower)
        @test_throws DimensionMismatch compensate_global(state, zeros(3), upper, lower)
        @test_throws DimensionMismatch compensate_global(state, zeros(1, 2), upper, lower)
        @test_throws DimensionMismatch compensate_global(state, zeros(2), upper, zeros(2, 1))
        @test_throws ArgumentError compensate_global(state, [NaN, 0.0], upper, lower)
    end

    @testset "Moving waypoints evolve independently" begin
        waypoints = [1 2 3 4 2; 10 20 30 -2 1]
        original = copy(waypoints)
        for times in ([2, 3], reshape([2, 3], 2, 1))
            result = evolve_waypoints(waypoints, times)
            @test result[:, 1] == [13, 8.5]
            @test result[:, 4] == [8, 1]
            @test result[:, [2, 3, 5]] == waypoints[:, [2, 3, 5]]
            @test waypoints == original
            @test result !== waypoints
        end
        @test evolve_waypoints(waypoints, 2)[:, 1] == [13, 8]
        targets = cat(waypoints, waypoints .+ 1, dims=3)
        saved_targets = copy(targets)
        times = [2 1; 3 2]
        result = evolve_waypoints(targets, times)
        @test size(result) == (2, 5, 2)
        @test result[:, 1, 1] == [13, 8.5]
        @test result[:, 1, 2] == [8.5, 13]
        @test result[:, 4, 2] == [8, 3]
        @test targets == saved_targets
        @test evolve_waypoints(targets, [2, 3])[:, :, 2] == evolve_waypoints(targets[:, :, 2], [2, 3])
        @test evolve_waypoints(targets, reshape([2, 3], 2, 1)) == evolve_waypoints(targets, [2, 3])
        @test eltype(evolve_waypoints(Float32.(waypoints), 1.0f0)) == Float32
        # Promote before t^2 and products, avoiding integer wraparound.
        @test evolve_waypoints([0 0 0 0 1], 4_000_000_000)[1, 1] ≈ 8e18
        @test evolve_waypoints([0 0 0 4_000_000_000 0], 4_000_000_000)[1, 1] ≈ 1.6e19
        @test evolve_waypoints([0. 0. 0. 0. 1e-200], 1e200)[1, 1] ≈ 5e199
        @test_throws DimensionMismatch evolve_waypoints(zeros(2, 4), 1)
        @test_throws DimensionMismatch evolve_waypoints(waypoints, [1, 2, 3])
        @test_throws DimensionMismatch evolve_waypoints(targets, zeros(2, 3))
        @test_throws ArgumentError evolve_waypoints(waypoints, Inf)
        @test_throws ArgumentError evolve_waypoints(waypoints, "tomorrow")
    end

    @testset "Two-axis rotation preserves norm and inputs" begin
        input = [1.0, 2.0]
        original = copy(input)
        @test rotate_state(pi / 2, input) ≈ [2.0, -1.0]
        @test input == original
        @test rotate_state(0, input) == input
        @test rotate_state(pi / 2, [1, 2]) ≈ [2, -1]
        for angle in (0.1, -0.8, pi / 2, pi, 2pi)
            result = rotate_state(angle, input)
            @test sum(abs2, result) ≈ sum(abs2, input)
            @test rotate_state(-angle, result) ≈ input
        end
        samples = [1 3; 2 4]
        @test rotate_state(pi / 2, samples) ≈ [2 4; -1 -3]
        @test samples == [1 3; 2 4]
        @test_throws DimensionMismatch rotate_state(0, [1, 2, 3])
        @test_throws ArgumentError rotate_state(Inf, input)
        @test_throws ArgumentError rotate_state(0, [1.0, NaN])
    end

    @testset "Jerk setpoints merge without aliasing" begin
        times = [0.0, 1.0, 2.0, 0.0, 3.0, 4.0]
        jerks = [9.0, 1.0, 1.0, 9.0, -1.0, -1.0]
        saved_times, saved_jerks = copy(times), copy(jerks)
        for shape in (identity, x -> reshape(x, 1, :), x -> reshape(x, :, 1))
            t, j = simplify_setp(shape(times), shape(jerks))
            @test t == [3, 7]
            @test j == [1, -1]
            @test sum(t) == sum(times)
            @test sum(t .* j) == sum(times .* jerks)
        end
        @test times == saved_times && jerks == saved_jerks
        @test simplify_setp([1, 2, 3], [1, 1, 1]) == ([6], [1])
        @test simplify_setp([0, 0], [1, -1]) == ([0], [0])
        @test simplify_setp(Float64[], Float64[]) == ([0], [0])
        @test simplify_setp([1e-8, -1e-8, 2.0], [1, 1, -1]) == ([2], [-1])
        @test simplify_setp([1e-8], [1]; t_tol=0) == ([1e-8], [1])
        @test_throws DimensionMismatch simplify_setp([1, 2], [1])
        @test_throws DimensionMismatch simplify_setp(ones(2, 2), ones(2, 2))
        @test_throws ArgumentError simplify_setp([-1, 2], [1, 1])
        @test_throws ArgumentError simplify_setp([Inf], [1])
        @test_throws ArgumentError simplify_setp([1], [NaN])
        @test_throws ArgumentError simplify_setp([1], [1]; t_tol=-1)
    end

    @testset "Setpoint structure contains actual jerk levels" begin
        durations = [1 2 0 3; 2 0 1 2]
        jerks = [1 1 7 -1; 2 7 -2 -2]
        result = construct_setp_struct(durations, jerks)
        @test size(result) == (1, 2)
        @test result[1].time == reshape([0, 3, 6], :, 1)
        @test result[1].signals.values == [1 -1 0]
        @test result[2].time == reshape([0, 2, 5], :, 1)
        @test result[2].signals.values == [2 -2 0]
        # The layout must round-trip through the existing notebook consumer.
        for axis in 1:2
            t, j = simplify_setp(durations[axis, :], jerks[axis, :])
            @test diff(result[axis].time[:, 1]) == t
            @test result[axis].signals.values[1, 1:end-1] == j
        end
        @test construct_setp_struct(zeros(1, 4), zeros(1, 4))[1].time == zeros(2, 1)
        @test durations == [1 2 0 3; 2 0 1 2]
        @test jerks == [1 1 7 -1; 2 7 -2 -2]
        @test_throws DimensionMismatch construct_setp_struct(zeros(1, 2), zeros(2, 1))
        @test_throws ArgumentError construct_setp_struct(zeros(0, 2), zeros(0, 2))
    end
end
