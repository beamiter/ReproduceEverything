@testset "Boundary segment sampling" begin
    xs, ys = [0.0, 10.0, 10.0], [0.0, 0.0, 10.0]
    @test nearest_segment_index(xs, ys, 4, 2) == 1
    @test nearest_segment_index(xs, ys, 9, 6) == 2
    @test nearest_segment_index(xs, ys, 12, 12) == 2
    @test nearest_segment_index(xs, ys, 10, 0) == 1 # deterministic tie
    @test nearest_segment_index([0., 1., 2.], [0., 1., 1.], 1., 1.) == 1
    @test nearest_segment_index(xs, ys, -2, 0) == 1

    # A nearby vertex on another branch must not hide the actual closest edge.
    ux, uy = [0, 100, 50, 50], [0, 0, 10, 11]
    @test nearest_segment_index(ux, uy, 50, 1) == 1
    @test get_line_segments_points(ux, uy, [[50, 1, 0]]; l=0)[1][1] == [0, 0, 100, 0, 100]

    # The old implementation compared a vertex index with length(states),
    # producing the wrong edge whenever these unrelated sizes happened to match.
    states = [[9.0, 0, 0], [9.0, 0, pi/2]]
    before = deepcopy(states)
    rear, front = get_line_segments_points(xs, ys, states)
    @test rear == [[0, 0, 10, 0, 10], [0, 0, 10, 0, 10]]
    @test front == [[0, 0, 10, 0, 10], [10, 0, 10, 10, 10]]
    @test states == before
    @test xs == [0, 10, 10] && ys == [0, 0, 10]
    @test rear isa Vector{Vector{Float64}}
    @test get_line_segments_points(xs, ys, Vector{Vector{Float64}}()) ==
        (Vector{Float64}[], Vector{Float64}[])
    @test get_line_segments_points(xs, ys, (s for s in states); l=0)[1] == rear

    # Zero-length segments are skipped, including runs of repeated vertices.
    @test nearest_segment_index([0, 0, 1], [0, 0, 0], 0, 1) == 2
    @test nearest_segment_index([0, 1, 1], [0, 0, 0], 2, 0) == 1
    @test revise_id(xs, ys, 1, 0, 0) == 1
    @test revise_id(xs, ys, 3, 0, 0) == 2
    @test revise_id(xs, ys, 2, 9, 0) == 1
    @test revise_id(xs, ys, 2, 10, 9) == 2
    @test nearest_segment_index([0, 10^12], [0, 0], 10^11, 1) == 1
    @test get_line_segments_points(Float32[0, 1], Float32[0, 0], [[0, 0, 0]]; l=0f0)[1] isa Vector{Vector{Float32}}

    # Tiny squared distances must not collapse into a false tie; segment
    # lengths at either end of the floating-point range remain usable.
    @test nearest_segment_index([0., 1e-200], [0., 0.], 0., 1.) == 1
    @test nearest_segment_index([0., 1., 1., 0.], [0., 0., 1e-200, 1e-200], 0.5, 9e-201) == 3
    @test nearest_segment_index([0.0, 1e300], [0.0, 0.0], 0, 0) == 1
    @test nearest_segment_index(Float32[0, 1e20], Float32[0, 0], 1f10, 1f0) == 1
    @test revise_id([0., 1., 1.], [0., 0., 1e-200], 3, 0.5, 1e-200) == 2
    base = Int64(2)^54
    large_xs = [base, base + 1, base + 2]
    @test nearest_segment_index(large_xs, [0, 0, 0], base, 1) == 1
    large_rear, large_front = get_line_segments_points(large_xs, [0, 0, 0], [[base, 1, 0]]; l=0)
    @test large_rear[1] isa Vector{BigFloat}
    @test large_rear[1][3] - large_rear[1][1] == large_rear[1][5] == 1
    @test large_rear == large_front
    large_front[1][1] = 0
    @test large_rear[1][1] == base
    @test nearest_segment_index([typemin(Int), typemax(Int)], [0, 0], 0, 1) == 1
    huge = big(2)^400
    @test_throws ArgumentError get_line_segments_points([huge, huge + 1], [0, 0], [[huge, 1, 0]]; l=0)
    setprecision(BigFloat, 512) do
        records, _ = get_line_segments_points([huge, huge + 1], [0, 0], [[huge, 1, 0]]; l=0)
        @test records[1][3] - records[1][1] == records[1][5] == 1
    end

    @test_throws DimensionMismatch nearest_segment_index([0, 1], [0], 0, 0)
    @test_throws ArgumentError nearest_segment_index([0], [0], 0, 0)
    @test_throws ArgumentError nearest_segment_index([0, 0], [0, 0], 0, 0)
    @test_throws ArgumentError nearest_segment_index([0, Inf], [0, 0], 0, 0)
    @test_throws ArgumentError nearest_segment_index(xs, ys, NaN, 0)
    @test_throws ArgumentError nearest_segment_index([-floatmax(Float64), floatmax(Float64)], [0., 0.], 0., 0.)
    @test_throws BoundsError revise_id(xs, ys, 0, 0, 0)
    @test_throws DimensionMismatch get_line_segments_points(xs, ys, [[1, 2]])
    @test_throws ArgumentError get_line_segments_points(xs, ys, [[1, 2, Inf]])
    @test_throws ArgumentError get_line_segments_points(xs, ys, states; l=Inf)
end

@testset "Segment selection is invariant across representable scales" begin
    xs = [0., 2., 3., 1., -1.]
    ys = [0., 1., -1., -2., 0.]
    rng = MersenneTwister(20261026)
    queries = [(5rand(rng) - 1, 5rand(rng) - 3) for _ in 1:32]
    function reference_segment(x, y)
        distances = map(1:length(xs)-1) do i
            dx, dy = BigFloat(xs[i+1]) - xs[i], BigFloat(ys[i+1]) - ys[i]
            qx, qy = BigFloat(x) - xs[i], BigFloat(y) - ys[i]
            t = clamp((qx*dx + qy*dy) / (dx*dx + dy*dy), BigFloat(0), BigFloat(1))
            (qx - t*dx)^2 + (qy - t*dy)^2
        end
        argmin(distances)
    end
    expected = [reference_segment(x, y) for (x, y) in queries]
    for scale in (1e-200, 1e-100, 1., 1e100, 1e200)
        @test [nearest_segment_index(scale .* xs, scale .* ys, scale*x, scale*y)
               for (x, y) in queries] == expected
    end
end
