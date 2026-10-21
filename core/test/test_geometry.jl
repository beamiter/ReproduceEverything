@testset "Boundary segment sampling" begin
    xs, ys = [0.0, 10.0, 10.0], [0.0, 0.0, 10.0]
    @test nearest_segment_index(xs, ys, 4, 2) == 1
    @test nearest_segment_index(xs, ys, 9, 6) == 2
    @test nearest_segment_index(xs, ys, 12, 12) == 2
    @test nearest_segment_index(xs, ys, 10, 0) == 1 # deterministic tie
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

    @test_throws DimensionMismatch nearest_segment_index([0, 1], [0], 0, 0)
    @test_throws ArgumentError nearest_segment_index([0], [0], 0, 0)
    @test_throws ArgumentError nearest_segment_index([0, 0], [0, 0], 0, 0)
    @test_throws ArgumentError nearest_segment_index([0, Inf], [0, 0], 0, 0)
    @test_throws ArgumentError nearest_segment_index(xs, ys, NaN, 0)
    @test_throws ArgumentError nearest_segment_index([0.0, 1e300], [0.0, 0.0], 0, 0)
    @test_throws BoundsError revise_id(xs, ys, 0, 0, 0)
    @test_throws DimensionMismatch get_line_segments_points(xs, ys, [[1, 2]])
    @test_throws ArgumentError get_line_segments_points(xs, ys, [[1, 2, Inf]])
    @test_throws ArgumentError get_line_segments_points(xs, ys, states; l=Inf)
end
