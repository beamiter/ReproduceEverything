@testset "Depth image geometry" begin
    camera = (body=1, pos=[0,0,0], pitch=0.0, width=3, height=3, focal=(1,1),
              center=(1.5,1.5), near=0.25, far=3.25)
    cam = DepthCamera((camera=camera, capsules=nothing))
    p = [0.0 0.0; 0.0 0.0; 0.0 1.0]
    rot = repeat([1.0,0,0, 0,1,0, 0,0,1], 1, 2)
    image = render_depth(cam, p, rot, [])
    scale(d) = Float32((d - 0.25) / 3 - 0.5)
    @test image isa Vector{Float32}
    # Unit focal length. The lower row sees the plane one metre forward
    # even at its corners, where the Euclidean ray length is longer.
    @test image == [fill(0.5f0, 6); fill(scale(1), 3)]
    left = [1.1,1,1, 1,0,0,0, 0.2,0.4,0.4]
    @test findall(render_depth(cam, p, rot, [left]) .!= image) == [4]
    # The front face of a 90° yawed wall is at x=1.5, not x=-1.
    wall = [2,0,1, sqrt(0.5),0,0,sqrt(0.5), 6,1,6]
    @test render_depth(cam, p, rot, [wall]) == [fill(scale(1.5), 6); fill(scale(1), 3)]
    @test render_depth(cam, p, rot, [wall, left])[4] == scale(1)
    @test render_depth(cam, p, rot, [[0,0,1, 1,0,0,0, 1,1,1]]) == fill(-0.5f0, 9)
    # MuJoCo packs each rotation by rows. +90° about z turns +x toward +y.
    yaw = copy(rot)
    yaw[:,2] = [0,-1,0, 1,0,0, 0,0,1]
    @test render_depth(cam, p, yaw, [[0,2,1, 1,0,0,0, 1,1,1]])[5] == scale(1.5)
    down = DepthCamera((camera=merge(camera, (pitch=π/2,)), capsules=nothing))
    @test render_depth(down, p, rot, []) ≈ fill(scale(1), 9)
    @test_throws DimensionMismatch render_depth(cam, p, rot[1:3,:], [])
    @test_throws DimensionMismatch render_depth(cam, p, rot, [[1,2,3]])
    @test_throws ArgumentError DepthCamera((camera=merge(camera, (far=0.1,)), capsules=nothing))

    @testset "Robot occlusion" begin
        function with_capsule(a, b)
            spec = SVM.JSON3.read(SVM.JSON3.write(Dict(
                "bodies" => [0], "start" => [a], "end" => [b], "radius" => [0.125])))
            DepthCamera((camera=camera, capsules=spec))
        end
        cylinder = with_capsule([1,0,0.5], [1,0,1.5])
        @test render_depth(cylinder, p, rot, [wall])[5] == scale(0.875)
        @test render_depth(cylinder, p, rot, []; robot=false) == image
        parallel = with_capsule([1,0,1], [2,0,1])
        @test render_depth(parallel, p, rot, [])[5] == scale(0.875)
        sphere = with_capsule([1,0,1], [1,0,1])
        @test render_depth(sphere, p, rot, [])[5] == scale(0.875)
        inside = with_capsule([0,0,1], [0,0,1])
        @test render_depth(inside, p, rot, []) == fill(-0.5f0, 9)
    end
end
