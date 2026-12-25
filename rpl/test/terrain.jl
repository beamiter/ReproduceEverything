@testset "FALCON local tiles and teacher scan" begin
    tile(k) = R.Terrain(k; difficulty=0.5, rng=MersenneTwister(63))
    up,down = tile(:stairs_up),tile(:stairs_down)
    stones = tile(:stepping_stones_columns)
    for t in (up,down,stones,tile(:slopes))
        @test t.heights == tile(t.kind).heights
        @test size(t.heights) == (160,160)
        @test R.ground_height(t,0,0) === 0f0
        @test R.ground_height(t,-1e5,1e5) == t.heights[1,159]
        @test all(isfinite,t.heights)
        @test all(v -> all(isfinite,v),t.vertices)
    end
    @test R.ground_height(up,1.02,0) == R.ground_height(up,1.24,0) > 0
    @test R.ground_height(up,1.26,0) > R.ground_height(up,1.24,0)
    @test R.ground_height(down,1.02,0) < 0
    @test R.ground_height(tile(:slope_down),3,0) < 0 < R.ground_height(tile(:slope_up),3,0)
    @test R.ground_height(stones,2,2) <= -0.395
    @test all(iszero,stones.heights[61:100,61:100])
    @test any(>(-0.1f0),stones.heights[110:end,81])
    # x-major, y-fastest, with the grid rotated by 90 degrees.
    p = (1.486,0.127,0.60)
    scan = R.height_scan(up,p,pi/2)
    gold = Float32[clamp(p[3]-0.7-R.ground_height(up,p[1]-y,p[2]+x),-0.5,0.5)
                   for x in range(-0.8,0.8,length=16) for y in range(-0.5,0.5,length=10)]
    @test scan isa Vector{Float32}
    @test scan ≈ gold
    @test extrema(scan) == (-0.5f0,Float32(p[3])-0.7f0)
    expanded = R.height_scan(up,p,pi/2;offset=2)
    @test all(expanded .>= scan) && expanded != scan
    noisy = R.height_scan(up,p,pi/2;noise=true,rng=MersenneTwister(8))
    @test 0 < maximum(abs,noisy-scan) <= 0.01
    @test noisy == R.height_scan(up,p,pi/2;noise=0.01,rng=MersenneTwister(8))
    @test_throws ArgumentError R.Terrain(:unrecognized)
    @test_throws ArgumentError R.Terrain(:slopes; difficulty=1.1)
    @test_throws ArgumentError R.height_scan(up,p,0;offset=-1)
    @test_throws ArgumentError R.height_scan(up,p,NaN)
end

@testset "Dual camera metric depth" begin
    t = R.Terrain(:slopes;difficulty=0,roughness=false,rng=MersenneTwister(3))
    p = [0,0,0.95]
    rot = Matrix{Float32}(I,3,3)
    d = R.depth_pair(t,p,rot)
    @test size(d) == (48,27,2)
    @test eltype(d) == Float32
    @test d[:,:,1] ≈ d[:,:,2]
    # Analytic flat-plane pinhole intersections, each fifth central ray.
    f = 120/tand(101.41/2)
    q = -0.5/f
    ray(v) = 0.97*(1+v*q)/sqrt(1+q^2)/(sind(75.0)+cosd(75.0)*v)
    centers = ray.(((2:5:132).-67.5)./f)
    fast = R.depth_pair(t,p,rot;fast=true)
    @test maximum(abs,fast .- reshape(centers,1,27,1)) < 1e-6
    # PyTorch bicubic antialias=True, align_corners=False on the full
    # 240×135 analytic plane and on a high-contrast vertical step.
    @test d[18,[1,2,14,26,27],1] ≈ [1.22642314,1.20695567,1.00560296,0.86106718,0.85130030] atol=2e-6
    edge = fill(0.1f0,240,135,2)
    edge[1:120,:,:] .= 2
    @test R._depth_resize(edge)[22:27,14,1] ≈ [2,2.02432,1.85104,0.24896,0.07568,0.1] atol=2e-6
    @test all(==(2f0),R.depth_pair(t,p,Diagonal([1,-1,-1]);fast=true))
    @test all(==(0.1f0),R.depth_pair(t,(0,0,0.001),rot;fast=true))
    steps = R.Terrain(:stairs_up; difficulty=0.6,rng=MersenneTwister(1))
    scene = R.depth_pair(steps,(0.82,0,0.96),rot;fast=true)
    @test all(isfinite,scene) && scene[24,1,1] < scene[24,1,2]

    rig = R.DepthRig(;randomize=true,rng=MersenneTwister(7))
    @test all(96.41 .<= rig.fov .<= 106.41)
    @test all(i -> maximum(abs,rig.offsets[i]-R.DepthRig().offsets[i]) <= 0.025,1:2)
    perturbed = R.depth_pair(t,p,rot;fast=true,rig)
    @test perturbed[:,:,1] != perturbed[:,:,2]
    for (occlusion,center) in ((:small,13:44),(:large,19:38))
        masked = R.depth_pair(t,p,rot;fast=true,occlusion,rng=MersenneTwister(3))
        @test masked[center,:,:] == fast[center,:,:]
        @test masked[1,:,1] == masked[1,:,2] != fast[1,:,1]
        @test masked[end,:,1] != fast[end,:,1]
    end
    noisy() = R.depth_pair(t,p,rot;fast=true,noise=true,occlusion=true,rng=MersenneTwister(4))
    @test noisy() == noisy() != fast
    @test minimum(noisy()) == 0.1f0
    @test_throws ArgumentError R.depth_pair(t,p,zeros(3,3))
    @test_throws DimensionMismatch R.depth_pair(t,p,zeros(2,2))
end

@testset "10 Hz depth delay" begin
    frame = fill(0f0,48,27,2)
    for delay in 0:3
        buf = R.DepthDelay(;delay)
        for i in 1:9
            fill!(frame,0.2f0*i)
            out = R.delay_depth!(buf,frame)
            @test all(==(i<=delay ? 1.05f0 : 0.2f0*(i-delay)),out)
            fill!(out,0)
        end
        R.reset_depth!(buf)
        @test buf.cursor == 0 && all(==(1.05f0),buf.frames)
    end
    buf = R.DepthDelay()
    @test buf.delay == 2
    @test_throws ArgumentError R.DepthDelay(;delay=4)
    @test_throws DimensionMismatch R.delay_depth!(buf,zeros(48,27))
    @test_throws ArgumentError R.delay_depth!(buf,fill(NaN,48,27,2))
    @test buf.cursor == 0
end

@testset "Stone tops at lane boundaries and pits" begin
    # A complete cell with touching lanes has a shared, level edge on
    # each half. A cell with even one missing corner has no top.
    grid = Float32[0.01 0.02 -1; 0.01 0.02 0.02]
    tops,pit = R._stone_surfaces(grid)
    @test pit == -1
    @test tops == Float32[0.01 0.02 -1 -1; 0.01 0.02 -1 -1]
    @test first(R._stone_surfaces(transpose(grid))) == transpose(tops)
    for difficulty in (0.0,0.2,0.5,1.0)
        t = R.Terrain(:stepping_stones_columns;difficulty,rng=MersenneTwister(33))
        heights = copy(t.heights)
        contact,pit = R._stone_surfaces(t.heights)
        @test size(contact) == (318,318)
        @test all(iszero,contact[121:198,121:198])
        @test any(>(pit),contact[205:end,161])
        @test any(==(pit),contact[205:end,161])
        xml = R._stone_geometry(t)
        @test 1 < count("type=\"box\"",xml) < 200
        @test t.heights == heights
    end
end

@testset "FALCON stepping stone neighbours and flat spacings" begin
    # A shallower pit next to a stone still removes the whole quad,
    # including the portions closest to the high vertices.
    z = Float32[-1.2 -1.2; 0 0; 0 0; -0.4 0]
    tops,pit = R._stone_surfaces(z)
    @test pit == -1.2f0
    @test tops == Float32[-1.2 -1.2; -1.2 -1.2; 0 0; 0 0; -0.4 -0.4; -0.4 -0.4]

    kind = :stepping_stones_columns
    rng = MersenneTwister(33)
    reference = copy(rng)
    tile = R.Terrain(kind;difficulty=0.2,rng=reference)
    strip = R.Terrain(kind;difficulty=0.2,rng,neighbors=true)
    @test rand(rng) == rand(reference)
    @test size(strip.vertices) == size(strip.heights) == (520,160)
    @test strip.heights[181:340,:] == tile.heights
    @test all(iszero,strip.heights[161:180,:])
    @test all(iszero,strip.heights[341:360,:])
    top,base = R._stone_surfaces(strip.heights)
    @test size(top) == (1038,318)
    @test base == minimum(strip.heights)
    @test top[361:678,:] == first(R._stone_surfaces(tile.heights))
    @test all(iszero,top[321:358,:]) && all(iszero,top[681:718,:])
    for (i,x) in ((1,-9.0),(181,0.0),(361,9.0))
        @test strip.vertices[i+80,81] == [x,0,0]
        @test R.ground_height(strip,x,0) == 0
        @test R.ground_height(strip,x+2,2) == minimum(strip.heights[i:i+159,:]) < -0.15
        @test top[2i,1] == strip.heights[i,1]
    end
    for x in (-4.5,4.5)
        @test R.ground_height(strip,x,2) == 0
        scan = R.height_scan(strip,(x,2,0.7),0)
        @test scan[1] > 0.35 && scan[end] > 0.35
        @test all(iszero,scan[71:90])
    end
    rot = Matrix{Float64}(I,3,3)
    depth = R.depth_pair(tile,(0,0,0.95),rot;fast=true)
    @test R.depth_pair(strip,(0,0,0.95),rot;fast=true) == depth
    for x in (-9,9)
        adjacent = R.depth_pair(strip,(x,0,0.95),rot;fast=true)
        @test adjacent[24:25,13:15,:] ≈ depth[24:25,13:15,:]
    end

    # A curriculum transition recentres the same course. Only the
    # outer edges of rows 0 and 9 lead onto the world's flat border.
    course(level) = R._course_tile(kind,R.TerrainCourse(Xoshiro(33);level)).heights
    first_row,next_row = course(0),course(1)
    @test first_row[181:520,:] == next_row[1:340,:]
    @test all(iszero,first_row[1:180,:])
    @test all(iszero,course(9)[341:520,:])
    @test_throws ArgumentError R.Terrain(:slopes;neighbors=true)
end
