@testset "Official G1 policy and simulation" begin
    root = SVM.asset_root()
    tables = load_tables(root)
    @test tables.variant == 8
    @test length(tables.courses) == 296
    @test count(c -> !isempty(c.obstacles),tables.courses) == 185
    p = Player(root)
    try
        oracle = JSON3.read(read(joinpath(@__DIR__,"onnx_oracle.json")))
        result = verify(p,tables,root; oracle)
        @test result.cases == 5
        @test result.proprio < 1e-6
        @test result.depth < 1e-6
        @test result.training_pixels_off == 14
        @test result.pixels == 25230
        @test result.action < 0.002
        @test result.onnx < 1e-5
        @test result.physics < 1e-10
        @test result.matched == result.total == 2062
        course = only(filter(c -> c.name=="low_step__forward_walk0.8s_step0s",tables.courses))
        reset!(p,course)
        init = sim_state(p.sim)
        frame = depth(p.sim,p.camera)
        obs = proprioception(p.sim)
        first_action = step!(p,1)
        @test all(p.history .== Float32.(obs))
        @test p.images[end-p.lag] == frame
        @test p.lag in 3:4
        @test p.sim.last_action == first_action
        @test sim_state(p.sim) != init
        for _ in 1:3
            step!(p,1)
            @test p.images[end-p.lag] == frame
        end
        reset!(p,course)
        @test isempty(p.images) && iszero(p.history) && iszero(p.sim.last_action)
        @test step!(p,1) == first_action
        @test_throws ArgumentError step!(p,-1)
        @test_throws DimensionMismatch apply!(p.sim,zeros(28))
        @test_throws ArgumentError apply!(p.sim,fill(Inf,29))
        @test_throws ArgumentError reset!(p.sim,init.qpos,init.qvel,fill(zeros(10),17))
        @test_throws ArgumentError reset!(p.sim,zeros(36),init.qvel)
        @test_throws ArgumentError play!(p,tables,course;mode=:other)
        r = play!(p,tables,course)
        @test r.complete && r.crossed == r.obstacles == 1
        @test r.steps > 200 && r.lowest > 0.5
        # Clock playback consumes one command per reference transition.
        tiny = (name="tiny",frames=4,commands=[(1,4)],var"end"=course.end,boxes=course.boxes,
                obstacles=course.obstacles,qpos=course.qpos,qvel=course.qvel)
        @test play!(p,tables,tiny;mode=:clock).steps == 3
    finally
        close(p)
    end
    @test !isopen(p.sim)
    @test_throws ArgumentError sim_state(p.sim)
    @test_throws ArgumentError depth(p.sim,p.camera)
    close(p)
end
