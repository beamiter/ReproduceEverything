@testset "Unitree MuJoCo deployment scenes" begin
    root = ENV["UNITREE_ROOT"]
    # Python MuJoCo 3.3.7 on the original XMLs. Apply the YAML default
    # targets for ten PD substeps, up to the first policy observation.
    reference = (
        g1=(0.793,0.7906008645183167,[-6.42266415e-7,0.6749498579,-1.61997926e-6]),
        h1=(1.05,1.0477271647545143,[3.15759725e-5,0.2626434912,1.47140492e-6]),
        h1_2=(1.03,1.0275449243049433,[1.43884310e-4,0.8765535039,-1.62341237e-5]))
    @testset "$robot" for robot in U.ROBOTS
        height,z,omega = reference[robot]
        cfg = U.config(robot)
        s = U.Simulator(root,robot)
        try
            @test s.robot === robot
            @test U.sim_time(s) == 0
            @test !isempty(U.mj_version(s))
            initial = U.sim_state(s)
            @test initial.qpos isa Vector{Float64}
            @test initial.qvel isa Vector{Float64}
            @test initial.qpos == [0;0;height;1;0;0;0;zeros(cfg.n)]
            @test initial.qvel == zeros(6+cfg.n)
            @test_throws DimensionMismatch U.physics_step!(s,zeros(cfg.n+1))
            @test_throws DimensionMismatch U.physics_step!(s,zeros(cfg.n,1))
            @test_throws ArgumentError U.physics_step!(s,fill(NaN,cfg.n))
            @test U.sim_time(s) == 0

            tau = zeros(cfg.n)
            for i in 1:10
                x = U.sim_state(s)
                U.pd!(tau,cfg,cfg.default_angles,x.qpos,x.qvel)
                U.physics_step!(s,tau)
                @test U.sim_time(s) ≈ i*0.002
            end
            x = U.sim_state(s)
            @test x.qpos != initial.qpos && x.qvel != initial.qvel
            if U.mj_version(s) == "3.3.7"
                @test x.qpos[3] ≈ z atol=1e-8
                @test x.qvel[4:6] ≈ omega atol=1e-7
            end
            U.reset!(s)
            @test U.sim_time(s) == 0
            @test U.sim_state(s) == initial
            # A strided input must be copied before passing a C array.
            ctrl = randn(Xoshiro(13),Float32,2cfg.n)
            U.physics_step!(s,view(ctrl,1:2:2cfg.n))
            y = U.sim_state(s)
            U.reset!(s)
            U.physics_step!(s,Float64.(ctrl[1:2:end]))
            @test U.sim_state(s) == y
        finally
            close(s)
        end
        @test isnothing(close(s))
        @test_throws ArgumentError U.sim_time(s)
        @test_throws ArgumentError U.mj_version(s)
        @test_throws ArgumentError U.sim_state(s)
        @test_throws ArgumentError U.physics_step!(s,zeros(cfg.n))
        @test_throws ArgumentError U.reset!(s)
    end

    mktempdir() do dir
        path = U.scene_path(dir,:g1)
        @test_throws ArgumentError U.Simulator(dir,:g1)
        mkpath(dirname(path))
        write(path,"<mujoco>")
        @test_throws ErrorException U.Simulator(dir,:g1)
        write(path,"""<mujoco><worldbody><geom type="sphere" size="-1"/></worldbody></mujoco>""")
        @test_throws ErrorException U.Simulator(dir,:g1)
        write(path,"<mujoco/>")
        @test_throws ArgumentError U.Simulator(dir,:g1)
    end
end
