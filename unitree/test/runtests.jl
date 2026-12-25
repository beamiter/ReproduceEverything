using Test, Random, LinearAlgebra, JSON3, UnitreeRLGym
const U = UnitreeRLGym
BLAS.set_num_threads(1)

include("../scripts/infer.jl")
include("../scripts/verify.jl")
include("../scripts/play.jl")
include("../scripts/evaluate.jl")
include("../scripts/paths.jl")

@testset "Unitree RL Gym" verbose=true begin
    include("control.jl")
    include("policy.jl")
    include("tracking.jl")

    @testset "Upstream CPU TorchScript sequences" begin
        report = UnitreeVerify.verify()
        @test Set(x.robot for x in report.models) == Set(U.ROBOTS)
        @test sum(x.frames for x in report.models) == 480
        @test sum(x.actions for x in report.models) == 5440
        for model in report.models
            for key in (:observation,:pd_torque,:decoded_target)
                @test model.max_abs[key] < 1e-7
            end
            for key in (:action,:hidden,:cell,:feedback_action,:feedback_observation,:target)
                @test model.max_abs[key] < 5e-5
            end
        end
    end

    @testset "Offline inference and episode boundaries" begin
        @test_throws ArgumentError U.policy_path(:go2)
        @test_throws ArgumentError U.scene_path(".",:other)
        @test_throws ArgumentError UnitreeInfer.inference(:g1;observations=[])
        for robot in U.ROBOTS
            c = U.Controller(robot)
            nominal = UnitreeInfer.inference(robot)
            obs = nominal.observation
            out = UnitreeInfer.inference(robot;observations=[obs,obs])
            @test out.frames[1].target == nominal.target
            @test out.frames[1].action == nominal.action != out.frames[2].action
            @test_throws DimensionMismatch UnitreeInfer.inference(robot;observations=[obs[2:end]])
            @test_throws ArgumentError UnitreeInfer.inference(robot;observations=[fill(Inf,length(obs))])
            q = [0.,0.,1.,1.,0.,0.,0.,c.cfg.default_angles...]
            v = zeros(c.cfg.n+6)
            U.update!(c,q,v)
            @test c.counter == 10 && c.action == nominal.action
            U.update!(c,q,v,(0.2,0.,-0.1))
            @test c.counter == 20 && c.observation[end-c.cfg.n-1:end-2] == nominal.action
            @test c.observation[7:9] == Float32[.4,0,-.025]
            U.reset!(c)
            @test c.counter == 0 && iszero(c.action) && iszero(c.observation)
            @test iszero(c.memory.cell) && iszero(c.memory.hidden)
            @test c.target == c.cfg.default_angles
            U.update!(c,q,v)
            @test c.action == nominal.action && c.target == nominal.target
        end
    end

    if haskey(ENV,"UNITREE_ROOT") && haskey(ENV,"MUJOCO_LIBRARY")
        include("simulator.jl")
        include("rollout.jl")
    end
end
