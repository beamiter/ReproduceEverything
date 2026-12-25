@testset "Unitree MuJoCo observation and PD conventions" begin
    @test_throws ArgumentError U.config(:unknown)
    # NumPy reference for one leg using the deployment YAMLs, q=i/17,
    # dq=i/19 and Float32 actions i/7. Joint angles are measured in radians.
    references = (
        g1=(q=Float32[-0.1,0,0,0.3,-0.2,0],
            tau=[-12.41618714446992,-4.832374735974675,-7.248562476491044,
                 30.292349029251668,-13.148164477879789,-6.177797349613888]),
        h1=(q=Float32[0,0,-0.1,0.3,-0.2],
            tau=[-3.5716494730336374,-7.143298946067275,-25.714949201411876,
                 40.67050046005485,-13.148164477879789]),
        h1_2=(q=Float32[0,-0.16,0,0.36,-0.2,0],
              tau=[-4.7534273675536225,-41.50685401985151,-14.26028284771893,
                   79.42680403691696,-13.148164477879789,-6.177797349613888]))
    @testset "$robot" for robot in U.ROBOTS
        cfg = U.config(robot)
        ref = references[robot]
        n = cfg.n
        @test cfg.robot === robot
        @test (n,cfg.nobs) == (robot === :h1 ? (10,41) : (12,47))
        @test cfg.dt == 0.002 && cfg.decimation == 10
        @test cfg.default_angles == repeat(ref.q,2)
        @test cfg.cmd_init == Float32[0.5,0,0]
        @test length(unique(cfg.joint_names)) == n
        @test cfg.joint_names[n÷2+1:end] == replace.(cfg.joint_names[1:n÷2],"left"=>"right")

        indices = repeat(1:n÷2,2)
        qpos = [2.; -3.; 0.8; 0.2; 0.4; -0.4; 0.8; indices ./ 17]
        qvel = [-1.; 5.; 8.; 0.25; -0.5; 1.5; indices ./ 19]
        previous = Float32.(1:n) ./ 8
        obs = zeros(Float32,cfg.nobs)
        @test U.observe!(obs,cfg,qpos,qvel,previous,(0.8,-0.25,1.2),10) === obs
        @test obs[1:9] == Float32[0.0625,-0.125,0.375,-0.8,0.48,-0.36,1.6,-0.5,0.3]
        @test obs[10:9+n] == Float32.(qpos[8:end] .- repeat(ref.q,2))
        @test obs[10+n:9+2n] == Float32.(qvel[7:end] .* 0.05)
        @test obs[10+2n:9+3n] == previous
        @test obs[end-1:end] == Float32[0.15643446,0.98768836]
        qpos[4:7] .*= -1
        U.observe!(obs,cfg,qpos,qvel,previous,cfg.cmd_init,400)
        @test obs[4:9] == Float32[-0.8,0.48,-0.36,1,0,0]
        @test obs[end-1:end] == Float32[0,1]

        action = Float32.(indices) ./ 7
        target = zeros(Float32,n)
        tau = zeros(n)
        @test U.targets!(target,cfg,action) === target
        @test target == action .* 0.25f0 .+ repeat(ref.q,2)
        @test U.pd!(tau,cfg,target,qpos,qvel) === tau
        @test tau ≈ repeat(ref.tau,2) atol=1e-12 rtol=0
        U.targets!(target,cfg,fill(8f0,n))
        U.pd!(tau,cfg,target,qpos,qvel)
        @test maximum(tau) > 200 # actuator limits are applied by MuJoCo

        @test_throws DimensionMismatch U.observe!(obs,cfg,qpos,qvel,previous,(0,0),10)
        @test_throws DimensionMismatch U.observe!(obs,cfg,qpos,qvel,target[2:end],cfg.cmd_init,10)
        @test_throws ArgumentError U.observe!(obs,cfg,qpos,qvel,previous,(0,NaN,0),10)
        @test_throws ArgumentError U.observe!(obs,cfg,qpos,qvel,previous,cfg.cmd_init,-1)
        @test_throws ArgumentError U.targets!(target,cfg,fill(Inf,n))
        @test_throws DimensionMismatch U.pd!(tau,cfg,target,qpos,qvel[2:end])
        @test_throws ArgumentError U.pd!(tau,cfg,target,fill(NaN,n+7),qvel)
    end
end
