if isfile(joinpath(SVM.asset_root(), "model.mjb"))
    @testset "G1 body kinematics against MuJoCo" begin
        sim = Simulator()
        try
            task = training_task(sim)
            @test (task.joints, task.dt, task.decimation) == (29, 0.02f0, 4)
            @test length(task.skeleton.tracked_bodies) == 14
            @test task.joint_lower[1] ≈ -2.5307f0 + 0.05f0 * (2.8798f0 + 2.5307f0)
            @test task.joint_upper[6] ≈ 0.9f0 * 0.2618f0
            cases = SVM.JSON3.read(read(joinpath(SVM.asset_root(), "parity.json"))).cases
            for case in cases
                reset!(sim, case.qpos, case.qvel, case.boxes)
                q, v = sim_state(sim)
                GC.@preserve sim begin
                    p = copy(SVM._buffer(sim.data, SVM._DATA.xpos, (3,48)))
                    quat = copy(SVM._buffer(sim.data, 160848, (4,48))) # mjData.xquat
                    R = SVM._buffer(sim.data, SVM._DATA.xmat, (9,48))
                    omega = reshape(R[:,sim.meta.root_body+1],3,3)' * v[4:6]
                end
                state = reshape(Float32.([q; v[1:3]; omega; v[7:end]]), :, 1)
                fk = SVM.body_kinematics(task, state)
                for (k, id) in pairs(task.skeleton.tracked_bodies)
                    body = id + sim.meta.root_body - 1
                    vel = zeros(6)
                    # mjOBJ_XBODY (2) measures the body origin, not the center of mass.
                    GC.@preserve sim ccall(SVM._mj(sim, :mj_objectVelocity), Cvoid,
                        (Ptr{Cvoid},Ptr{Cvoid},Cint,Cint,Ptr{Cdouble},Cint),
                        sim.model,sim.data,2,body,vel,0)
                    @test fk.position[:,1,k] ≈ p[:,body+1] atol=1e-5
                    @test fk.quaternion[:,1,k] ≈ quat[:,body+1] atol=2e-6
                    @test fk.linear_velocity[:,1,k] ≈ vel[4:6] atol=2e-5
                    @test fk.angular_velocity[:,1,k] ≈ vel[1:3] atol=2e-5
                end
            end
        finally
            close(sim)
        end
        @test_throws ArgumentError training_task(sim)
    end
end
