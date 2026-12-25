@testset "FALCON force scheduling and effort margins" begin
    @test_throws ArgumentError R.ForceManager(preset=:unknown)
    for (preset,step,low) in ((:expert,0.02f0,-60),(:distill,0.05f0,-100))
        m = R.ForceManager(;preset,rng=Xoshiro(14))
        @test m.scale == 0.1f0
        @test 150 <= m.duration <= 250 && all(x -> 0 <= x <= 1,m.phase)
        @test 0 <= m.z_weight <= 1 && all(x -> 0 <= x <= 1,m.ratio)
        fixed, phase = (m.ratio,m.z_weight), m.phase
        R.reset_forces!(m;episode_length=211)
        @test m.scale == 0.1f0 + step
        @test (m.ratio,m.z_weight) == fixed && m.phase != phase
        for n in (nothing,200,210)
            R.reset_forces!(m;episode_length=n)
            @test m.scale == 0.1f0 + step
        end
        @test R.reset_forces!(m;episode_length=199).scale ≈ 0.1f0
        @test_throws ArgumentError R.reset_forces!(m;episode_length=-1)
        for (n,expected) in ((300,1),(10,0))
            for _ in 1:60
                R.reset_forces!(m;episode_length=n)
            end
            @test m.scale == expected
        end

        m.z_weight = 0.5f0
        jac = zeros(35,3)
        jac[22,3],jac[27,3],jac[29,3] = 0.24,-0.49,0.49
        @test R._vertical_budget(m,jac,16:22) ≈ 5   # left wrist: 5 / (.49+.01) × .5
        @test R._vertical_budget(m,jac,23:29) ≈ 25  # right shoulder
        m.phase, m.muted = (0f0,1f0), (false,false)
        @test R._vertical_load(m,1,150,0.5,0.125) == low/2 + 0.125
        @test R._vertical_load(m,2,150,1,0.125) == 5
        @test R._vertical_load(m,1,150,0,0.125) == 0.125
        m.muted = (true,false)
        @test iszero(R._vertical_load(m,1,150,1,0.125))
    end
end

if haskey(ENV,"RPL_ROOT") && haskey(ENV,"MUJOCO_LIBRARY")
    @testset "G1 hand wrench equivalence" begin
        s = R.Simulator(ENV["RPL_ROOT"])
        try
            x = R._qv(s)
            x[4:7] .= (cos(0.15),sin(0.15),0,0)
            x[23],x[30] = 0.7,-0.3
            R._set_state!(s,x,6)
            R._forward!(s)
            m = R.ForceManager(rng=Xoshiro(17))
            m.z_weight, m.phase, m.muted = 0.2f0, (0f0,0f0), (false,false)
            cmd = R.Command(stand=1,vx=0.5)
            @test_throws ArgumentError R.hand_forces!(m,s,cmd;scale=NaN)
            @test_throws ArgumentError R.hand_torques(m,s,zeros(2,3))
            rng = copy(m.rng)
            forces = R.hand_forces!(m,s,cmd;scale=1)
            torques = R.hand_torques(m,s,forces)
            @test all(iszero,forces[1:2,:])
            @test m.base ≈ transpose(R.body_pose(s,s.ids.pelvis).rotation)*forces rtol=1e-6
            # Use MuJoCo's point-force projection as an independent check
            # on both the z Jacobian and the compensated wrist moments.
            function project(id,p,f)
                q = zeros(35)
                ccall(R._mj(s,:mj_applyFT),Cvoid,
                      (Ptr{Cvoid},Ptr{Cvoid},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Cint,Ptr{Cdouble}),
                      s.model,s.data,f,C_NULL,p,id,q)
                return q
            end
            for (i,id) in pairs(s.ids.hands)
                wrist = R.body_pose(s,id)
                jz = project(id,wrist.position,[0.,0.,1.])
                arm = i == 1 ? (16:22) : (23:29)
                limit = minimum(R.MOTOR_EFFORT[arm] ./ (abs.(jz[6 .+ arm]) .+ 0.01))
                @test forces[3,i] ≈ -min(60,m.z_weight*limit) + rand(rng,Float32)
                p = wrist.position + wrist.rotation*[0.18,-0.025,0]*m.ratio[i]
                jp,jr = zeros(35,3),zeros(35,3)
                ccall(R._mj(s,:mj_jacBodyCom),Cvoid,
                      (Ptr{Cvoid},Ptr{Cvoid},Ptr{Cdouble},Ptr{Cdouble},Cint),
                      s.model,s.data,jp,jr,id)
                @test jp*forces[:,i] + jr*torques[:,i] ≈ project(id,p,forces[:,i]) atol=1e-11
            end
            @test all(isfinite,R.sim_step!(s,zeros(29);forces,torques))
            @test s.forces[:,collect(s.ids.hands) .+ 1] == vcat(forces,torques)
        finally
            close(s)
        end
    end
end
