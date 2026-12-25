@testset "Training G1 dynamics and terrain coordinates" begin
    root = ENV["RPL_ROOT"]
    mass(s) = ccall(R._mj(s,:mj_getTotalmass),Cdouble,(Ptr{Cvoid},),s.model)
    # Both hand loads and the older torso stay intact in the deployed course.
    deployment = R.Simulator(root)
    try
        @test mass(deployment) ≈ 40.112942 atol=1e-6
        mktempdir() do dir
            invalid = joinpath(dir,"invalid.xml")
            write(invalid,"<mujoco>")
            @test_throws ErrorException R._compile_scene(deployment,invalid)
            write(invalid,"""<mujoco><worldbody><geom type="sphere" size="-1"/></worldbody></mujoco>""")
            @test_throws ErrorException R._compile_scene(deployment,invalid)
        end
        @test all(isfinite,R.sim_state(deployment))
    finally
        close(deployment)
    end
    @test deployment.lib == deployment.data == deployment.model == C_NULL

    # Probe the actual collision geometry directly. The world terrain is
    # geom 0 and a vertical ray avoids both the robot and the camera model.
    function ray_height(s,i,j)
        # Offset a few nanometres so a ray does not lie on a triangle seam.
        p = [(i-81)/20+1e-8,(j-81)/20+2e-8,4.0]
        dist = ccall(R._mj(s,:mj_rayHfield),Cdouble,
                     (Ptr{Cvoid},Ptr{Cvoid},Cint,Ptr{Cdouble},Ptr{Cdouble}),
                     s.model,s.data,0,p,[0.,0.,-1.])
        return 4.0 - dist
    end
    _, xml = R._scene(root,R.Terrain(:stairs_up;rng=Xoshiro(302)))
    @test occursin("cone=\"elliptic\"",xml) && occursin("impratio=\"10\"",xml)
    @test occursin("solref=\"0.01 1\"",xml)
    for kind in R.TERRAINS
        terrain = R.Terrain(kind;rng=Xoshiro(301),difficulty=0.5)
        sim = R.Simulator(root;terrain)
        try
            @test mass(sim) ≈ 33.341142 atol=1e-6
            torso = R.body_pose(sim,sim.ids.torso).position
            @test torso - R.body_pose(sim,sim.ids.pelvis).position ≈ [-0.0039635,0,0.044]
            points = [(i,j) for i in 2:9:159 for j in 4:7:159]
            error = maximum(abs(ray_height(sim,i,j)-terrain.heights[i,j]) for (i,j) in points)
            @test error < 3e-6
        finally
            close(sim)
        end
    end
end
