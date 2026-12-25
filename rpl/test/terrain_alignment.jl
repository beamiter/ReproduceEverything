# Only group 2 contains terrain. mj_ray handles heightfields and boxes,
# including scenes where several geoms lie under the same vertical ray.
function terrain_ray_height(s,x,y)
    distance = ccall(R._mj(s,:mj_ray),Cdouble,
        (Ptr{Cvoid},Ptr{Cvoid},Ptr{Cdouble},Ptr{Cdouble},Ptr{UInt8},UInt8,Cint,Ptr{Cint}),
        s.model,s.data,Float64[x,y,4],[0.,0.,-1.],UInt8[0,0,1,0,0,0],1,-1,C_NULL)
    return distance < 0 ? nothing : 4.0-distance
end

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
            if kind !== :stepping_stones_columns
                # Avoid casting directly on a heightfield triangle seam.
                points = [(i,j) for i in 2:9:159 for j in 4:7:159]
                height(i,j) = terrain_ray_height(sim,(i-81)/20+1e-8,(j-81)/20+2e-8)
                @test maximum(abs(height(i,j)-terrain.heights[i,j]) for (i,j) in points) < 3e-6
            end
        finally
            close(sim)
        end
    end
end

include("stone_geometry.jl")
