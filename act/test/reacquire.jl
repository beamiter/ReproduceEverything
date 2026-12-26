using BimanualACT, Test

@testset "Re-observation before grasp" begin
    A = BimanualACT
    p = load_handoff()
    rgb = fill(UInt8(50),3,640,480)
    blank = zeros(Float32,14,300)
    @test !A._reacquire!(blank,p,rgb)
    @test all(iszero,blank)
    @test_throws DimensionMismatch A._settled_cube(zeros(UInt8,3,480,640))

    # Rasterize the settled top face with a partially obscured right edge.
    # The reset depth would miss the far end of the workspace by ~8 mm.
    for (x,y) in ((0.0,0.6),(0.2,0.4),(0.1,0.51),(0.23,0.5))
        fill!(rgb,50)
        scale = 240/tan(deg2rad(39))/0.76
        u,v = 320+x*scale,240+(0.6-y)*scale
        for j in floor(Int,v)-9:ceil(Int,v)+9, i in floor(Int,u)-9:ceil(Int,u)+9
            i > u && abs(j-v) < 3 && continue
            n = count(((1,3),(3,7),(5,1),(7,5))) do (a,b)
                abs(i-1+a/8-u) < scale*0.02 && abs(j-1+b/8-v) < scale*0.02
            end
            rgb[1,i,j] += n*50
        end
        if x > 0.2
            @test !A._reacquire!(blank,p,rgb)
            @test all(iszero,blank)
        else
            xx,yy = A._settled_cube(rgb)
            @test hypot(xx-x,yy-y) < 0.0005
            original = zeros(Float32,14,300)
            @test A._reacquire!(original,p,rgb)
            expected = A.handoff_actions(p,xx,yy)
            @test all(iszero,original[:,1:30])
            @test original[:,45] == 0.5f0 .* expected[:,45]
            @test original[:,60:end] == expected[:,60:end]
        end
    end

    if get(ENV,"ACT_REQUIRE_FULL","0") == "1" ||
       (get(ENV,"REPRODUCE_OFFLINE","0") != "1" && isfile(A.library()))
        World() do env
            reset!(env,2003)
            before = pose(env)
            @test_throws ArgumentError A.move_cube!(env,(NaN,0.0))
            @test_throws ArgumentError A.move_cube!(env,(0.0,0.041))
            A.move_cube!(env,(-0.03,0.0))
            before[17] -= 0.03
            @test pose(env) == before

            # Same controls and physics through step 30, including the last
            # pre-perturbation pose. Exercise both axes and finger occlusion.
            for (seed,offset) in ((2003,(-0.03,0.0)), (2086,(0.0,-0.03)))
                once = recover_rollout(env,p,seed;offset,recover=false)
                again = recover_rollout(env,p,seed;offset)
                @test !once.replanned && again.replanned
                @test length(again.actions) == length(again.rewards) == 300
                @test length(again.poses) == 301
                @test again.actions[1:30] == once.actions[1:30]
                @test again.poses[1:31] == once.poses[1:31]
                @test again.actions[60] != once.actions[60]
                @test once.poses[32][17:18] ≈ once.poses[31][17:18] .+ collect(offset) atol=1e-6
                @test again.summary.success && again.summary.left_hold
                @test again.summary.first_success == findfirst(==(4),again.rewards)
            end
        end
    end
end
