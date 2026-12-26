using BimanualACT, Test

@testset "Analytic demonstrations" begin
    @test_throws ArgumentError expert_actions(NaN,0.5)
    @test_throws ArgumentError expert_actions(0.1,Inf)
    center = expert_actions(0.1,0.5)
    @test center isa Matrix{Float32}
    @test size(center) == (14,300)
    @test center == expert_actions(0.1,0.5)
    @test center[14,118] == 1 && center[14,130] == 0
    @test center[7,260] > 0.9 && center[7,275] == 0
    @test center[14,275] == 0 && center[14,280] == 1
    @test expert_actions(-1e-5,0.60001) == expert_actions(0.0,0.6)
    low = Float32[-3.14158,-1.85005,-1.76278,-3.14158,-1.8675,-3.14158,0]
    high = Float32[3.14158,1.25664,1.6057,3.14158,2.23402,3.14158,1]
    for x in (0.0,0.1,0.2), y in (0.4,0.5,0.6)
        a = expert_actions(x,y)
        @test all(repeat(low,2) .<= a .<= repeat(high,2))
        @test a[1:7,:] == center[1:7,:]
        @test a[:,200:end] == center[:,200:end]
    end

    if get(ENV,"ACT_REQUIRE_FULL","0") == "1" ||
       (get(ENV,"REPRODUCE_OFFLINE","0") != "1" && isfile(BimanualACT.library()))
        World() do e
            for seed in (2000,2001,2002,2003)
                reset!(e,seed)
                @test !left_holds(e)
                x, y = cube_pose(seed)[1:2]
                targets = expert_actions(x,y)
                rewards = Int[]
                holds = Bool[]
                for a in eachcol(targets)
                    push!(rewards,step!(e,a))
                    push!(holds,left_holds(e))
                end
                @test 2 in rewards[1:200]
                @test 4 in rewards[201:275]
                @test !holds[findfirst(==(4),rewards)]
                @test all(holds[291:300])
            end
        end
    end
end
