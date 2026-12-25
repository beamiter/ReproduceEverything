@testset "Ankle and hip feedback" begin
    p = StandingPolicy(zeros(29),zeros(93),fill(0.25,29),[2.,0.5,1.,0.1,3.,0.4,0.02])
    obs = zeros(93)
    neutral = standing_action(p,obs)
    @test neutral[[5,11]] == [0.08,0.08]
    @test count(!iszero,neutral) == 2
    obs[1:5] .= [0.01,-0.02,-1.0,0.03,0.04]
    obs[7] = 0.02
    obs[16] = 0.04
    obs[42] = 0.02
    obs[8] = 0.02
    obs[37] = -0.02
    a = standing_action(p,obs)
    @test a[1] ≈ (0.01+0.004)/0.25
    @test a[5] ≈ (0.02+2*0.03+0.5*0.05)/0.25
    @test a[6] ≈ (3*0.03+0.4*0.02)/0.25
    @test a[1:6] == a[7:12]
    @test iszero(p.base_action)
    history = zeros(Float32,93,10)
    history[:,end] .= obs
    @test policy_action(p,history,Float32[],0) ≈ a rtol=1e-6
    @test_throws ArgumentError policy_action(p,history,Float32[],1)
    @test_throws DimensionMismatch standing_action(p,obs[1:92])
    @test_throws DimensionMismatch policy_action(p,history[:,1:9],Float32[],0)
    restored = deserialize(IOBuffer((io=IOBuffer(); serialize(io,p); take!(io))))
    @test standing_action(restored,obs) == a
    obs[1] = 1.0
    @test standing_action(p,obs)[5] == 0.60/0.25
end

if get(ENV,"SVM_TRAIN_TEST","0") == "1"
    @testset "From zero feedback to a ten-second G1 stand" begin
        s = Simulator()
        try
            dir = joinpath(SVM.asset_root(),"php_g1_npz_split","train")
            path = first(filter(x->startswith(basename(x),"low_step__forward"),readdir(dir;join=true)))
            clip = load_clip(path,s.meta;variant=0)
            @test_throws ArgumentError fit_standing(s,load_clip(path,s.meta;variant=8))
            @test_throws ArgumentError fit_standing(s,clip;population=2)
            log = NamedTuple[]
            p = fit_standing(s,clip;record=r->push!(log,r))
            @test [r.iteration for r in log] == collect(0:3)
            @test iszero(first(log).gains)
            @test last(log).cost < first(log).cost
            @test all(>(0),diff([r.steps for r in log]))
            @test p.gains == last(log).gains
            for vx in (-0.08,0.0,0.08)
                v = copy(clip.qvel)
                v[1] = vx
                reset!(s,clip.qpos,v)
                lowest = Inf
                for _ in 1:500
                    apply!(s,standing_action(p,proprioception(s)))
                    lowest = min(lowest,sim_state(s).qpos[3])
                end
                q,v = sim_state(s)
                @test lowest > clip.qpos[3]-0.05
                @test norm(q[1:2]-clip.qpos[1:2]) < 0.08
                @test norm(v[1:2]) < 0.03
            end
        finally
            close(s)
        end
    end
end
