@testset "Training split and deployment" begin
    @test_throws ArgumentError demonstrations(1,4)
    data = demonstrations(3,4;seed=7)
    other = demonstrations(3,5;seed=8)
    @test data.mean == other.mean
    @test data.scale == other.scale
    @test data.X == other.X
    @test data.Y == other.Y
    @test all(x->x>=1f-3,data.scale)
    @test isempty(intersect(eachcol(data.X),eachcol(data.validX)))
    @test data.mean + data.scale .* data.Y[:,:,1] ≈ expert_actions(0.0,0.4)
    @test data.mean + data.scale .* data.Y[:,:,9] ≈ expert_actions(0.2,0.6)
    model = ScratchACT(5,300;width=8,heads=2,patch=30,seed=3,skip=false)
    @test_throws ArgumentError HandoffPolicy(model,data.mean,zero(data.scale))
    p = HandoffPolicy(model,data.mean,data.scale)
    train_epoch!(model,data.X,data.Y;batch_size=4)
    @test model.step == 3
    mktempdir() do dir
        for calibrated in (false,true)
            calibrated && fit_decoder!(model,data.X,data.Y)
            path = save_handoff(joinpath(dir,"deploy.zip"),p)
            q = load_handoff(path)
            @test haskey(q.model.params,:calibration) == calibrated
            @test !haskey(q.model.params,:skip)
            @test q.model.params == p.model.params
            @test ACT.handoff_actions(q,0.085,0.503) == ACT.handoff_actions(p,0.085,0.503)
            @test isfinite(prediction_mae(q,data.validX,data.validY))
        end
    end
end

@testset "Published scratch model" begin
    p = load_handoff()
    @test haskey(p.model.params,:calibration)
    @test !haskey(p.model.params,:skip)
    z = ZipArchives.ZipReader(read(joinpath(@__DIR__,"lerobot.zip")))
    rgb = reshape(ZipArchives.zip_readentry(z,"0.rgb"),3,640,480)
    a = plan(p,rgb)
    @test size(a) == (14,300)
    @test all(isfinite,a)
    @test all(x->0<=x<=1,a[[7,14],:])
    if get(ENV,"ACT_REQUIRE_FULL","0") == "1" ||
       (get(ENV,"REPRODUCE_OFFLINE","0") != "1" && isfile(ACT.library()))
        World() do env
            for seed in (1001,1045,1099)
                r = rollout(env,p,seed)
                @test length(r.actions) == length(r.rewards) == 300
                @test r.summary.first_success == findfirst(==(4),r.rewards)
                @test r.summary.success && r.summary.left_hold && r.summary.hold_steps>=10
            end
        end
    end
end
