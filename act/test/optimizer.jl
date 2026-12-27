@testset "Full ACT AdamW across a checkpoint" begin
    # PyTorch 2.8 AdamW with two learning rates, decay 0.01 and global clip
    # 2.5. The first gradient is halved; the second is below the threshold.
    h,b = "action_head.bias","backbone.conv1.weight"
    w = ACT.Weights(h=>Float32[2,-1],b=>Float32[3])
    p = Policy(:random,w,ACT.Weights(),zeros(Float32,512,302))
    g = ACT.Weights(h=>Float32[3,4],b=>Float32[0])
    opt = ACTOptimizer()
    update!() = apply_gradient!(p,opt,g;lr=0.1,backbone_lr=0.02,clip=2.5,weight_decay=0.01)
    @test_throws ArgumentError apply_gradient!(p,opt,g;lr=1e-50)
    @test_throws ArgumentError apply_gradient!(p,opt,g;weight_decay=1e50)
    @test update!() == 5.0
    @test w[h] ≈ [1.898,-1.099] atol=3e-7
    @test only(w[b]) ≈ 2.9994 atol=3e-7
    @test opt.step == 1
    before = deepcopy((w,opt.m,opt.v))
    @test_throws ArgumentError apply_gradient!(p,opt,ACT.Weights(h=>g[h]))
    for (moment,bad) in ((opt.m,NaN32),(opt.v,-1f0),(opt.v,Inf32))
        moment[b][1] = bad
        @test_throws ArgumentError update!()
        moment[b][1] = 0
    end
    @test opt.step == 1 && (w,opt.m,opt.v) == before
    g[h] .= [-1,0]
    g[b] .= 2
    @test update!() ≈ sqrt(5)
    @test opt.step == 2
    @test w[h] ≈ [1.88164997,-1.16490686] atol=3e-7
    @test only(w[b]) ≈ 2.98391747 atol=3e-7
    @test opt.m[h] ≈ Float32[0.035,0.18]
    @test opt.v[h] ≈ Float32[0.00324775,0.003996]
    @test only(opt.m[b]) ≈ 0.2f0
    @test only(opt.v[b]) ≈ 0.004f0
end
