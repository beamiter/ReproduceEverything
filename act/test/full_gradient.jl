# validation/full_gradient.py records the norm and one signed extremum per tensor.
function check_full_gradient()
    p = load_policy(:lerobot)
    z = ZipArchives.ZipReader(read(joinpath(@__DIR__,"lerobot.zip")))
    r = JSON3.read(String(ZipArchives.zip_readentry(z,"trace.json")))
    rgb = reshape(ZipArchives.zip_readentry(z,"0.rgb"),3,640,480)
    q = Float32.(r.chunks[1].state)
    a = Float32.(reduce(hcat,r.chunks[2].actions))
    @test_throws ArgumentError full_gradient(p,rgb,q,a;valid_steps=0)
    @test_throws ArgumentError full_gradient(p,rgb,q,a;beta=-1)
    g = full_gradient(p,rgb,q,a;noise=Float32.(TRAIN.lerobot.noise),valid_steps=83)
    py = JSON3.read(read(joinpath(@__DIR__,"full_gradient.json"),String))
    @test length(py) == length(g.grad) == 153
    @test g.total ≈ TRAIN.lerobot.total atol=1e-4
    @test sum(length,values(g.grad)) == 51_613_582
    for (key,d) in g.grad
        ref = py[Symbol(key)]
        @test size(d) == size(p.w[key])
        @test norm(d) ≈ ref.norm rtol=0.01 atol=3e-5
        @test d[ref.index] ≈ ref.value rtol=0.01 atol=3e-5
    end
    @test_throws ArgumentError random_policy(10;state_std=zeros(14))
    fresh = random_policy(17)
    @test keys(fresh.w) == keys(p.w)
    @test all(k->size(fresh.w[k]) == size(p.w[k]),keys(p.w))
    opt = ACTOptimizer()
    old = copy(p.w["backbone.conv1.weight"])
    oldpos = copy(p.positions)
    @test_throws ArgumentError apply_gradient!(p,opt,g.grad;lr=0)
    @test apply_gradient!(p,opt,g.grad)>0
    @test opt.step == 1
    @test old != p.w["backbone.conv1.weight"]
    @test oldpos[:,1:2] != p.positions[:,1:2] == p.w["encoder_1d_feature_pos_embed.weight"]
    @test oldpos[:,3:end] == p.positions[:,3:end]
end

@testset "Full ACT vs PyTorch backward and AdamW" begin
    check_full_gradient()
end
