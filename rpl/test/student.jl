@testset "Front/back temporal depth, gating and split student" begin
    rng = MersenneTwister(42)
    s = R.random_student(rng)
    @test R.vision_mask(0f0).front ≈ 0.6899745f0
    @test R.vision_mask(-1f0).front == R.vision_mask(1f0).back == 0
    @test R.vision_mask(0.7f0).back > 0
    @test R.vision_mask(0.7f0,0.05f0).back == 0
    x = randn(rng,Float32,575,3)./10
    z = randn(rng,Float32,5184,3)./10
    v = Float32[1 0 -1;0 0 0]
    a = R.student_action(s,x,z,v)
    @test size(a)==(29,3)
    @test all(isfinite,a)
    for i in 1:3
        @test a[:,i] ≈ R.student_action(s,x[:,i],z[:,i],v[:,i]) atol=1f-5
    end
    altered = reshape(copy(z),1296,2,2,3)
    altered[:,2,:,1] .*= -1
    altered[:,1,:,3] .*= -1
    altered[:,1,1,2] .= 0
    b = R.student_action(s,x,reshape(altered,5184,:),v)
    @test a[:,[1,3]] == b[:,[1,3]]
    @test a[1:15,2] != b[1:15,2]
    @test a[16:29,:] == b[16:29,:]
    @test_throws DimensionMismatch R.student_action(s,x,z[1:end-1,:],v)
    @test_throws DimensionMismatch R.student_action(s,x,z,v[:,1:2])
    @test_throws ArgumentError R.student_action(s,x,z,fill(NaN32,2,3))
    @test_throws ArgumentError R.load_student(@__FILE__)
    @test_throws ArgumentError R.load_expert(@__FILE__)

    p = R.DepthPolicy(s)
    q = Float32[0,0,0.793,1,0,0,0,R.DEFAULT_ANGLES...,zeros(35)...]
    img = fill(0.5f0,48,27,2)
    @test_throws ArgumentError R.control!(p,q,R.Command())
    first = R.control!(p,q,R.Command(),img)
    @test first.targets ≈ R.DEFAULT_ANGLES .+ 0.25f0 .* first.action
    @test_throws ArgumentError R.control!(p,q,R.Command(),img)
    for i in 1:4
        R.control!(p,q,R.Command())
    end
    second = R.control!(p,q,R.Command(),2 .* img)
    @test second.obs.perception_obs == repeat(R.normalize_depth(img),2)
    R.reset_policy!(p)
    @test R.control!(p,q,R.Command(),img).action == first.action
end

@testset "Full DAgger gradient through both cameras and all attention blocks" begin
    rng = MersenneTwister(8)
    s = R.random_student(rng)
    d = R.DAgger(s;learning_rate=1f-5,warmup=0)
    x = randn(rng,Float32,575,4)./10
    z = randn(rng,Float32,5184,4)./10
    v = zeros(Float32,2,4)
    y = ones(Float32,29,4)
    before = deepcopy(s.params)
    loss() = R._imitation(R.student_action(s,x,z,v),y)
    start = loss()
    @test_throws ArgumentError R.distill!(d,x,z,v,y;minibatches=5)
    stats = R.distill!(d,x,z,v,y;epochs=1,minibatches=1,rng)
    @test stats.lower_grad_norm>0 && stats.upper_grad_norm>0
    @test stats.loss ≈ start
    @test loss() < start
    @test before.lower[end].w != s.params.lower[end].w
    @test before.upper[end].w != s.params.upper[end].w
    @test before.front[1].w != s.params.front[1].w
    @test before.back[1].w != s.params.back[1].w
    @test all(before.blocks[i].qkv.w != s.params.blocks[i].qkv.w for i in 1:4)
    @test R.dagger_rate(R.DAgger(s)) ≈ 1f-6
end

@testset "Episode-length curricula" begin
    c = R.Curriculum(:distill)
    R.advance!(c,211)
    @test (c.height,c.waist,c.upper)==(0.15f0,0.15f0,0.05f0)
    R.advance!(c,199)
    @test c.height == 0.125f0 && c.waist ≈ 0.1f0 && c.upper == 0
    @test c.penalty == c.randomization == 1
    e = R.Curriculum(:expert)
    R.advance!(e,210)
    @test e.height == 0.1f0 && e.upper == 0
    R.advance!(e,300)
    @test e.height ≈ 0.12f0 && e.penalty > 0.1f0
    @test_throws ArgumentError R.advance!(e,-1)
end

@testset "Reusable single-frame student and controller isolation" begin
    rng = Xoshiro(87)
    net = R.random_student(rng)
    ws = R.StudentWorkspace()
    x,z,u = (randn(rng,Float32,n) for n in (575,5184,575))
    dest = zeros(Float32,29)
    for (threshold,vx) in ((0.05f0,0.65f0),(0.2f0,-0.65f0),(0.2f0,0f0))
        model = R.Student(net.params,threshold)
        v = Float32[vx,0]
        @test R.student_action!(dest,ws,model,x,z,v;upper=u) === dest
        @test dest ≈ R.student_action(model,x,z,v;upper=u) atol=1f-5
    end
    v = zeros(Float32,2)
    # A reused workspace must observe an in-place model update, even for
    # identical camera frames and commands on consecutive inference calls.
    R.student_action!(dest,ws,net,x,z,v)
    original = copy(dest)
    net.params.front[3].b .+= 0.5f0
    R.student_action!(dest,ws,net,x,z,v)
    @test dest != original
    @test dest ≈ R.student_action(net,x,z,v) atol=1f-5
    @test_throws ArgumentError R.student_action!(dest,ws,net,x,z,[Inf32,0f0])
    @test_throws DimensionMismatch R.student_action!(dest,ws,net,x,z[2:end],v)
    @test_throws DimensionMismatch R.student_action!(zeros(30),ws,net,x,z,v)
    a,b = R.DepthPolicy(net),R.DepthPolicy(net)
    @test a.workspace.tokens !== b.workspace.tokens
    q = Float32[0,0,0.793,1,0,0,0,R.DEFAULT_ANGLES...,zeros(35)...]
    image = fill(1.05f0,48,27,2)
    previous = R.control!(a,q,R.Command(),image)
    first_action = copy(previous.action)
    for i in 1:10
        c = R.Command(;vx=0.15*i,stand=1)
        out = R.control!(a,q,c,i%5==0 ? image : nothing)
        @test out.action ≈ R.student_action(net,out.obs) atol=1f-5
    end
    @test previous.action == first_action
    @test R.control!(b,q,R.Command(),image).action == first_action
end
