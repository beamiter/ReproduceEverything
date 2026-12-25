@testset "Command-driven gait phase and reset" begin
    scale = fill(0.5,29)
    standing = StandingPolicy(zeros(29),zeros(93),scale,[1.,0.5,1.,0.,1.,0.,0.])
    w = zeros(39)
    w[9],w[19] = 0.1,0.2
    z = zeros(29)
    obs = zeros(93)
    @test_throws DimensionMismatch GaitPolicy(standing,z,z,w[2:end])
    p = GaitPolicy(standing,z,z,w)
    @test_throws ArgumentError gait_action!(p,obs,2)
    @test_throws DimensionMismatch gait_action!(p,obs[2:end],1)
    @test_throws ArgumentError gait_action!(p,fill(NaN,93),1)
    @test p.age==0
    @test all(iszero(gait_action!(p,obs,1)) for _ in 1:36)
    first = gait_action!(p,obs,1)
    @test first[1] ≈ 0.2/15
    @test first[7] == -first[1]
    @test p.ramp==1 && p.phase>0
    for i in 1:29
        gait_action!(p,obs,1)
    end
    @test p.ramp==15
    snapshot = deserialize(IOBuffer((io=IOBuffer();serialize(io,p);take!(io))))
    for i in 1:15
        @test gait_action!(p,obs,0) == policy_action(snapshot,zeros(93,10),Float32[],0)
    end
    @test p.ramp==p.phase==0
    @test gait_action!(p,obs,1) == first
    reset!(p)
    @test p.ramp==p.age==p.phase==0
    @test iszero(gait_action!(p,obs,1))
    @test_throws ArgumentError fit_gait([],nothing,standing;generations=0)
    @test_throws ArgumentError fit_gait([],(variant=8,),standing)
end

@testset "Gait deployment JSON" begin
    rng = Xoshiro(194)
    s = StandingPolicy(randn(rng,29),randn(rng,93),rand(rng,29).+0.1,randn(rng,7))
    p = GaitPolicy(s,randn(rng,29),randn(rng,29),randn(rng,39))
    obs = randn(rng,93)
    for _ in 1:40
        gait_action!(p,obs,1)
    end
    mktempdir() do root
        file = joinpath(root,"export","gait.json")
        @test SVM.save_gait(file,p) == file
        @test p.age == 40 && p.ramp > 0
        raw = read(file)
        data = JSON3.read(raw)
        @test !any(k->haskey(data,k),(:phase,:ramp,:age))
        q = SVM.load_gait(file)
        @test q.age == q.phase == q.ramp == 0
        @test q.weights == p.weights && q.pose == p.pose && q.neutral == p.neutral
        @test q.standing.reference == s.reference && q.standing.gains == s.gains
        @test q.standing.scale == s.scale && q.standing.base_action == s.base_action
        r = SVM.load_gait(IOBuffer(raw))
        reset!(p)
        @test all(gait_action!(p,obs,c) == gait_action!(q,obs,c) == gait_action!(r,obs,c)
                  for c in [fill(1,55);fill(0,18)])
        from_json(x) = SVM.load_gait(IOBuffer(JSON3.write(x)))
        @test_throws ArgumentError from_json((;data...,format="unknown"))
        @test_throws ArgumentError from_json((;data...,weights=zeros(38)))
        @test_throws ArgumentError from_json((;data...,pose=fill(true,29)))
        @test_throws ArgumentError from_json((;data...,standing=(;data.standing...,scale=zeros(29))))
        @test_throws ArgumentError from_json((;data...,standing=(;data.standing...,gains=zeros(6))))
        p.weights[1] = NaN
        @test_throws ArgumentError SVM.save_gait(file,p)
        @test read(file) == raw
    end
end
