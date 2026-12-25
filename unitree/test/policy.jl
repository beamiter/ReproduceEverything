@testset "Released policy archives" begin
    @test_throws ArgumentError U.weights_sha256(:unknown)
    mktempdir() do dir
        # File names are not evidence of which robot or tensor layout is inside.
        path = joinpath(dir,"h1.pt")
        bytes = read(U.policy_path(:g1))
        write(path,bytes)
        @test U.load_policy(path).robot === :g1
        bytes[end] ⊻= 0x01
        write(path,bytes)
        @test_throws ArgumentError U.load_policy(path)
    end
end

@testset "Independent recurrent policy streams" begin
    # First raw action from the released TorchScript model on a zero observation.
    first_action = (g1=-0.14128429f0,h1=0.05809275f0,h1_2=-0.10852878f0)
    for robot in U.ROBOTS
        path = U.policy_path(robot)
        @test bytes2hex(U.SHA.sha256(read(path))) == U.weights_sha256(robot)
        p = U.load_policy(path)
        @test p.robot === robot
        m,n = U.Memory(p),U.Memory(p)
        @test size(m.hidden) == size(m.cell) == (64,)
        @test eltype(m.hidden) == eltype(m.cell) == Float32
        obs = zeros(Float32,robot === :h1 ? 41 : 47)
        action = zeros(Float32,robot === :h1 ? 10 : 12)
        @test U.act!(action,m,p,obs) === action
        @test action[1] ≈ first_action[robot] atol=2f-6
        first_frame = copy(action)
        @test U.act!(action,m,p,obs) != first_frame
        @test all(iszero,n.hidden) && all(iszero,n.cell)
        @test U.act!(action,n,p,obs) == first_frame
        @test U.reset!(m) === m
        @test all(iszero,m.hidden) && all(iszero,m.cell)
        @test U.act!(action,m,p,obs) == first_frame

        # Use a second stream and a strided observation to exercise replay.
        frames = randn(MersenneTwister(7),Float32,5,length(obs))
        other = similar(action,Float64)
        for frame in eachrow(frames)
            @test U.act!(action,m,p,frame) == U.act!(other,n,p,Float64.(frame))
        end
        @test m.hidden == n.hidden && m.cell == n.cell
        @test_throws DimensionMismatch U.act!(action,m,p,obs[2:end])
        @test_throws DimensionMismatch U.act!(action[2:end],m,p,obs)
        obs[1] = NaN32
        @test_throws ArgumentError U.act!(action,m,p,obs)
        @test m.hidden == n.hidden && m.cell == n.cell
    end
    # The G1 and H1-2 shapes match, but their hidden states are unrelated.
    g1 = U.load_policy(U.policy_path(:g1))
    h12 = U.load_policy(U.policy_path(:h1_2))
    @test_throws ArgumentError U.act!(zeros(Float32,12),U.Memory(g1),h12,zeros(Float32,47))
end
