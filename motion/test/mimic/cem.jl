include("../../scripts/mimic_refine.jl")

@testset "Cross-entropy refinement of a frozen residual policy" begin
    center, spread = M._cem_update(Float32[-1 3; 2 2], Float32[2,0.1], 0.2f0)
    @test center == [1,2]
    @test spread == Float32[2,0.2]

    task = S.GenCoordTask(2; action_scale=Float32[0.2,0.4])
    x = zeros(Float32, S.state_dim(task), 14)
    x[3:4,:] .= 1
    library = S.MotionLibrary([x,x[:,1:5]])
    env() = Spring(task,copy(x[:,1]))
    config = S.TrainingConfig(actor_hidden=(8,),wm_hidden=(8,),critic_hidden=(8,),
        goal_frames=2,goal_stride=1,latent_dim=3,replay_capacity=16)
    policy = M.deploy(M.Tracker(M.InstantTrack(), [env()], library; config))
    layer(p) = last(values(p.base.parameters.decoder))
    fill!(layer(policy).weight, 0)
    layer(policy).bias .= Float32[0.45,-0.20]
    initial = deepcopy(policy.base.parameters)
    score = M.evaluate_library!(env(),policy,library)
    run() = M.cem_refine!(env(),policy,library; generations=4, population=10,
        elites=3, sigma=0.04, limit=0.07, rng=MersenneTwister(314))
    result = run()
    @test result.before == score
    @test result.after.mean_return > score.mean_return
    @test result.after == M.evaluate_library!(env(),result.policy,library)
    @test issorted([r.mean_return for r in result.history])
    @test length(result.history) == 4
    @test result.history == run().history
    @test maximum(abs,result.offset) <= 0.07f0
    @test (layer(result.policy).bias .- layer(policy).bias) .* task.action_scale ≈ result.offset
    @test policy.base.parameters == initial
    @test result.policy.base.parameters.encoder == policy.base.parameters.encoder
    @test result.policy.base.sensor_moments.count == policy.base.sensor_moments.count == 0
    @test result.policy.base.goal_moments.average == policy.base.goal_moments.average
    @test result.policy.method == policy.method
    mktempdir() do dir
        restored = M.load_policy(M.save_policy(joinpath(dir,"refined.jls"),result.policy))
        @test M.evaluate_library!(env(),restored,library) == result.after
    end

    # With exact tracking at zero bias no sampled candidate can outperform the seed.
    fill!(layer(policy).bias, 0)
    retained = run()
    @test retained.before == retained.after
    @test iszero(retained.offset)
    @test retained.policy.base.parameters == policy.base.parameters
    for kwargs in ((; generations=0), (; elites=1), (; population=4), (; sigma=0),
                   (; limit=Inf), (; sigma=NaN), (; sigma=0.1, limit=0.01))
        @test_throws ArgumentError M.cem_refine!(env(),policy,library; kwargs...)
    end
    mismatch = S.MotionLibrary([x[1:end-1,:]])
    @test_throws DimensionMismatch M.cem_refine!(env(),policy,mismatch)
    @test_throws ArgumentError M.cem_refine!(Spring(S.GenCoordTask(2),x[:,1]),policy,library)
end

@testset "Held-out files in the refinement CLI" begin
    parse_args = MimicRefinement.options
    mktempdir() do dir
        a, b = [joinpath(dir,file) for file in ("a.npz","b.npz")]
        write(a,"training")
        write(b,"test")
        argv = ["model.xml","60","3",joinpath(dir,"out"),"policy.jls",a]
        @test isempty(parse_args(argv).tests)
        parsed = parse_args(vcat(["--test",b,"--seed","7","--model-order"],argv))
        @test parsed.seed == 7 && parsed.model_order && parsed.generations == 3
        @test parsed.tests == [b] && parsed.train == [a]
        for flags in (["--seed","-2"], ["--seed","1","--seed","2"], ["--unknown"], ["--test",a])
            @test_throws ErrorException parse_args(vcat(flags,argv))
        end
        write(b,"training")
        @test_throws "distinct" parse_args(vcat(["--test",b],argv))
        @test !ispath(argv[4])
    end
end
