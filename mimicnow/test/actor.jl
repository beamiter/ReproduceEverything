using NPZ
include(joinpath(@__DIR__, "..", "scripts", "check_seeds.jl"))

@testset "MimicNow observation, goals and reflection" begin
    @test length(unique(G1_JOINT_NAMES)) == 29
    @test G1_JOINT_NAMES[[1, 16, 29]] == ["left_hip_pitch_joint", "left_shoulder_pitch_joint", "right_wrist_yaw_joint"]
    @test mirror_action(DEFAULT_Q) == DEFAULT_Q
    @test ACTION_SCALE ≈ 0.25 .* EFFORT_LIMIT ./ KP
    @test VELOCITY_LIMIT[[1, 2, 5, 29]] == [32, 20, 37, 22]
    @test KD ≈ 4sqrt.(ARMATURE .* KP)
    @test action_target(zeros(29)) == DEFAULT_Q
    @test action_target(ones(29); offset=ones(29)) ≈ DEFAULT_Q .+ 1 .+ ACTION_SCALE

    R = Float32[0 -1 0; 1 0 0; 0 0 1]
    s = (p=zeros(3), R=R, v=[1,2,3], w=[4,5,6], q=DEFAULT_Q, qd=collect(1:29))
    s2 = merge(s, (; p=[2,3,4]))
    prev = Float32.(1:29)
    obs = actor_observation(s, prev, R; offset=fill(.01, 29))
    @test obs[1:29] == fill(-.01f0, 29)
    @test obs[30:58] == s.qd
    @test obs[59:64] == [5, -4, 6, 0, 0, -1]
    @test obs[65:93] == prev
    @test obs[94:99] == [1,0,0,1,0,0]
    @test mirror_action(prev)[[1,2,13,14,15,29]] == [7,-8,-13,-14,15,-22]
    @test mirror_observation(obs)[59:64] == [-5, -4, -6, 0, 0, -1]
    @test mirror_observation(mirror_observation(obs)) == obs
    goal = actor_goal([s,s2], 1)
    @test length(goal) == 730
    @test goal[1:15] == [3,-2,4, 1,0,0,1,0,0, 2,-1,3, 5,-4,6]
    @test goal[16:44] == DEFAULT_Q
    @test goal[45:73] == 0.1f0 .* s.qd
    @test all(==(goal[1:73]), eachcol(reshape(goal, 73, :)))
    @test mirror_goal(mirror_goal(goal)) == goal
    @test mirror_goal(goal)[1:15] == [3,2,4, 1,0,0,1,0,0, 2,1,3, -5,-4,-6]
    @test actor_goal([s,s2], 2; K=1)[1:3] == zeros(3)
    @test_throws ArgumentError actor_goal([s], 1; K=0)
    @test_throws BoundsError actor_goal([s], 0)
    @test_throws DimensionMismatch mirror_goal(zeros(74))
    @test_throws DimensionMismatch actor_observation(s, zeros(28), R)
    @test_throws ArgumentError action_target(fill(NaN,29))

    hist = push!(ActorHistory(), obs)
    @test hist.data == repeat(obs, 1, 10)
    for i in 1:11
        push!(hist, fill(i, 99))
    end
    @test hist.data == repeat((2:11)', 99, 1)
    empty!(hist)
    @test !hist.initialized
    @test push!(hist, obs).data == repeat(obs, 1, 10)
    # Zero residual for a reduced-width network isolates the reference PD term.
    net(n, m) = ntuple(i -> MimicNow._ActorLayer(zeros(Float32, i==5 ? m : 1, i==1 ? n : 1),
                                                zeros(Float32, i==5 ? m : 1)), 5)
    actor = MimicActor(-1, net(730,32), net(1022,29), zeros(99), ones(99), zeros(730), ones(730))
    @test actor_action(actor, hist, goal) ≈ 0.25 .* KD ./ KP .* s.qd ./ ACTION_SCALE rtol=1e-6
    @test_throws DimensionMismatch actor_action(actor, hist, zeros(73))
    @test_throws ArgumentError actor_action(actor, ActorHistory(), goal)
    mktemp() do path, io
        write(io, "unrecognized weights")
        close(io)
        @test_throws ArgumentError load_actor(path)
    end
end

@testset "Released MimicNow actor" begin
    path = get(ENV, "MIMICNOW_ACTOR", "")
    oracle_path = get(ENV, "MIMICNOW_ORACLE", endswith(path, ".npz") ? path : "")
    if !isempty(path) || !isempty(oracle_path)
        model = load_actor(isempty(path) ? oracle_path : path)
        hist = reshape(sin.(Float32.(1:990)), 99, 10)
        goal = cos.(Float32.(1:730))
        act = actor_action(model, hist, goal)
        @test all(isfinite, act)
        @test mirror_action(act) ≈ actor_action(model, mirror_observation(hist), mirror_goal(goal)) atol=1e-6
        if !isempty(oracle_path)
            oracle = npzread(oracle_path)
            @test model.seed == only(oracle["seed"])
            for (net, prefix) in ((model.enc,"enc"), (model.dec,"dec")), (i, layer) in enumerate(net)
                @test layer.weight == oracle["$prefix.$(2i-2).weight"]
                @test layer.bias == oracle["$prefix.$(2i-2).bias"]
            end
            if haskey(oracle, "oracle_action")
                frames, errors = verify_actor_oracle(model, oracle)
                @info "CPU oracle max abs error (observation, goal, action, PD target)" frames errors
                @test frames == 23
                @test errors[1] < 2e-6
                @test errors[2] < 2e-6
                @test errors[3] < 2e-5
                @test errors[4] < 2e-5
            elseif haskey(ENV, "MIMICNOW_ORACLE")
                error("re-run convert_actor.py with --upstream to generate oracle samples")
            end
        end
    end
end
