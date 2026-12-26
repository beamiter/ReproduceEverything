@testset "Frames, motion stores and kinematics" begin
    @test length(MN_WALK) == length(MN_DANCE) == 501
    @test [l.name for l in MimicNow.LINKS] == G1_JOINT_NAMES
    @test all(j -> MimicNow.LINKS[j].parent <= j,1:29)
    @test length(MimicNow.TRACKED)==14
    box = (center=[.2,.1,.3],half=[.4,.5,.3],yaw=.4)
    @test occursin("box1",MimicNow._box_geom(1,box))
    @test_throws ArgumentError MimicNow._box_geom(1,(;box...,yaw=NaN))
    for s in MN_DANCE[1:100:end]
        @test state_row(from_mujoco(to_mujoco(s))) ≈ state_row(s) atol=1e-12
        @test reference_state(state_row(s)) == s
        body = tracked_bodies(s)
        @test body[1].p==s.p && body[1].w==s.w
        @test all(b->isapprox(det(b.R),1;atol=1e-8),body)
        # Instantaneous link velocities at nonzero root rotation, in world coordinates.
        eps = 1e-7
        t = (;s...,p=s.p+eps*s.v,R=MimicNow._so3exp(eps*s.w)*s.R,q=s.q+eps*s.qd)
        other = tracked_bodies(t)
        @test all(i -> norm((other[i].p-body[i].p)/eps-body[i].v)<2e-5,1:14)
    end
    @test_throws ArgumentError from_mujoco(zeros(71))
    @test_throws ArgumentError reference_state(zeros(76))
    @test_throws DimensionMismatch reference_state(zeros(71))
    s = MN_WALK[1]
    a = zeros(29)
    z = tracking_reward(s,s,a,a)
    @test z.reward ≈ .10 atol=1e-6
    @test z.body_rmse < 1e-8
    @test !z.failed
    @test soft_termination(s,s) < .001
    t = (;s...,p=s.p+[1.,1.,0.])
    offset = tracking_reward(t,s,a,a)
    @test offset.body_rmse < 1e-8 && offset.root ≈ 2
    @test tracking_reward((;s...,p=s.p+[0.,0.,.26]),s,a,a).failed
    @test tracking_reward(s,s,ones(29),a).reward ≈ z.reward-.058

    mktempdir() do root
        path = joinpath(root,"trace.jsonl")
        clip = MN_DANCE[1:5]
        write(path,join([JSON3.write((x=to_mujoco(x),)) for x in clip],"\n"))
        @test stack(state_row,load_motion(path)) ≈ stack(state_row,clip)
        # Mimic NumPy's C-order float32 layout without a Python dependency.
        meta = (num_frames=5,motions=[(name="a",resampled_frames=3),(name="b",resampled_frames=2)])
        write(joinpath(root,"library.json"),JSON3.write(meta))
        open(joinpath(root,"states.npy"),"w") do io
            s = "{'descr': '<f4', 'fortran_order': False, 'shape': (5, 76), }"
            header = rpad(s,117)*"\n"
            write(io,0x93,"NUMPY",0x01,0x00,htol(UInt16(sizeof(header))),header)
            write(io,htol.(Float32.(stack(state_row,clip))))
        end
        @test stack(state_row,load_store(root,"b")) ≈ stack(state_row,clip[4:5]) atol=1e-5
        store = MotionStore(root)
        @test length(store)==2
        @test store[2]==store["b"]
        @test length(load_motion(root;clip=1))==3
        @test_throws BoundsError store[3]
        write(joinpath(root,"library.json"),JSON3.write((;meta...,control_fps=60)))
        @test_throws ArgumentError MotionStore(root)
        write(joinpath(root,"library.json"),JSON3.write(meta))
        @test_throws ArgumentError load_store(root,"missing")
        open(io->write(io,"corrupt"),joinpath(root,"states.npy"),"a")
        @test_throws ArgumentError load_store(root,2)
    end
end

@testset "Local increments, integration, fit and gradients" begin
    for j in (1,20,78,124,198)
        s,t = MN_DANCE[j:j+1]
        d = world_target(s,t)
        @test length(d)==70
        @test state_row(integrate_world(s,d)) ≈ state_row(t) atol=1e-9
        @test length(world_input(s,zeros(29)))==133
        Q = MimicNow._so3exp([0.,0.,.9])
        rotated(x) = (;x...,p=Q*x.p+[7.,2.,0.],R=Q*x.R,v=Q*x.v,w=Q*x.w)
        @test world_target(rotated(s),rotated(t)) ≈ d atol=1e-9
        @test world_input(rotated(s),zeros(29)) ≈ world_input(s,zeros(29)) atol=1e-9
    end
    r = (;states=MN_DANCE[1:40],actions=[s.q for s in MN_DANCE[1:39]])
    m,stats = fit_world([r];hidden=(24,12),batch=16,steps=100,rng=Xoshiro(12))
    @test 0 < stats.after < stats.before
    @test_throws ArgumentError fit_world([])
    @test_throws DimensionMismatch integrate_world(first(MN_WALK),zeros(71))
    rng = Xoshiro(7)
    x,y = randn(rng,Float32,133,9),randn(rng,Float32,70,9)
    loss,grad = MimicNow._world_loss_grad(m,x,y)
    @test isfinite(loss)
    for (param,g) in zip(MimicNow._world_params(m),grad)
        index = argmax(abs.(g))
        v = param[index]
        δ = .002f0
        param[index] = v+δ
        plus = first(MimicNow._world_loss_grad(m,x,y))
        param[index] = v-δ
        minus = first(MimicNow._world_loss_grad(m,x,y))
        param[index] = v
        @test (plus-minus)/(2δ) ≈ g[index] atol=1e-4 rtol=1e-2
    end
    mktempdir() do dir
        path = joinpath(dir,"world.npz")
        save_world(path,m)
        loaded = load_world(path)
        @test state_row(predict(m,r.states[1],r.actions[1])) ≈
              state_row(predict(loaded,r.states[1],r.actions[1])) atol=1e-6
    end
end

if haskey(ENV,"MIMICNOW_WORLD")
    @testset "PyTorch multi-step model" begin
        path = ENV["MIMICNOW_WORLD"]
        m = load_world(path)
        samples = npzread(path)
        for i in axes(samples["sample_states"],1)
            s = reference_state(samples["sample_states"][i,:])
            p = predict(m,s,samples["sample_actions"][i,:])
            @test maximum(abs,state_row(p)-samples["sample_next"][i,:]) < 2e-5
        end
    end
end
