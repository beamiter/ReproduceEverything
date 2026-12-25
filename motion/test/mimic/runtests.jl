module MimicTests

using Test, Random, Statistics, MotionControl
import Zygote
const M = Mimic
const S = SuperMimic

@testset "Lux/XLA training and independent release evaluation" begin
    withenv("JAX_PYTHON"=>"jax-runtime", "NABLA_PYTHON"=>"nabla-runtime",
            "FAST_PYTHON"=>"fast-runtime", "TORCH_PYTHON"=>"torch-runtime") do
        for m in M.XLA.METHODS
            c = M.XLA.command(m, "official sources", "kernels", "new run"; seed=42)
            expected = m === :nablamimic ? "nabla-runtime" :
                m in (:xsoma2, :xmimic2) ? "fast-runtime" : "jax-runtime"
            evaluator = m === :nablamimic ? "nabla-runtime" :
                m in (:instanttrack, :blinkmimic) ? "torch-runtime" : "jax-runtime"
            @test c.train.exec[1] == expected
            @test c.train.exec[3:end] == [string(m), abspath("official sources"),
                abspath("kernels"), abspath("new run"), "--seed", "42"]
            @test c.evaluate.exec[1] == c.report.exec[1] == evaluator
            @test c.evaluate.exec[end] == c.report.exec[end] == abspath("new run")
            @test all(isfile(cmd.exec[2]) for cmd in c)
        end
    end
    args = ("sources", "kernels", "run")
    @test M.DeltaMimic === M.NablaMimic
    @test M.DeltaMimic().name === :nablamimic
    @test M.XLA.runtimes(:deltamimic) == M.XLA.runtimes(:nablamimic)
    @test M.XLA.command(:deltamimic, args...; iterations=24000) ==
          M.XLA.command(:nablamimic, args...; iterations=24000)
    @test_throws ArgumentError M.XLA.command(:deltamimic, args...; minutes=1)
    mktempdir() do d
        batch = ("sources", "kernels", joinpath(d, "new batch"))
        for seeds in (1:0, -1:2, 0:2^32)
            @test_throws ArgumentError M.XLA.train_seeds(:xsoma, batch..., seeds)
        end
        @test_throws ArgumentError M.XLA.train_seeds(:deltamimic, batch..., 1:3; seed=1)
        @test_throws ArgumentError M.XLA.train_seeds(:deltamimic, batch..., 1:3; minutes=1)
        @test_throws ArgumentError M.XLA.train_seeds(:xsoma, "sources", "kernels", d, 0:1)
        @test isempty(readdir(d))
    end
    @test M.XLA.command(:xsoma, args...; minutes=0.5).train.exec[end-1:end] == ["--minutes", "0.5"]
    @test M.XLA.command(:blinkmimic, args...; iterations=3500).train.exec[end] == "3500"
    @test M.XLA.command(:xmimic, args...; njmax=500).train.exec[end-1:end] == ["--njmax", "500"]
    @test M.XLA.command(:instanttrack, args...; protocol=:main, minutes=30).train.exec[end-3:end] ==
          ["--protocol", "main", "--minutes", "30"]
    @test M.XLA.command(:instanttrack, args...; protocol=:fine).train.exec[end-1:end] == ["--protocol", "fine"]
    @test M.XLA.command(:blinkmimic, args...; protocol=:fine).train.exec[end] == "fine"
    @test M.XLA.command(:blinkmimic, args...; protocol=:aot).train.exec[end] == "aot"
    @test M.XLA.command(:instanttrack, args...; protocol=:aot).train.exec[end] == "aot"
    @test_throws ArgumentError M.XLA.command(:xmimic, args...; protocol=:aot)
    @test_throws ArgumentError M.XLA.command(:blinkmimic, args...; protocol=:main)
    @test_throws ArgumentError M.XLA.command(:instanttrack, args...; protocol=:unknown)
    @test_throws ArgumentError M.XLA.command(:instanttrack, args...; protocol=:main, iterations=10)
    @test M.XLA.command(:xsoma, args...; protocol=:matched).train.exec[end] == "matched"
    @test M.XLA.command(:xsoma2, args...; protocol=:strict).train.exec[end] == "strict"
    @test_throws ArgumentError M.XLA.command(:xsoma, args...; protocol=:strict)
    @test_throws ArgumentError M.XLA.command(:xsoma2, args...; protocol=:matched)
    @test_throws ArgumentError M.XLA.command(:xmimic2, args...; njmax=500)
    @test_throws ArgumentError M.XLA.command(:unknown, args...)
    @test_throws ArgumentError M.XLA.command(:instanttrack, args...; seed=-1)
    @test_throws ArgumentError M.XLA.command(:xmimic, args...; minutes=Inf)
    @test_throws ArgumentError M.XLA.command(:xmimic, args...; minutes=1, iterations=10)
    @test_throws ArgumentError M.XLA.command(:xsoma2, args...; iterations=1)
    @test_throws ArgumentError M.XLA.command(:nablamimic, args...; minutes=1)
    @test_throws ArgumentError M.XLA.train(:xsoma, "sources", "kernels", @__DIR__)
end

@testset "Muon, Adam and deployment EMA" begin
    g = Float32[1 2 1; -3 1 0]
    @test M.polar_update(g) ≈ M.polar_update(copy(g'))'
    @test M.polar_update(g) ≈ M.polar_update(2f0 .* g)
    @test iszero(M.polar_update(zero(g)))
    p = (input=(weight=copy(g),), mid=(weight=copy(g),), output=(weight=copy(g),))
    opt = M.MuonAdam(p)
    @test p.mid.weight in opt.hidden
    @test !(p.input.weight in opt.hidden)
    old = deepcopy(p)
    M.update!(opt, p, deepcopy(p), 0.001f0)
    @test p.input.weight ≈ g .- 0.001f0 .* sign.(g)
    @test p.output.weight == p.input.weight != p.mid.weight
    M.average!(old, p, 0.7f0)
    @test old.mid.weight ≈ 0.7f0 .* g .+ 0.3f0 .* p.mid.weight
    @test_throws DomainError M.update!(opt,p,p,Float32(NaN))
end

@testset "Sagittal reflection, position head and reference contacts" begin
    task = S.GenCoordTask(2; action_scale=Float32[0.5,0.25], neutral_position=Float32[0.2,-0.2])
    mirror = M.Mirror(task, ["left_hip_roll_joint","right_hip_roll_joint"])
    rng = MersenneTwister(0)
    batch = (states=randn(rng,Float32,17,2,4), actions=randn(rng,Float32,2,2,3))
    saved = deepcopy(batch)
    M.mirror!(batch,mirror,1:1)
    @test batch.states[8,1,:] == -saved.states[9,1,:]
    @test batch.states[:,2,:] == saved.states[:,2,:]
    M.mirror!(batch,mirror,1:1)
    @test batch.states == saved.states
    @test batch.actions ≈ saved.actions
    x = zeros(Float32,17,1)
    x[4] = 1
    d = zeros(Float32,16,1)
    @test S.integrate_corrected(task,x,d) == S.integrate_state(task,x,d[1:8,:])
    d[15] = 0.2f0
    @test S.integrate_corrected(task,x,d)[8] ≈ task.dt * 0.2f0
    labels = M.FootLabels([4,7],[Float32[0 1; 1 0]])
    @test vec(labels([1],[1],10).labels) == [1,0]
end

@testset "Probe counts stay in a clip and schedules latch" begin
    data = zeros(Float32,17,106)
    data[4,:] .= 1
    bins = M.ResetBins(S.MotionLibrary([data,data]),0.02f0)
    M.spread!(bins.probes,bins,2,54,10)
    @test bins.probes == [0,0,0,1,1,0]
    probs = M.probabilities(bins,0.15f0)
    @test sum(probs) ≈ 1
    @test probs[4] > probs[1] > 0
    start = M.draw_start(MersenneTwister(12), bins, 0.15f0)
    @test start.goal_frame == start.frame + 1 <= size(data, 2)
    @test M.actor_multiplier(M.InstantTrack(),1,0) == 1
    @test M.actor_multiplier(M.BlinkMimic(),1,0) == 4
    @test M.actor_multiplier(M.XMimic(),1550,1400) == 2.5
    @test M.actor_multiplier(M.XMimic(),1800,1400) == 1
end

mutable struct Spring
    task::S.GenCoordTask
    x::Vector{Float32}
end
S.state(e::Spring) = copy(e.x)
S.reset!(e::Spring,x::AbstractVector) = (e.x .= x; S.state(e))
function S.step!(e::Spring,a)
    e.x[8:9] .= 0.9f0 .* e.x[8:9] .+ 0.1f0 .* a
    return S.state(e)
end

@testset "Direct simulator VJP and target RMS in radians" begin
    e = Spring(S.GenCoordTask(2),zeros(Float32,17))
    x, a = zeros(Float32,17,1), zeros(Float32,2,1)
    dx, da = Zygote.gradient((x,a) -> sum(M.physics_step([e],x,a,1f-3)), x,a)
    @test da ≈ fill(0.1f0,2,1)
    @test dx[8:9,1] ≈ fill(0.9f0,2)
    g = Float32[1 2 1000; 0 0 0]
    @test M.median_clip(g) == Float32[1 2 6; 0 0 0]
    @test only(Zygote.gradient(x -> sum(M.bound_cotangent(x) .* g), zero(g))) == M.median_clip(g)
    @test sqrt(mean(abs2,M.regression_targets(zero(g),g,0.02f0))) ≈ 0.02f0
    @test M.regression_targets(g,zero(g),0.02f0) == g
end

@testset "Parallel collection, probe isolation and serialized residual" begin
    task = S.GenCoordTask(2)
    clip = zeros(Float32,17,61)
    clip[3:4,:] .= 1
    clip[8,:] .= range(-0.1f0,0.1f0;length=61)
    env() = Spring(task,copy(clip[:,1]))
    cfg = S.TrainingConfig(wm_hidden=(8,8),actor_hidden=(8,8),critic_hidden=(8,),
        goal_frames=2,goal_stride=1,latent_dim=4,horizon=2,wm_steps=2,wm_batch=4,actor_batch=4,
        wm_updates=1,critic_epochs=1,critic_minibatches=1,replay_capacity=32)
    t = M.Tracker(M.XMimic(probe_start=1,lead=0:0,deadline=1),[env()],S.MotionLibrary([clip]);config=cfg)
    M.collect!(t,8)
    @test_throws ArgumentError M.probe!(t,first(t.collector.envs))
    result = M.train_iteration!(t;collect_steps=4,probe_env=env())
    @test result.parallel && result.probe.tiles == 1
    @test isfinite(result.update.wm_loss) && result.update.actor_grad_norm > 0
    @test t.actor_opt.step == t.world_opt.step == t.decay_at == 1
    @test t.core.replay.count == 12
    @test_throws ArgumentError M.nabla_iteration!(t, [env() for _ in 1:4])
    deployed = M.deploy(t)
    # A zero decoder should give the exact next-frame setpoint even when
    # the actor normalizer has nontrivial moments.
    residual = deepcopy(deployed)
    fill!(last(values(residual.base.parameters.decoder)).weight,0f0)
    fill!(last(values(residual.base.parameters.decoder)).bias,0f0)
    refs = reshape(clip[:,2:3],17,1,2)
    raw = M.policy_action(residual,task,clip[:,1:1],refs)
    @test vec(S.processed_action(task,raw)) ≈ clip[8:9,2]
    fall = copy(clip)
    fall[3,2:end] .= 0f0
    fallen = S.MotionLibrary([fall])
    short = M.evaluate!(env(),deployed,fallen;steps=1)
    long = M.evaluate!(env(),deployed,fallen)
    @test long.failed && long.steps == 1 && long.requested == 60
    @test long.normalized_return ≈ short.normalized_return / 60
    mktempdir() do dir
        loaded = M.load_policy(M.save_policy(joinpath(dir,"policy.jls"),deployed))
        @test M.evaluate!(env(),loaded,t.core.library) == M.evaluate!(env(),deployed,t.core.library)
    end
end

@testset "XSoma block geometry, commands and straight-through survival" begin
    t = XSoma.Terrain(Float32[0 0.1; 0.02 0];origin=(0,0),width=0.5)
    @test XSoma.height(t,0.25f0,0.75f0) ≈ 0.1f0
    @test XSoma.height(t,-1f0,0f0) == 0
    @test length(XSoma.tiles(t)) == 2
    for (x,y,w,h) in XSoma.tiles(t)
        @test XSoma.height(t,x,y) == h
    end
    @test_throws ArgumentError XSoma.Terrain(fill(-1f0,2,2))
    d = Float32[-0.1 0 0.1]
    @test XSoma.termination(d) == Float32[1 1 0]
    grad = only(Zygote.gradient(x -> sum(XSoma.termination(x)),d))
    @test grad[2] ≈ -5f0
    @test grad[1] ≈ grad[3] < 0
    cmd = zeros(Float32,5,2)
    @test all(iszero,XSoma.swing(XSoma.phases(cmd)))
    @test XSoma.swing(0f0) ≈ 0.09f0
    @test XSoma.Config().horizon == 48
    @test size(XSoma.observe(S.GenCoordTask(29),vcat(zeros(Float32,3,2),ones(Float32,1,2),
        zeros(Float32,67,2)),zeros(Float32,29,2),cmd)) == (100,2)
    tree = S.DifferentiableSkeleton(; parents=vcat(0,ones(Int,29)),
        body_positions=zeros(Float32,3,30), body_quaternions=repeat(Float32[1,0,0,0],1,30),
        joint_bodies=collect(2:30), joint_positions=zeros(Float32,3,29),
        joint_axes=repeat(Float32[0,1,0],1,29), tracked_bodies=collect(1:15))
    task = S.GenCoordTask(29;skeleton=tree)
    x = repeat(XSoma.initial_state(task,t,0.25f0,0.25f0),1,2)
    x[2,2] = 0.75f0
    geo = XSoma.geometry(task,t,x)
    @test geo.clearance[1,1] - geo.clearance[1,2] ≈ 0.1f0
    @test iszero(geo.done)
    x[3,:] .= 0.12f0
    low = XSoma.geometry(task,t,x)
    @test XSoma.termination(low.contact_margin) == Float32[0 1]
    @test low.done == Float32[1 1]  # Both pelvis heights are below the safe threshold.
end
include("curriculum.jl")
include("selection.jl")
include("distill.jl")
include("xsoma_profile.jl")
include("adaptive.jl")
include("dagger.jl")
include("cem.jl")
include("xsoma_curriculum.jl")
include("balance.jl")
end
