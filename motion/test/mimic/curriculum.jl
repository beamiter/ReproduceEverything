# Generate the exact zero accepted by rand to exercise the left
# boundary of a probe-only CDF, even when its first bins have no mass.
struct ZeroResetRNG <: AbstractRNG end
Random.rand(::ZeroResetRNG, ::Type{Float32}) = 0f0
Random.rand(::ZeroResetRNG, ::Type{Float64}) = 0.0
Random.rand(::ZeroResetRNG, ids::AbstractUnitRange{Int}) = first(ids)

@testset "Clip-balanced reset curriculum" begin
    function reference(n)
        data = zeros(Float32,17,n)
        data[4,:] .= 1
        return data
    end
    library = S.MotionLibrary(reference.([2,6,12]))
    bins = M.ResetBins(library,0.25f0)
    @test bins.ranges == [1:1,1:4,5:5,1:4,5:8,9:11]
    @test M.probabilities(bins,0.5f0) ≈ fill(1f0/6,6)
    balanced(share) = M.probabilities(bins,share; balance_clips=true)
    prior = [1,4/5,1/5,4/11,4/11,3/11] ./ 3
    @test balanced(0) ≈ prior
    @test balanced(1) ≈ prior

    # Both bins in clip 2 now have equal integrated deficits
    # (4 × 0.25² and 1 × 0.5²). Falls occur only in the last bin.
    bins.quality[2:3] .= (0.75f0,0.5f0)
    bins.falls[3] = 9
    base = copy(prior)
    base[2:3] .= [0.41,0.59] ./ 3
    @test balanced(0.5f0) ≈ base
    M.spread!(bins.probes,bins,3,11,0)
    guided = copy(base)
    guided[4:6] .= 0.5 .* base[4:6] .+ [0,0,1/6]
    @test balanced(0) ≈ base
    @test balanced(0.5f0) ≈ guided
    @test balanced(1) ≈ vcat(base[1:3],0,0,1/3)
    @test M.probabilities(bins,1f0) == [0,0,0,0,0,1]
    @test M.draw_start(ZeroResetRNG(),bins,1f0) == (clip=3,frame=9,goal_frame=10)
    for bad in (-0.01,1.01,NaN,Inf)
        @test_throws ArgumentError balanced(bad)
        @test_throws ArgumentError M.draw_start(MersenneTwister(3),bins,bad;balance_clips=true)
    end

    rng = MersenneTwister(8472)
    counts = [zeros(Int,size(clip,2)-1) for clip in library.clips]
    valid = true
    n = 20_000
    for _ in 1:n
        start = M.draw_start(rng,bins,0.5f0;balance_clips=true)
        valid &= start.goal_frame == start.frame + 1 <= size(library.clips[start.clip],2)
        counts[start.clip][start.frame] += 1
    end
    @test valid
    @test maximum(abs.(sum.(counts) ./ n .- 1/3)) < 0.02
    for (i, frames) in pairs(bins.ranges)
        actual = counts[bins.clips[i]][frames] ./ n
        @test maximum(abs.(actual .- guided[i]/length(frames))) < 0.015
    end

    single = M.ResetBins(S.MotionLibrary([reference(6)]),0.25f0)
    M.spread!(single.probes,single,1,5,0)
    @test M.draw_start(ZeroResetRNG(),single,1f0;balance_clips=true) ==
          (clip=1,frame=5,goal_frame=6)
    # A failure in one clip must not steal another clip's probability.
    M.spread!(bins.probes,bins,2,5,10)
    @test bins.probes == [0,1,1,0,0,1]
    @test balanced(1) ≈ [1,0.5,0.5,0,0,1] ./ 3
end

@testset "Balanced resets reach the collector at initialization and after an episode" begin
    task = S.GenCoordTask(2;dt=0.02f0)
    long = zeros(Float32,17,802)
    long[3:4,:] .= 1
    lib = S.MotionLibrary([long[:,1:2],long])
    config = S.TrainingConfig(wm_hidden=(8,8),actor_hidden=(8,8),critic_hidden=(8,),
        goal_frames=2,goal_stride=1,latent_dim=4,replay_capacity=128)
    function sample_counts(recipe)
        envs = [Spring(task,zeros(Float32,17)) for _ in 1:64]
        tracker = M.Tracker(recipe,envs,lib;config,rng=MersenneTwister(951))
        c = tracker.collector
        initial = count(==(1),c.clip)
        # Force a reset in every stream. Only the long clip has a probe
        # failure, in its final one-frame bin. Its next target must be 802.
        c.max_episode_steps = 1
        tracker.bins.probes[end] = 1
        info = M.collect!(tracker,1)
        @test info.episodes == info.transitions == length(envs)
        @test all(i -> c.frame[i] == size(lib.clips[c.clip[i]],2),eachindex(c.clip))
        return initial,count(==(1),c.clip)
    end
    legacy = sample_counts(M.BlinkMimic(probe_share=1f0))
    balanced = sample_counts(M.BlinkMimic(probe_share=1f0,balance_clips=true))
    # The short clip owns 1 of 18 bins. Equal clip mass should instead
    # assign about half the streams to it, including after probe guidance.
    @test legacy[1] < 16 && legacy[2] == 0
    @test all(n -> 16 <= n <= 48,balanced)
end
