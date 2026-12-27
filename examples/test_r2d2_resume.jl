# Pass a trusted file created by r2d2_resume.jl --save in this environment.
using Test
include("r2d2_resume.jl")

length(ARGS) == 1 || error("expected the path of your saved cue checkpoint")
@testset "R2D2 learner checkpoint after seven batches" begin
    (; learner, snapshot) = load_cue_checkpoint(only(ARGS))
    @test_throws ErrorException load_cue_checkpoint(only(ARGS); expected_batch=5)
    @test learner.steps == 560 && learner.updates == 70
    @test learner.counts == [2, 5] && learner.versions == [60, 50]
    @test length(learner.buffer) == learner.sequences == 112
    @test learner.buffer.next_index == 113
    @test learner.buffer.rng isa MersenneTwister
    # The target was just synchronized. Training the online model must
    # not change the target before the next synchronization.
    online, target = Flux.trainables(learner.model), Flux.trainables(learner.target)
    @test online == target
    @test all(a !== b for (a, b) in zip(online, target))

    @test reverse(snapshot.order) == learner.arrival_order[8:end]
    pending = sort(snapshot.events; by=e -> e.actor)
    @test [(e.actor, e.batch, e.policy_version) for e in pending] == [(1, 3, 60), (2, 6, 50)]
    @test all(length(e.result.items) == 16 && isnothing(e.retry_policy) for e in pending)

    # Exercise the file safeguards on a temporary copy only.
    mktempdir() do dir
        path = joinpath(dir, "copy.jls")
        save_cue_checkpoint(path, (; learner, snapshot))
        saved = read(path)
        @test_throws ErrorException run_r2d2_resume(["--save", path])
        @test read(path) == saved
        restored = load_cue_checkpoint(path).learner
        @test sample_batch(learner.buffer, 16)[2:3] == sample_batch(restored.buffer, 16)[2:3]
        write(path, saved[1:end-1])
        @test_throws ErrorException load_cue_checkpoint(path)
        saved[end] ⊻= 0x01
        write(path, saved)
        @test_throws ErrorException load_cue_checkpoint(path)
        saved[1] ⊻= 0x01
        write(path, saved)
        @test_throws ErrorException load_cue_checkpoint(path)
    end
end
