using Serialization
@testset "Round-trip training world and RNG" begin
    root = ENV["RPL_ROOT"]
    motion = R.UpperMotion(zeros(14,5),zeros(14,5))
    rng = MersenneTwister(145)
    for (preset,difficulty) in ((:expert,0.3),(:distill,:auto))
        env = R.TrainingEnv(root,:stairs_up;motion,preset,difficulty,max_steps=7,rng,fast=true)
        try
            if !isnothing(env.course)
                # Complete a time-limited traverse from the tile centre.
                old = env.sim
                original = env.course.level
                old.ticks = 211
                R._advance_terrain!(env,[3.1,0.0],true)
                @test env.course.level == original+1 && env.sim.ticks == 211
                @test old.lib == C_NULL
                @test env.sim.terrain.difficulty ≈ (original+1)/10
                R.reset_training!(env)
                @test env.curriculum.upper == 0.05f0
            end
            for _ in 1:4
                R.training_step!(env,0.1f0*randn(rng,Float32,29))
            end
            snapshot = R.rollout_snapshot([env],rng)
            io = IOBuffer()
            serialize(io,snapshot)
            seekstart(io)
            restored = R.restore_rollout(root,deserialize(io))
            other = only(restored.envs)
            try
                @test restored.rng === other.rng === other.commands.rng === other.forces.rng
                @test other.sim.data != env.sim.data
                @test other.sim.ticks == env.sim.ticks
                @test other.observation.state == env.observation.state
                @test R._integration_state(env.sim) == R._integration_state(other.sim)
                for _ in 1:8 # exercise a reset and the subsequent camera cadence
                    a = R.training_step!(env,0.1f0*randn(rng,Float32,29))
                    b = R.training_step!(other,0.1f0*randn(restored.rng,Float32,29))
                    @test a.reward == b.reward
                    @test other.observation.state == env.observation.state
                    @test other.observation.depth == env.observation.depth
                    @test R._integration_state(env.sim) == R._integration_state(other.sim)
                end
            finally
                close(other)
            end
            @test_throws ArgumentError R.restore_rollout(root,merge(snapshot,(version=0,)))
            @test_throws ArgumentError R.restore_rollout(root,snapshot;motions=["mismatch"])
        finally
            close(env)
        end
    end
end
