using Serialization
@testset "Terrain contact compatibility before opening a simulator" begin
    # Metadata alone suffices to reject a mixed rollout, even when the
    # incompatible terrain is last and the first world cannot be loaded.
    stairs = (;kind=:stairs_up)
    stones = (;kind=:stepping_stones_columns)
    old = (;version=1,worlds=[stairs,stones])
    @test_throws "stepping_stones_columns; use --fresh-episodes=true" R.restore_rollout("",old)
    first_world = merge(stairs,(;terrain_contact=:heightfield_v1))
    for w in (stones,merge(stones,(;terrain_contact=:heightfield_v1)),
              merge(stones,(;terrain_contact=:stone_boxes_v1)))
        incompatible = (;version=2,worlds=[first_world,w])
        @test_throws "stepping_stones_columns; use --fresh-episodes=true" R.restore_rollout("",incompatible)
    end
end

@testset "Round-trip training world and RNG" begin
    root = ENV["RPL_ROOT"]
    motion = R.UpperMotion(zeros(14,5),zeros(14,5))
    rng = MersenneTwister(145)
    for (kind,preset,difficulty,legacy) in ((:stairs_up,:expert,0.3,true),
                                            (:stairs_up,:distill,:auto,false),
                                            (:slopes,:expert,0.3,true),
                                            (:stepping_stones_columns,:distill,0.2,false),
                                            (:stepping_stones_columns,:distill,:auto,false))
        env = R.TrainingEnv(root,kind;motion,preset,difficulty,max_steps=7,rng,fast=true)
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
                if kind === :stepping_stones_columns
                    # The former +X neighbour is now the spawn tile, and the
                    # former spawn tile remains accessible on the left.
                    @test old.terrain.heights[361:520,:] == env.sim.terrain.heights[181:340,:]
                    @test old.terrain.heights[181:340,:] == env.sim.terrain.heights[1:160,:]
                end
                R.reset_training!(env)
                @test env.curriculum.upper == 0.05f0
            end
            if kind === :stepping_stones_columns
                t = env.sim.terrain
                @test size(t.heights) == size(t.vertices) == (520,160)
                @test R.sim_state(env.sim)[3] ≈ 0.8 + maximum(t.heights[251:270,71:90])
                for x in (-9.,0.,9.)
                    @test !R._foot_edge(t,R._Point3(x,0,0.035),I)
                    @test R._foot_edge(t,R._Point3(x+2,2,0.035),I)
                end
                if difficulty == 0.2
                    # Just past the snapped edge at x=1.30 m a mesh ray
                    # must detect the pit, unlike the raw teacher sample.
                    @test R._mesh_ground(t,1.325,0.125) < -0.15 < R.ground_height(t,1.325,0.125)
                end
            end
            for _ in 1:4
                R.training_step!(env,0.1f0*randn(rng,Float32,29))
            end
            snapshot = R.rollout_snapshot([env],rng)
            @test snapshot.version == 2
            world = only(snapshot.worlds)
            @test world.terrain_contact === (kind === :stepping_stones_columns ? :stone_strip_v1 : :heightfield_v1)
            if legacy
                # Version 1 had no per-world collision model identifier.
                old = Base.structdiff(world,(;terrain_contact=nothing))
                snapshot = merge(snapshot,(;version=1,worlds=[old]))
            end
            io = IOBuffer()
            serialize(io,snapshot)
            seekstart(io)
            restored = R.restore_rollout(root,deserialize(io))
            other = only(restored.envs)
            try
                @test restored.rng === other.rng === other.commands.rng === other.forces.rng
                @test other.sim.data != env.sim.data
                @test other.sim.ticks == env.sim.ticks
                @test other.sim.terrain.heights == env.sim.terrain.heights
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
