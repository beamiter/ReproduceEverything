@testset "Training spawn pose and terminal observation history" begin
    root = ENV["RPL_ROOT"]
    for (preset, randomize) in ((:expert,false),(:distill,true))
        env = R.TrainingEnv(root,:slopes;preset,randomize,max_steps=5,
                            fast=true,rng=MersenneTwister(671))
        try
            x = R.sim_state(env.sim)
            # Height samples 70 through 89 (zero-based) span [-0.5,0.5).
            peak = maximum(env.sim.terrain.heights[71:90,71:90])
            @test x[3] ≈ 0.8 + peak
            @test all(abs.(x[37:42]) .<= 0.5)
            @test randomize ? all(!iszero,x[37:42]) : iszero(x[37:42])
            @test env.linear[:,end] == x[37:39]

            # A synthetic one-radian-per-second reference distinguishes the
            # post-step target from the observation that generated the action.
            env.commands.motion = R.UpperMotion(hcat(zeros(14),ones(14)),ones(14,2);duration=1)
            env.commands.scale = 1
            env.commands.start_time = 0
            env.commands.frozen = false
            for i in 1:4
                out = R.training_step!(env,fill(0.02f0*i,29))
                @test !out.reward.done
                @test out.final === env.observation
                @test out.state == R.sim_state(env.sim)
                @test env.commands.step == i+1
                @test all(≈((i+1)*0.02f0),out.final.cmd.upper)
                q = R.sim_state(env.sim)[23:36]
                err = sum(abs2,q .- out.final.cmd.upper)
                @test out.reward.terms.tracking_upper_body_dofs ≈ 0.08f0*exp(-err/0.1)
            end
            # The last tick is a camera tick. Distinguish its virtual frame
            # from the previously held depth even with the training delay.
            before = env.observation
            fill!(env.delay.frames,0.77f0)
            action = fill(0.125f0,29)
            out = R.training_step!(env,action)
            @test out.reward.reason === :timeout
            @test out.state != R.sim_state(env.sim)
            @test out.state[23:36] == out.final.teacher[516:529]  # clean arm angles
            @test out.final.state[461:489] == action
            @test out.final.critic_state[497:525] == action
            @test all(≈(0.12f0),out.final.cmd.upper)
            @test env.commands.step == 1
            @test env.sim.ticks == 0 && env.history.tick == 1
            @test iszero(env.observation.state[461:489])
            for (key,width) in ((:state,115),(:teacher,115),(:critic_state,124))
                # Both observations extend the same four prior frames.
                prior = before[key][width+1:end]
                @test out.final[key][1:4width] == prior
                @test env.observation[key][1:4width] == prior
            end
            if preset === :distill
                @test out.final.depth[2593:end] != before.depth[2593:end]
                @test env.observation.depth[1:2592] == before.depth[2593:end]
            end
        finally
            close(env)
        end
    end
end
