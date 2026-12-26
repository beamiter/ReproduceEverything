@testset "Fitted flat-ground parameters" begin
    policy = load_gait(joinpath(@__DIR__,"..","results","balance","gait.json"))
    @test all(isfinite,gait_action!(policy,policy.standing.reference,0))
    @test iszero(policy.ramp)
    if get(ENV,"SVM_TRAIN_TEST","0") == "1"
        player = Player(;policy)
        try
            dir = joinpath(SVM.asset_root(),"php_g1_npz_split")
            function example(split,variant)
                paths = readdir(joinpath(dir,split);join=true)
                path = first(filter(p->startswith(basename(p),"low_step__forward"),paths))
                load_clip(path,player.sim.meta;variant)
            end
            clip = example("train",0)
            test = example("test",8)
            start = BalanceCLI.balance_start(test,1,1)
            @test_throws ArgumentError fit_gait_lqr(player.sim,policy,test)
            @test_throws ArgumentError fit_gait_lqr(player.sim,policy,clip;cycles=1)
            @test_throws ArgumentError fit_gait([player.sim,player.sim],clip,policy.standing)
            @test_throws ArgumentError fit_gait(Simulator[],clip,policy.standing)
            row = BalanceCLI.balance_trial!(player,start,:walk,1)
            @test row.passed && row.steps == 400
            @test row.left >= 4 && row.right >= 4 && row.forward >= 0.75
            @test row.end_speed < 0.05
            @test isempty(only(player.images))
            reset!(player,start)
            @test player.policy.age == 0 && isempty(player.images)
            lqr = fit_gait_lqr(player.sim,policy,clip)
            @test lqr.base !== policy && lqr.index == 0
            tracked = Player(;policy=lqr)
            try
                walk = BalanceCLI.balance_trial!(tracked,start,:walk,1)
                @test walk.passed && walk.steps == 400
                @test walk.left >= 4 && walk.right >= 4
                @test walk.end_speed < 0.05
                reset!(tracked,start)
                @test iszero(lqr.prior) && iszero(lqr.brake_prior)
                @test lqr.index == lqr.base.age == 0
            finally
                close(tracked)
            end
            # A paired regression from the original 11-seed suite. Keep the
            # original schedule, including the two seconds allowed to stop.
            params = JSON3.read(read(joinpath(@__DIR__,"..","results","balance",
                                             "recovery","parameters.json"));numbertype=Float64)
            model = RecoveryGait(lqr,params.weights)
            paths = filter(x->startswith(basename(x),"low_step__") && endswith(x,".npz"),
                           readdir(joinpath(dir,"test");join=true))
            improved = Player(;policy=model)
            try
                case4 = load_clip(paths[4],player.sim.meta;variant=8)
                start4 = BalanceCLI.balance_start(case4,4,2)
                plan4 = TimingCLI.timing_plan(4,2)
                @test plan4.walks == (229,486)
                row = TimingCLI.stress_trial!(improved,start4,:timing,2;plan=plan4)
                @test row.passed && length(row.segments)==2
                @test row.segments[2].left>0 && row.segments[2].right>0
                @test model.braked
                long = StressCLI.stress_trial!(improved,start4,:long,2)
                @test long.passed && long.max_lateral<=0.5
                reset!(improved,start4)
                @test !model.braked && model.gait.index==model.heading.walking_steps==0
                @test model.heading.yaw==0 && iszero(model.gait.prior)
            finally
                close(improved)
            end
            # The previously failing launches, restarts and brakes include a
            # fall exactly at the old deadline. Preserve that judgement and
            # continue standing for three more seconds without resetting.
            limited = Player(;policy=LimitedGait(model))
            try
                for (i,seed) in ((6,6),(1,13),(2,15),(1,16),(1,18),(5,19))
                    held = load_clip(paths[i],player.sim.meta;variant=8)
                    initial = BalanceCLI.balance_start(held,i,seed)
                    result = StopsCLI.stop_trial!(limited,initial,:timing,seed,i)
                    @test result.passed && result.extended_passed
                    @test isnothing(result.fall_phase)
                    @test isempty(only(limited.images))
                end
                reset!(limited,start)
                @test !limited.policy.recovery.braked
                @test limited.policy.recovery.heading.yaw == 0
            finally
                close(limited)
            end
            settled = Player(;policy=SettledGait(lqr,65))
            try
                plan = TimingCLI.timing_plan(1,1)
                row = TimingCLI.stress_trial!(settled,start,:timing,1;plan)
                @test length(row.segments) == 2 && row.segments[1].passed
                @test settled.policy.delayed == mod(-first(plan.walks),lqr.period)
                @test isempty(only(settled.images))
                reset!(settled,start)
                @test settled.policy.remaining == settled.policy.delayed == 0
            finally
                close(settled)
            end
        finally
            close(player)
        end
    end
end
