using Test, PlaygroundSim, LinearAlgebra
import JSON3, SHA

BLAS.set_num_threads(1)
const reference = JSON3.read(read(joinpath(@__DIR__, "reference.json"), String))
const root = assets_root()
const physics = get(ENV, "REPRODUCE_OFFLINE", "0") != "1" && isfile(joinpath(root, "mujoco", "libmujoco.so.3.3.7"))
maxerr(a, b) = maximum(abs.(a .- b))

@testset "Six official exports" begin
    @test length(reference) == length(robots) == 6
    @test_throws ArgumentError load_policy(:unknown)
    mktempdir() do tmp
        mkpath(joinpath(tmp, "onnx"))
        write(joinpath(tmp, "onnx", "g1_policy.onnx"), "wrong network")
        @test_throws ArgumentError load_policy(:g1; root=tmp)
    end
    for robot in robots
        @testset "$robot" begin
            p = load_policy(robot)
            frames = reference[robot]
            obs = hcat([Float32.(f.obs) for f in frames]...)
            actions = hcat([Float32.(f.action) for f in frames]...)
            @test length(frames) == 4
            @test maxerr(predict(p, obs), actions) < 1e-5
            for f in frames
                a = predict(p, Float32.(f.obs))
                @test eltype(a) == Float32
                @test maxerr(a, f.action) < 1e-5
                @test all(x -> abs(x) <= 1, a)
            end
            @test_throws DimensionMismatch predict(p, obs[2:end, :])
            obs[1, 1] = NaN
            @test_throws ArgumentError predict(p, obs)
        end
    end
end

if physics || get(ENV, "PLAYGROUND_REQUIRE_PHYSICS", "0") == "1"
    @testset "Installation" begin
        @test physics
        for (sha, name, _) in PlaygroundSim.ASSETS
            @test bytes2hex(open(SHA.sha256, joinpath(root, name))) == sha
        end
    end
    @testset "Native MuJoCo" begin
        for robot in robots
            @testset "$robot" begin
                hand = robot == :leap_reorient
                sim = Simulator(robot)
                try
                    start = state(sim)
                    @test start.time == 0
                    @test_throws ArgumentError step!(sim, (0, NaN, 0))
                    @test_throws ArgumentError step!(sim, (0, 1))
                    @test_throws ArgumentError set_goal!(sim, zeros(4))
                    @test state(sim) == start
                    hand && set_goal!(sim, [1, 0, 0, 1])
                    for (i, f) in enumerate(reference[robot])
                        a = step!(sim, hand ? nothing : f.command)
                        s = state(sim)
                        @test s.time ≈ i * (hand ? 0.05 : 0.02)
                        @test maxerr(a.obs, f.obs) < 1e-4
                        @test maxerr(a.action, f.action) < 2e-5
                        @test maxerr(s.ctrl, f.ctrl) < 2e-5
                        @test maxerr(s.qpos, f.qpos) < 2e-6
                        # Returning mutable arrays must not leak native state.
                        a.action .= NaN
                        s.qpos .= NaN
                        @test all(isfinite, state(sim).qpos)
                    end
                    reset!(sim)
                    @test state(sim) == start
                    hand && set_goal!(sim, [1, 0, 0, 1])
                    first_obs = step!(sim).obs
                    @test maxerr(first_obs, reference[robot][1].obs) < 1e-5
                    # Six seconds from reset, no state injection or assistance.
                    low, min_error = Inf, Inf
                    for i in 2:(hand ? 120 : 300)
                        cmd = !hand && 51 <= i <= 250 ? (0.4, 0.0, 0.0) : nothing
                        step!(sim, cmd)
                        s = state(sim)
                        if hand
                            low = min(low, s.qpos[end-4])
                            min_error = min(min_error, 2acos(clamp(abs(dot(s.qpos[end-3:end], s.goal)), 0, 1)))
                        else
                            low = min(low, s.qpos[3])
                        end
                    end
                    finish = state(sim)
                    @test finish.time ≈ 6.0
                    @test all(isfinite, finish.qvel)
                    if hand
                        @test low > -0.05
                        @test min_error < 0.5
                    else
                        @test low > start.qpos[3] / 2
                        @test finish.qpos[1] > start.qpos[1] + 0.8
                    end
                finally
                    close(sim)
                end
                @test !isopen(sim)
                close(sim)
                @test_throws ArgumentError state(sim)
                @test_throws ArgumentError reset!(sim)
                @test_throws ArgumentError step!(sim)
            end
        end
    end
else
    @info "Only network tests ran. Install the assets for the MuJoCo tests."
end
