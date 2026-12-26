using Test, LinearAlgebra, PushT
import JSON3

BLAS.set_num_threads(1)
fixture(name) = JSON3.read(read(joinpath(@__DIR__, "$name.json"), String))
maxerr(a,b) = maximum(abs.(a .- b))
const ref = fixture("reference")
const geo = fixture("geometry")
const full = get(ENV, "PUSHT_REQUIRE_FULL", "0") == "1"
const offline_tests = get(ENV, "REPRODUCE_OFFLINE", "0") == "1"
const has_env = !offline_tests && isfile(PushT.LIB)
const has_model = !offline_tests && isfile(PushT.CHECKPOINT)
const has_data = !offline_tests && isfile(PushT.DEMOS)

@testset "Seeded inputs and geometry" begin
    @test initial_pose(100000) ≈ [235.,124.,335.,128.,-0.9049274284249247]
    @test_throws ArgumentError initial_pose(-1)
    @test sample_noise!(noise_stream(432)) == sample_noise!(noise_stream(432))
    @test_throws ArgumentError noise_stream(2^32)
    for (a,b) in zip(PushT.KEYPOINTS, ref.keypoints)
        @test collect(a) ≈ b
    end
    for f in geo.areas
        @test coverage(f.pose...) ≈ f.coverage atol=1e-12
        @test coverage(f.pose[1], f.pose[2], f.pose[3]+2π) ≈ f.coverage atol=1e-12
    end
    @test coverage(256,256,π/4) ≈ 1
    @test coverage(0,0,0) == 0
    @test length(PushT.SCHEDULE) == 100
    @test all(c -> c.signal > 0 && c.noise > 0, PushT.SCHEDULE)
    @test PushT.SCHEDULE[1].sigma == 0
    mktemp() do path, io
        write(io, "unrecognized model")
        close(io)
        @test_throws ArgumentError load_policy(path)
        @test_throws ArgumentError demonstrations(path)
    end
end

if full || has_env
    @testset "Pymunk parity" begin
        @test length(geo.resets) == 55
        for item in geo.resets
            Table(item.seed) do env
                @test maxerr(collect(state(env)), item.pose) < 1e-10
            end
        end
        Table(100000) do env
            start = state(env)
            @test_throws ArgumentError step!(env, [0,NaN])
            @test_throws ArgumentError step!(env, [1])
            @test state(env) == start
            for f in ref.plans
                @test maxerr(observe(env), f.obs[2]) < 1e-4
                for (action, expected) in zip(f.actions, f.states)
                    s = step!(env, action)
                    @test maxerr(collect(s.pose), expected.pose) < 1e-8
                    @test s.reward ≈ expected.reward atol=1e-10
                end
            end
        end
        env = Table([100.,100.,256.,256.,π/4]; legacy=false)
        @test coverage(env) ≈ 1
        @test step!(env, (100.,100.)).done
        close(env)
        close(env)
        @test !isopen(env)
        @test_throws ArgumentError state(env)
        @test_throws ArgumentError step!(env, zeros(2))
    end
end

function validate_policy(policy)
    rng = noise_stream(1100000)
    histories = [hcat(f.obs...) for f in ref.plans]
    input = reshape(collect(range(-1f0,1f0,length=20)),2,10)
    epsilon_error, target_error = 0., 0.
    for (f,obs) in zip(ref.plans,histories)
        for (t,eps) in zip((99,50,0),f.epsilon)
            err = maxerr(denoise(policy, obs, input, t), hcat(eps...))
            @test err < 2e-5
            epsilon_error = max(epsilon_error, err)
        end
        targets = plan(policy, obs, rng)
        err = maxerr(targets[:,2:9], hcat(f.actions...))
        @test err < 0.005
        target_error = max(target_error, err)
    end
    @info "Independent PyTorch parity" epsilon_error target_error
    @test_throws DimensionMismatch denoise(policy, zeros(20,1), input, 0)
    @test_throws ArgumentError denoise(policy, histories[1], input, 100)
    @test_throws ArgumentError plan(policy, histories[1], fill(NaN,2,10,100))
    @test_throws DimensionMismatch plan(policy, histories[1], zeros(2,10,10))
    # Missing a causal mask would leak future actions or the second observation.
    altered = copy(input)
    altered[:,6:end] .= 2
    a = denoise(policy, histories[1], input, 50)
    @test a[:,1:5] ≈ denoise(policy, histories[1], altered, 50)[:,1:5]
    altered_obs = copy(histories[1])
    altered_obs[:,2] .+= 40
    @test a[:,1] ≈ denoise(policy, altered_obs, input, 50)[:,1]
    # The batched path must never attend across episodes.
    rng = noise_stream(1100000)
    pair = PushT.plan_batch(policy, histories[1:2], [sample_noise!(rng) for _ in 1:2])
    for j in 1:2
        @test maxerr(pair[:,10j-8:10j-1], hcat(ref.plans[j].actions...)) < 0.005
    end
    if full || has_env
        @test_throws ArgumentError rollout(policy, 1; max_steps=0)
        r = rollout(policy, 100000; max_steps=7)
        @test length(r.poses) == 8
        @test r.steps == length(r.targets) == 7
        @test maxerr(collect(r.poses[end]), ref.plans[1].states[7].pose) < 0.005
    end
end

function validate_demos(policy)
    data = demonstrations()
    @test size(data.poses) == (5,25650)
    @test size(data.obs) == (20,25650)
    @test length(data.ends) == 206
    @test_throws ArgumentError sequence(data,1,161)
    @test_throws BoundsError sequence(data,207,1)
    @test sequence(data,2,1).obs[:,1:2] == data.obs[:,[162,162]]
    @test sequence(data,1,160).action[:,3:10] == data.targets[:,fill(161,8)]
    if full || has_env
        for i in (1,2,21,206)
            r = replay(data,i)
            @test r.position_error < 3e-5
            @test r.angle_error < 1e-6
        end
    end
    isnothing(policy) && return
    for item in fixture("objective")
        window = sequence(data,item.episode,item.step)
        noise = sample_noise!(noise_stream(42+item.t))[:,:,1]
        g = noise_loss(policy,window,item.t,noise)
        @test g.loss ≈ item.loss atol=2e-5
        @test maxerr(g.weight_grad, transpose(hcat(item.weight_grad...))) < 5e-5
        @test maxerr(g.bias_grad, item.bias_grad) < 2e-5
        @info "DDPM loss parity" timestep=item.t loss=g.loss loss_error=abs(g.loss-item.loss) gradient_error=maxerr(g.weight_grad,transpose(hcat(item.weight_grad...)))
    end
end

let policy = full || has_model ? load_policy() : nothing
    if !isnothing(policy)
        @testset "Diffusion Transformer" begin
            validate_policy(policy)
        end
    end
    if full || has_data
        @testset "Demonstrations and denoising loss" begin
            validate_demos(policy)
        end
    end
end
if !(has_env && has_data && has_model)
    @info "Partial installation. Use scripts/setup.jl --demos and PUSHT_REQUIRE_FULL=1 for all tests."
end
