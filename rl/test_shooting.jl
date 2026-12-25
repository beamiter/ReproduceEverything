@testset "CEM refits a diagonal Gaussian on latent elites" begin
    seed = 136
    rng = MersenneTwister(seed)
    initial = fill(0.8,1,1)
    objective(x) = (x - 0.22)^2
    # Rebuild two populations, using population (not Bessel-corrected)
    # standard deviations and a positive variance floor.
    center, sigma = 0.8, 0.7
    candidates = [center]
    for _ in 1:2
        draws = center .+ sigma .* vec(randn(rng,1,1,9))
        append!(candidates,draws)
        elite = sort(draws;by=objective)[1:3]
        center = sum(elite)/3
        sigma = max(0.2,sqrt(sum(abs2,elite .- center)/3))
    end
    push!(candidates,center)
    best = candidates[argmin(objective.(candidates))]
    plan = cem_plan(u -> objective(only(u)),initial;lower=-10,upper=10,sigma=0.7,
                    min_sigma=0.2,samples=9,elites=3,iterations=2,rng=MersenneTwister(seed))
    @test only(plan.latent) ≈ best
    @test plan.cost ≈ objective(best)
    @test only(initial) == 0.8
    perfect = cem_plan(u -> sum(abs2,u),zeros(2,4);samples=1,iterations=2,rng)
    @test perfect.cost == 0 && perfect.actions == zeros(2,4)
end

@testset "MPPI matches the latent Gaussian density ratio" begin
    initial = [1.2 -0.7]
    seed, sigma, temperature = 218, 0.6, 0.3
    cost(a) = (a[1]-0.1)^2 + 2(a[2]+0.2)^2
    samples = initial .+ sigma .* randn(MersenneTwister(seed),1,2,10)
    paths = collect(eachslice(samples;dims=3))
    # Evaluate both unnormalized Gaussian densities directly. Saturation
    # affects the trajectory cost, never the prior or proposal densities.
    density(x) = exp(-sum(abs2,x)/(2sigma^2))
    likelihood = [exp(-cost(clamp.(v,-0.3,0.4))/temperature) for v in paths]
    weights = likelihood .* [density(v)/density(v .- initial) for v in paths]
    expected = sum(weights .* paths) / sum(weights)
    uncorrected = sum(likelihood .* paths) / sum(likelihood)
    plan = mppi_plan(cost,initial;lower=-0.3,upper=0.4,sigma,temperature,
                     samples=10,iterations=1,rng=MersenneTwister(seed))
    @test plan.latent ≈ expected
    @test plan.actions ≈ clamp.(expected,-0.3,0.4)
    @test plan.cost ≈ cost(plan.actions)
    @test maximum(abs,expected .- uncorrected) > 1e-3
    offset = mppi_plan(_ -> 1e300,zeros(1,2);temperature=1e-12,samples=8,
                       iterations=2,rng=MersenneTwister(seed))
    @test all(isfinite,offset.latent) && offset.cost == 1e300
    draws = vec(randn(MersenneTwister(seed),1,1,32))
    expected_weights = exp.(-sign.(draws))
    wide = mppi_plan(v -> sign(only(v))*1e308,zeros(1,1);temperature=1e308,samples=32,
                     iterations=1,rng=MersenneTwister(seed))
    @test only(wide.latent) ≈ sum(expected_weights .* draws)/sum(expected_weights)
end

@testset "Bounded trajectory planning and input checks" begin
    for planner in (cem_plan,mppi_plan)
        initial = zeros(2,3)
        function objective(a)
            @assert size(a) == (2,3) && all(-0.4 .<= a .<= 0.8)
            return sum(abs2,cumsum(a;dims=2) .- [0.3 0.6 0.9; -0.25 -0.5 -0.75])
        end
        options = planner === mppi_plan ? (;temperature=0.15) : (;elites=12)
        solve() = planner(objective,initial;lower=-0.4,upper=0.8,sigma=0.5,
                          samples=256,iterations=4,rng=MersenneTwister(514),options...)
        result = solve()
        @test result == solve()
        @test result.cost == objective(result.actions) < objective(initial)
        @test initial == zeros(2,3)
        @test_throws ArgumentError planner(objective,initial;sigma=0)
        @test_throws ArgumentError planner(objective,initial;samples=true)
        @test_throws ArgumentError planner(objective,initial;iterations=0)
        @test_throws ArgumentError planner(objective,initial;lower=1,upper=1)
        @test_throws ArgumentError planner(objective,fill(Inf,1,1))
        @test_throws ArgumentError planner(_ -> NaN,initial)
        @test_throws DimensionMismatch planner(objective,zeros(1,0))
    end
    @test_throws ArgumentError cem_plan(sum,zeros(1,2);samples=3,elites=4)
    @test_throws ArgumentError cem_plan(sum,zeros(1,2);min_sigma=NaN)
    @test_throws ArgumentError mppi_plan(sum,zeros(1,2);temperature=0)
end
