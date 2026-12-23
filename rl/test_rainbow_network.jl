using Test, Flux, Random
using Statistics: mean

@testset "Rainbow dueling head centers actions per atom and sample" begin
    model = RainbowNetwork(3, 2, 5; hidden_dim=8, rng=MersenneTwister(3601))
    x = Float32[1 0; 0 2; 3 1]
    z = model(x)
    @test size(z) == (5,2,2)
    @test size(model(x[:,1])) == (5,2,1)
    @test z[:,:,1] ≈ model(x[:,1])[:,:,1]
    body = model.features(x)
    value = model.value(body)
    advantage = reshape(model.advantage(body),5,2,2)
    @test dropdims(mean(z; dims=2); dims=2) ≈ value
    @test z[:,1,:] .- z[:,2,:] ≈ advantage[:,1,:] .- advantage[:,2,:]
    @test sum(Flux.softmax(z; dims=1); dims=1) ≈ ones(1,2,2)
    single = RainbowNetwork(3,1,5; rng=MersenneTwister(3602))
    @test single(x)[:,1,:] ≈ single.value(single.features(x))
    @test_throws DimensionMismatch model(zeros(Float32,3,0))
    @test_throws DimensionMismatch model(zeros(Float32,3,1,1))
    @test_throws ArgumentError RainbowNetwork(3,2,1)
    @test_throws ArgumentError RainbowNetwork(3,0,5)
    @test_throws ArgumentError RainbowNetwork(3,2,5; hidden_dim=false)
    @test_throws ArgumentError RainbowNetwork(3,typemax(Int),5)
    for sigma in (0, Inf, NaN, true, 1e-100, 1e100)
        @test_throws ArgumentError RainbowNetwork(3,2,5; sigma)
    end
end

@testset "Rainbow noise draws are reproducible and independent of evaluation" begin
    build() = RainbowNetwork(3,4,7; hidden_dim=8, rng=MersenneTwister(3603), sigma=0.2)
    model, replica = build(), build()
    x = ones(Float32,3,2)
    initial = model(x)
    @test model(x) == initial == replica(x)
    params = copy.(Flux.trainables(model))
    @test reset_noise!(model; rng=MersenneTwister(3604)) === model
    reset_noise!(replica; rng=MersenneTwister(3604))
    @test initial != model(x) == replica(x)
    @test enable_noise!(model, false) === model
    expected = model(x)
    layers = (model.value.layers..., model.advantage.layers...)
    @test all(layer -> !layer.noise_enabled[], layers)
    old = [copy(layer.weight_epsilon) for layer in layers]
    reset_noise!(model; rng=MersenneTwister(3605))
    @test all(layer.weight_epsilon != previous for (layer,previous) in zip(layers,old))
    @test model(x) == expected
    enable_noise!(model, true)
    @test model(x) != expected
    @test Flux.trainables(model) == params
    @test all(layer -> layer.noise_enabled[], layers)
    hard_update!(replica, model)
    enable_noise!(model, false)
    enable_noise!(replica, false)
    @test model(x) == replica(x)
end
