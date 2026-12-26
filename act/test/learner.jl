using Test, LinearAlgebra, BimanualACT
import Random

@testset "Compact ACT full backward pass" begin
    # A partial patch (4) and fully padded patches (2) exercise both masks.
    X = randn(Random.Xoshiro(5),Float32,3,3)
    Y = randn(Random.Xoshiro(7),Float32,14,7,3)
    noise = randn(Random.Xoshiro(8),Float32,3,3)
    m = ScratchACT(3,7; width=8, heads=2, latent=3, patch=3, seed=26, residual_scale=0.9f0)
    lengths = [7,4,2]
    batch() = BimanualACT._batch_gradient(m,X,Y,lengths,noise,0.4f0,0.7f0,:mse)
    stats, g = batch()
    @test keys(g) == keys(m.params)
    @test stats.kl > 0
    # Check a directional derivative in each parameter tensor. Fixed latent noise
    # removes the stochastic estimator variance between the two evaluations.
    for key in keys(g)
        @testset "$key" begin
            param = m.params[key]
            before = copy(param)
            slope = norm(g[key])
            @test slope > 0
            direction = g[key] ./ slope
            h = 2f-3
            param .= before .+ h .* direction
            up = first(batch()).loss
            param .= before .- h .* direction
            down = first(batch()).loss
            param .= before
            @test isapprox((up-down)/(2h),slope; rtol=0.02,atol=3e-4)
        end
    end
    for (i,n) in enumerate(lengths)
        Y[:,n+1:end,i] .= 42f0
    end
    masked, masked_g = batch()
    @test masked == stats
    @test g == masked_g
    old = deepcopy(m.params)
    info = train_epoch!(m,X,Y; valid_steps=lengths, loss=:l1)
    @test info.updates == 1 && isfinite(info.loss)
    @test all(k -> old[k] != m.params[k], keys(m.params))
end

@testset "Compact ACT fitting, deterministic resume and shape checks" begin
    rng = Random.Xoshiro(3)
    X = randn(rng,Float32,3,24)
    Y = reshape(randn(rng,Float32,14*7,3)*X,14,7,24)
    m = ScratchACT(3,7; width=8, patch=3, seed=2)
    @test m.params == ScratchACT(3,7; width=8, patch=3, seed=2).params
    @test m.params != ScratchACT(3,7; width=8, patch=3, seed=3).params
    prediction() = predict_chunk(m,X[:,1])
    @test size(prediction()) == (14,7)
    @test prediction() == prediction()
    mse() = sum(sum(abs2,predict_chunk(m,X[:,i]) - Y[:,:,i]) for i in axes(X,2))/length(Y)
    initial = mse()
    for _ in 1:15
        train_epoch!(m,X,Y;batch_size=10,lr=0.01,latent_scale=0.5)
    end
    @test m.step == 45
    @test mse() < 0.8*initial
    mktempdir() do dir
        path = joinpath(dir,"scratch.jls")
        save_learner(path,m;metadata=(;epoch=15))
        saved = load_learner(path)
        @test saved.metadata.epoch == 15
        @test predict_chunk(saved.model,X[:,1]) == prediction()
        stats = train_epoch!(m,X,Y;batch_size=10)
        @test train_epoch!(saved.model,X,Y;batch_size=10) == stats
        @test saved.model.params == m.params
        @test saved.model.step == m.step
    end
    fit_skip!(m,X,Y)
    @test mse() < 0.1*initial
    prior = mse()
    fit_skip!(m,X,Y;residual=true)
    @test mse() <= prior
    neural = ScratchACT(3,7; width=8, patch=3, skip=false)
    @test !haskey(neural.params,:skip)
    @test all(isfinite,predict_chunk(neural,X[:,1]))
    @test isfinite(train_epoch!(neural,X,Y;latent_scale=0,beta=0).loss)
    err() = sum(sum(abs2,predict_chunk(neural,X[:,i]) - Y[:,:,i]) for i in axes(X,2))
    prev = err()
    BimanualACT.fit_decoder!(neural,X,Y)
    @test err() < 0.2*prev
    @test haskey(neural.params,:calibration)
    mktempdir() do dir
        path = save_learner(joinpath(dir,"decoder.jls"),neural)
        saved = load_learner(path).model
        @test predict_chunk(saved,X[:,1]) == predict_chunk(neural,X[:,1])
    end
    train_epoch!(neural,X,Y)
    @test !haskey(neural.params,:calibration)
    @test_throws ArgumentError fit_skip!(neural,X,Y)
    @test_throws ArgumentError ScratchACT(3,7;width=7)
    @test_throws ArgumentError ScratchACT(3,0)
    @test_throws ArgumentError train_epoch!(m,X,Y;valid_steps=zeros(Int,24))
    @test_throws ArgumentError train_epoch!(m,X,Y;loss=:unsupported)
    @test_throws ArgumentError train_epoch!(m,X,Y;lr=Inf)
    @test_throws DimensionMismatch train_epoch!(m,X,Y[:,1:6,:])
    @test_throws DimensionMismatch predict_chunk(m,X[1:2,1])
    @test_throws ArgumentError predict_chunk(m,fill(NaN32,3))
end
