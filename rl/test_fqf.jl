using Test, Flux, Random

@testset "FQF proposal and detached Wasserstein direction" begin
    x = Float32[1 0; 0 1]
    model = FQFNetwork(2,2;n_quantiles=2,n_cos=4,hidden_dim=8,rng=MersenneTwister(41))
    @test fqf_fractions(model,x).edges == [0 0; 0.5 0.5; 1 1]
    @test size(model(x[:,1]).quantiles) == (2,2,1)
    model.proposal.weight .= Float32[1e4 -1e4; -1e4 1e4]
    grid = fqf_fractions(model,x)
    @test all(>(0),grid.masses)
    @test grid.masses == diff(grid.edges;dims=1)
    @test grid.masses[1,1] > 0.999 && grid.masses[2,2] > 0.999
    @test grid.midpoints ≈ (grid.edges[1:2,:]+grid.edges[2:3,:])/2

    # The second column crosses. Absolute distances there are 2 and 1.
    edges = [0. 0.; 0.25 0.75; 1. 1.]
    mid = [1. 3.; 5. 0.]
    inner = [2. 1.]
    f(e,m,z) = fqf_fraction_loss(e,m,z;weights=[1,3])
    @test f(edges,mid,inner) ≈ (-2*0.25 + 3*0.75)/4
    de, dm, dz = Flux.gradient(f,edges,mid,inner)
    @test de ≈ [0. 0.; -0.5 0.75; 0. 0.]
    @test dm === nothing && dz === nothing
    dh = only(Flux.gradient(edges) do e
        fqf_fraction_loss(e,mid,inner;entropy_coefficient=0.5)
    end)
    @test dh[2,:] ≈ [-1-log(3)/4, 0.5+log(3)/4]
    @test_throws ArgumentError FQFNetwork(2,2;n_quantiles=1)
    @test_throws ArgumentError fqf_fractions(model,[NaN,0])
    @test_throws ArgumentError fqf_fraction_loss(zero(edges),mid,inner)
    @test_throws DimensionMismatch fqf_fraction_loss(edges,mid,mid)
    @test_throws ArgumentError fqf_fraction_loss(edges,mid,inner;weights=[0,0])
    @test_throws ArgumentError fqf_fraction_loss(edges,mid,inner;entropy_coefficient=-1)
end

@testset "FQF weighted selection and n-step target masses" begin
    x = Float32[1]
    y = Float32[2]
    invalid = Float32[NaN]
    data = [Transition(x,1,1,y,false;n_steps=2), Transition(y,2,-1,invalid,true)]
    # A uniform average would select action 2. Weighting by [3/4,1/4]
    # gives action 1 a value of 1, beating the constant 0.5.
    online = FQFNetwork(s -> reshape([log(3),0.],2,1), (s,t) -> reshape([2.,-2.,0.5,0.5],2,2,1))
    target = FQFNetwork(s -> reshape([0.,log(3)],2,1), (s,t) -> reshape([4.,8.,10.,10.],2,2,1))
    @test vec(fqf_values(online,x)) ≈ [1,0.5] atol=1e-6
    backup = fqf_targets(online,target,data;discount=0.5)
    @test backup.targets == [2 -1; 3 -1]
    @test backup.masses ≈ [0.25 0.5; 0.75 0.5] atol=1e-6
    @test fqf_targets(nothing,nothing,data[2:2]).targets == fill(-1,1,1)
    @test fqf_targets(nothing,nothing,data;discount=0).targets == [1 -1]
    @test_throws ArgumentError fqf_targets(online,target,data;discount=1.1)
    @test_throws ArgumentError fqf_targets(online,target,[Transition(x,1,1,invalid,false)])

    # Direct weighted sum of all quantile pairs, with detached fractions.
    q, t = [0. -2.; 4. 0.], [0.1 0.3; 0.6 0.8]
    loss(p,u) = JuliaFunRL._fqf_regression(p,u,backup,1,[3,1])
    reference = 0.
    gradient = zeros(2,2)
    for b in 1:2, i in 1:2, j in 1:2
        u = backup.targets[j,b]-q[i,b]
        w = [0.75,0.25][b]*backup.masses[j,b]*abs(t[i,b]-(u < 0))
        reference += w*(abs(u)-0.5)
        gradient[i,b] -= w*sign(u)
    end
    dq, dt = Flux.gradient(loss,q,t)
    @test loss(q,t) ≈ reference
    @test dq ≈ gradient
    @test dt === nothing
end

@testset "FQF independently updates the proposal and IQN" begin
    model = FQFNetwork(2,2;n_quantiles=3,n_cos=5,hidden_dim=16,rng=MersenneTwister(42))
    target = deepcopy(model)
    opt = Flux.setup(Descent(0.1f0),model)
    x,y = Float32[1,0], Float32[0,1]
    data = [Transition(x,1,1,y,false),Transition(y,2,-1,fill(NaN32,2),true)]
    old = copy.(Flux.trainables(target))
    backup = fqf_targets(model,target,data)
    grid = model(hcat(x,y))
    expected = iqn_loss(grid.quantiles,[1,2],backup.targets,grid.midpoints)
    stats = fqf_update!(model,target,opt,data)
    @test stats.quantile_loss ≈ expected
    @test stats.targets == backup.targets && stats.masses == backup.masses
    @test stats.loss ≈ stats.quantile_loss + stats.fraction_loss
    @test Flux.trainables(model.proposal) != Flux.trainables(target.proposal)
    @test Flux.trainables(model.quantile) != Flux.trainables(target.quantile)
    @test Flux.trainables(target) == old
    hard_update!(target,model)
    @test Flux.trainables(model) == Flux.trainables(target)
    @test_throws ArgumentError fqf_update!(model,model,opt,data)
    @test_throws BoundsError fqf_update!(model,target,opt,[Transition(x,3,0,y,false)])
    @test_throws ArgumentError fqf_update!(model,target,opt,data;delta=0)
    @test_throws ArgumentError fqf_update!(model,target,opt,data;weights=[0,0])
    @test Flux.trainables(model) == Flux.trainables(target)
end
