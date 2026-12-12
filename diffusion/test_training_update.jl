using .JuliaFunDiffusion
using Test, Random

function flow_snapshot(model, opt=nothing, ema=nothing)
    parameters(m) = map(l -> (copy(l.W),copy(l.b)), m.layers)
    buffers = opt === nothing ? nothing :
        (opt.step,opt.β1,opt.β2,opt.ε,
         map(s -> (copy(s.mW),copy(s.vW),copy(s.mb),copy(s.vb)), opt.layers))
    return (parameters(model), buffers, ema === nothing ? nothing : parameters(ema))
end

function linear_flow(::Type{S}=Float64) where S
    return FlowVectorField(2,(DenseLayer(zeros(S,1,5),zeros(S,1),identity),))
end

@testset "Explicit draws, shared training and evaluation schedules" begin
    x1, a, b = [2. 1.], [2. 3.], [-1. 0.]
    noise, times = [.5 -1.], [.25 1.]
    draws = (;noise,times,sigma=2.)
    rng = MersenneTwister(991)
    copy_rng = copy(rng)
    z0, t, xt = rf_batch_sample(x1;draws...,rng)
    @test z0 == [1. -2.] && t == times && xt == [1.25 1.]
    @test z0 !== noise && t !== times
    model = linear_flow()
    @test rf_eval_loss(model,x1,a,b;draws...,rng) == 5.
    @test rf_train_step!(model,x1,a,b;draws...,rng) == 5.
    @test rand(rng,10) == rand(copy_rng,10)
    @test noise == [.5 -1.] && times == [.25 1.]

    # Computing a batch explicitly and replaying it must match implicit RNG
    # sampling for both distributions, including EMA and optimizer moments.
    for t_dist in (:uniform,:logit_normal)
        policy = (;t_dist,logit_mean=-.4,logit_std=.8,sigma=.75)
        seed = 720
        replay_rng = MersenneTwister(seed)
        t = rf_sample_times(2;T=Float64,dist=t_dist,logit_mean=-.4,logit_std=.8,rng=replay_rng)
        ε = randn(replay_rng,1,2)
        explicit = (;noise=ε,times=t,sigma=.75)
        current = FlowVectorField(1,1;hidden_dim=4,n_hidden=1,time_emb_dim=2,T=Float64,
                                  rng=MersenneTwister(32))
        function run(model,opts)
            opt = init_adam(model)
            ema = copy_flow_field(model)
            val = rf_eval_loss(model,x1,a,b;opts...,rng=MersenneTwister(seed))
            loss = only(rf_train!(model,x1,a,b;epochs=1,opt,ema,opts...,rng=MersenneTwister(seed)))
            @test loss == val
            return loss,flow_snapshot(model,opt,ema)
        end
        @test run(copy_flow_field(current),policy) == run(copy_flow_field(current),explicit)
        @test rf_batch_sample(x1;policy...,rng=MersenneTwister(seed)) ==
              rf_batch_sample(x1;explicit...)
        @test rf_batch_sample(x1;policy...,noise=ε,rng=MersenneTwister(seed)) ==
              rf_batch_sample(x1;explicit...)
    end
end

@testset "Norm clipping uses the entire unmodified network" begin
    x1, a, b = [2. 1.], [2. 3.], [-1. 0.]
    noise, times = [.5 -1.], [.25 1.]
    draws = (;noise,times,sigma=2.)
    h = vcat([1.25 1.],sin.(times),cos.(times),a,b)
    d = [-1. -3.]
    dw, db = d*h', [sum(d)]
    norm = sqrt(sum(abs2,dw) + sum(abs2,db))
    for bound in (0.125,norm,2norm)
        m = linear_flow()
        ema = copy_flow_field(m)
        lr = .25
        scale = min(1,bound/norm)
        loss = rf_train_step!(m,x1,a,b;draws...,lr,ema,ema_τ=.2,max_grad_norm=bound)
        @test loss == 5.
        @test m.layers[1].W ≈ -lr*scale*dw
        @test m.layers[1].b ≈ -lr*scale*db
        @test ema.layers[1].W ≈ .2*m.layers[1].W
        @test ema.layers[1].b ≈ .2*m.layers[1].b
        adam = linear_flow()
        opt = init_adam(adam)
        buffers = (adam.layers[1].W,adam.layers[1].b,opt.layers[1].mW,opt.layers[1].vb)
        @test rf_train_step!(adam,x1,a,b;draws...,opt,lr,max_grad_norm=bound) == loss
        @test opt.layers[1].mW ≈ (1-Float64(opt.β1))*scale*dw
        @test opt.layers[1].vb ≈ (1-Float64(opt.β2))*(scale*db).^2
        @test buffers === (adam.layers[1].W,adam.layers[1].b,opt.layers[1].mW,opt.layers[1].vb)
        @test opt.step == 1
    end

    # The bound also covers all hidden layers and the smoothness term.
    rng = MersenneTwister(661)
    model = FlowVectorField(8,2;hidden_dim=7,time_emb_dim=4,n_hidden=2,T=Float64,rng)
    full, clipped = copy_flow_field(model), copy_flow_field(model)
    x, p, q = randn(rng,8,8), randn(rng,2,8), randn(rng,2,8)
    params(m) = vcat((vcat(vec(l.W),l.b) for l in m.layers)...)
    options = (;noise=randn(rng,8,8),times=rand(rng,1,8),lr=.25,λ_smooth=.7,D=2,T=4)
    rf_train_step!(full,x,p,q;options...)
    rf_train_step!(clipped,x,p,q;options...,max_grad_norm=.4)
    delta, reduced = params(model)-params(full),params(model)-params(clipped)
    @test sqrt(sum(abs2,reduced)) ≈ .1
    @test reduced ≈ .1*delta/sqrt(sum(abs2,delta))
end

@testset "Invalid training data or storage cannot consume a draw or partly update" begin
    D = JuliaFunDiffusion
    data = ones(Float32,2,2)
    a = zeros(Float32,1,2)
    newmodel() = FlowVectorField(2,1;hidden_dim=4,time_emb_dim=2,n_hidden=1,
                                 rng=MersenneTwister(121))
    function invalid(model,x,a,b,opt,ema;kwargs...)
        snapshot = flow_snapshot(model,opt,ema)
        rng = MersenneTwister(815)
        saved = copy(rng)
        @test_throws ArgumentError rf_train_step!(model,x,a,b;opt,ema,rng,kwargs...)
        @test isequal(snapshot,flow_snapshot(model,opt,ema))
        @test rand(rng,8)==rand(saved,8)
    end
    m = newmodel()
    ema, opt = copy_flow_field(m),init_adam(m)
    for bad in (NaN32,Inf32,-Inf32)
        invalid(m,data.*bad,a,a,opt,ema)
        invalid(m,data,a.*bad,a,opt,ema)
        invalid(m,data,a,a,opt,ema;noise=data.*bad)
        invalid(m,data,a,a,opt,ema;times=a.*bad)
    end
    for options in ((;noise=a),(;times=data),(;times=a .+ 1.1f0),(;times=a .- .1f0),
                    (;λ_smooth=.1,D=1,T=2),(;λ_smooth=.1,D=2,T=4),
                    (;max_grad_norm=0),(;max_grad_norm=Inf),(;max_grad_norm=NaN),
                    (;t_dist=:bad),(;t_dist=:logit_normal,logit_std=0))
        invalid(m,data,a,a,opt,ema;options...)
    end
    invalid(m,data,a,a[:,1:1],opt,ema)
    invalid(m,data,data,a,opt,ema)
    invalid(m,data,a,a,opt,m)
    for name in (:mW,:mb,:vW,:vb)
        broken = init_adam(m)
        getproperty(broken.layers[1],name)[1] = name in (:mW,:mb) ? NaN32 : -1f0
        invalid(m,data,a,a,broken,ema)
        @test init_adam!(m,broken) === broken
        @test iszero(getproperty(broken.layers[1],name))
    end
    state = opt.layers[1]
    for duplicate in (state.mW, m.layers[1].W, ema.layers[1].W)
        tied = D.AdamLayerState(state.mW,duplicate,state.mb,state.vb)
        bad = RFAdam((tied,opt.layers[2]),opt.β1,opt.β2,opt.ε,0)
        invalid(m,data,a,a,bad,ema)
        if duplicate !== ema.layers[1].W
            before = flow_snapshot(m,bad)
            @test_throws ArgumentError init_adam!(m,bad)
            @test flow_snapshot(m,bad) == before
        end
    end
    m.layers[1].W[1] = NaN32
    invalid(m,data,a,a,opt,ema)
    @test_throws ArgumentError FlowVectorField(4,1;time_emb_dim=0)
    @test_throws ArgumentError flow_matching_objective(data,data,data,data)
end

@testset "Finite loss and optimizer proposals precede every write" begin
    x = ones(Float32,1,1)
    z = zero(x)
    draws = (;noise=z,times=z)
    # The second moment fits but g^2 and the corrected variance do not.
    m = linear_flow(Float32)
    opt = init_adam(m)
    @test rf_train_step!(m,x,x.*5f19,z;draws...,opt,lr=.01f0) == 1
    @test m.layers[1].W[1,4] ≈ .01f0
    @test isfinite(opt.layers[1].vW[1,4]) && opt.layers[1].vW[1,4] > 1f36
    # Untamed gradients exceed the moment storage. Retry the same draws
    # after global clipping and compare all state with a clean first step.
    m = linear_flow(Float32)
    opt, ema = init_adam(m),copy_flow_field(m)
    fresh = flow_snapshot(m,opt,ema)
    @test_throws OverflowError rf_train_step!(m,x,x.*1f30,z;draws...,opt,ema)
    @test flow_snapshot(m,opt,ema) == fresh
    g = x .* 1f30
    @test rf_train_step!(m,x,g,z;draws...,opt,ema,max_grad_norm=.25f0) == 1
    @test opt.step == 1 && opt.layers[1].mW[1,4] ≈ -.25f0*(1-opt.β1)
    reference = linear_flow(Float32)
    reference_opt, reference_ema = init_adam(reference),copy_flow_field(reference)
    rf_train_step!(reference,x,g,z;draws...,opt=reference_opt,ema=reference_ema,max_grad_norm=.25f0)
    @test flow_snapshot(m,opt,ema) == flow_snapshot(reference,reference_opt,reference_ema)
    before = flow_snapshot(m,opt,ema)
    @test_throws OverflowError rf_train_step!(m,x.*floatmax(Float32),z,z;draws...,opt,ema)
    @test flow_snapshot(m,opt,ema) == before
    # All earlier layer proposals are finite. The last bias alone overflows.
    layer1 = DenseLayer(zeros(Float32,2,5),zeros(Float32,2),identity)
    layer2 = DenseLayer(zeros(Float32,1,2),zeros(Float32,1),identity)
    net = FlowVectorField(2,(layer1,layer2))
    target = copy_flow_field(net)
    target.layers[1].b .= 1
    before = flow_snapshot(net,nothing,target)
    @test_throws OverflowError rf_train_step!(net,x,z,z;draws...,lr=floatmax(Float32),ema=target)
    @test flow_snapshot(net,nothing,target) == before
    # An EMA destination may be narrower than the parameters and moments.
    wide, narrow = linear_flow(Float32),linear_flow(Float16)
    opt = init_adam(wide)
    before = flow_snapshot(wide,opt,narrow)
    @test_throws OverflowError rf_train!(wide,x,z,z;draws...,epochs=1,lr=1f6,opt,
                                        ema=narrow,ema_τ=1)
    @test flow_snapshot(wide,opt,narrow) == before
    narrow.layers[1].b .= NaN16
    rf_train_step!(wide,x,z,z;draws...,opt,ema=narrow,ema_τ=1)
    @test all(isfinite,narrow.layers[1].b)
    # Residual squaring overflows but the mean square is representable.
    targets = zeros(Float32,1,100)
    targets[1] = 1f20
    loss = flow_matching_objective(zero(targets),targets,zero(targets),zero(targets))
    @test isfinite(loss) && loss ≈ 1f38
end
