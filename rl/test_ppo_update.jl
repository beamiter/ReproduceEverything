using Test, Flux, Random, LinearAlgebra

function ppo_fixture()
    Random.seed!(721)
    model = ActorCriticNetwork(3,2;hidden_dim=8)
    x = randn(MersenneTwister(723),Float32,3,5,2)
    a = [1 1;2 2;1 2;2 1;2 2]
    output = model(reshape(x,3,:))
    v = reshape(output.values,5,2)
    old = reshape(action_logprobs(output.logits,a),5,2)
    adv = randn(MersenneTwister(724),Float32,5,2)
    target = v+adv
    valid = trues(5,2)
    valid[5,2] = false
    x[:,5,2] .= NaN
    a[5,2] = 0
    for array in (v,old,adv,target)
        array[5,2] = NaN
    end
    return model,(x,a,old,v,target,adv),valid
end

@testset "PPO global gradient clipping matches a single dense SGD step" begin
    model,fields,valid = ppo_fixture()
    saved = deepcopy(fields)
    states,actions,old,values,returns,advantages = fields
    cols = vec(valid)
    function objective(m)
        pred = m(reshape(states,3,:)[:,cols])
        ppo_loss(pred.logits,pred.values,actions[valid],old[valid],values[valid],
                 returns[valid],advantages[valid]).loss
    end
    loss,(g,) = Flux.withgradient(objective,model)
    full = reduce(vcat,vec.(Flux.trainables(g)))
    norm_before = norm(Float64.(full))
    limit = norm_before/4
    initial = copy.(Flux.trainables(model))
    rate = 0.05f0
    state = Flux.setup(Flux.Descent(rate),model)
    stats = ppo_update!(model,state,fields...;valid,epochs=1,batch_size=32,
                        max_grad_norm=limit,rng=MersenneTwister(5))
    @test stats.samples==9 && stats.epochs==1 && stats.updates==1
    @test stats.clipped_steps==1 && !stats.early_stopped
    @test stats.initial.loss ≈ loss
    @test stats.final.loss ≈ objective(model)
    @test stats.final.loss<stats.initial.loss
    @test stats.max_gradient_norm ≈ norm_before rtol=2e-6
    @test stats.min_gradient_scale ≈ 0.25 rtol=2e-6
    delta = reduce(vcat,vec.(Flux.trainables(model) .- initial))
    @test delta ≈ -rate*0.25*full atol=2e-7
    @test norm(delta) ≈ rate*limit rtol=1e-5
    @test isequal(fields,saved)
end

@testset "PPO independent layouts, shuffled tail and KL stopping" begin
    model,fields,valid = ppo_fixture()
    reference = deepcopy(model)
    full = reshape(fields[1],3,:)[:,vec(valid)]
    compact = map(x -> x[valid], Base.tail(fields))
    state1 = Flux.setup(Flux.Adam(0.002),model)
    state2 = Flux.setup(Flux.Adam(0.002),reference)
    opts = (;epochs=3,batch_size=4,max_grad_norm=Inf)
    stats = ppo_update!(model,state1,fields...;valid,rng=MersenneTwister(31),opts...)
    check = ppo_update!(reference,state2,full,permutedims.(compact)...;
                        rng=MersenneTwister(31),opts...)
    @test stats == check
    @test stats.epochs==3 && stats.updates==9
    @test stats.min_gradient_scale==1 && stats.clipped_steps==0
    @test Flux.trainables(model)==Flux.trainables(reference)
    @test state1==state2

    stale,fields,valid = ppo_fixture()
    fields[3][valid] .-= 1
    state = Flux.setup(Flux.Adam(0.005),stale)
    saved = deepcopy(state)
    weights = copy.(Flux.trainables(stale))
    rng = MersenneTwister(33)
    before_rng = copy(rng)
    stopped = ppo_update!(stale,state,fields...;valid,target_kl=0.02,rng)
    @test stopped.early_stopped && stopped.updates==stopped.epochs==0
    @test stopped.initial==stopped.final
    @test stopped.initial.approximate_kl>0.02
    @test state==saved && weights==Flux.trainables(stale)
    @test rand(rng)==rand(before_rng)
    fresh,fields,valid = ppo_fixture()
    stopped = ppo_update!(fresh,Flux.setup(Flux.Descent(0.1),fresh),fields...;
                          valid,target_kl=1e-8,epochs=3,batch_size=32)
    @test stopped.early_stopped && stopped.updates==stopped.epochs==1
    @test stopped.final.approximate_kl>1e-8
end

@testset "Invalid PPO inputs leave the optimizer and parameters unchanged" begin
    model,fields,valid = ppo_fixture()
    state = Flux.setup(Flux.Adam(0.01),model)
    old = deepcopy(state)
    params = copy.(Flux.trainables(model))
    for bad in ((epochs=0,),(batch_size=true,),(max_grad_norm=0.,),
                (max_grad_norm=NaN,),(target_kl=-0.2,),(target_kl=NaN,),(clip_ratio=0.,))
        @test_throws ArgumentError ppo_update!(model,state,fields...;valid,bad...)
    end
    for i in 1:length(fields)
        input = deepcopy(fields)
        input[i][1] = i==2 ? 0 : NaN
        @test_throws ArgumentError ppo_update!(model,state,input...;valid)
    end
    @test_throws ArgumentError ppo_update!(model,state,fields...;valid=falses(5,2))
    @test_throws DimensionMismatch ppo_update!(model,state,fields...;valid=valid')
    @test_throws DimensionMismatch ppo_update!(model,state,fields[1],fields[2]',fields[3:end]...;valid)
    @test old==state && params==Flux.trainables(model)
    m = floatmax(Float32)
    clipped,total,scale = JuliaFunRL._ppo_gradient((x=Float32[m,-m],),1.)
    @test isfinite(total) && total>m && scale>0
    @test norm(clipped.x) ≈ 1f0
    @test_throws ErrorException JuliaFunRL._ppo_gradient((x=Float32[Inf],),1.)
end
