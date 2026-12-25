module WorldCLI
include("../scripts/world_eval.jl")
end
@testset "Fitting a joint response on past transitions" begin
    rng = Xoshiro(81)
    task = SVM.GenCoordTask(2;action_scale=ones(Float32,2))
    net = SVM._network(SVM._actor_mlp(rng,2,(4,),8),1f-3)
    model = SVM._residual_world(net,2)
    @test iszero(net.params.output.w) && iszero(net.params.output.b)
    @test_throws ArgumentError SVM._fit_response!(model,task,[])
    # Known responses, with an independent held-out torque for the gradient.
    states = zeros(Float32,17,201)
    states[4,:] .= 1
    actions = randn(rng,Float32,2,200)
    k,d = Float32[10,25],Float32[0.3,0.7]
    for t in axes(actions,2)
        v = states[16:17,t]
        states[16:17,t+1] .= v .+ k .* actions[:,t] .- d .* v
    end
    SVM._fit_response!(model,task,[(;states,actions)])
    @test model.stiffness ≈ k rtol=0.005
    @test model.damping ≈ d rtol=0.005
    x = states[:,2:2]
    x[8:9,1] .= [0.1,-0.2]
    a = Float32[0.2;0.5;;]
    f(u) = SVM._joint_residual(model,task,x,u,ones(Float32,8,1))
    @test f(a)[1:6] == ones(6)
    @test f(a)[7:end] ≈ 1 .+ k .* (vec(a) .- x[8:9]) .- d .* x[16:17] rtol=0.01
    @test vec(only(SVM.Zygote.gradient(u->sum(f(u)),a))) ≈ model.stiffness
    @test_throws ArgumentError WorldCLI.validation_windows(nothing,[];variant=0)
    @test_throws ArgumentError WorldCLI.validation_windows(nothing,[])
end

if get(ENV,"SVM_TRAIN_TEST","0") == "1"
    @testset "G1 world-model validation windows" begin
        s = Simulator()
        try
            dir = joinpath(SVM.asset_root(),"php_g1_npz_split","test")
            path = first(filter(x->endswith(x,".npz"),readdir(dir;join=true)))
            w = WorldCLI.validation_windows(s,[path])
            @test size(w.actions) == (29,3,7)
            @test size(w.states) == (71,3,8)
            @test w == WorldCLI.validation_windows(s,[path])
            tr = Trainer(s;joint_residual=true)
            base = WorldCLI.world_errors(s,w)
            @test WorldCLI.world_errors(s,w,tr) == base
            @test length(base) == 7 && all(r->isfinite(r.loss) && r.loss>0,base)
            @test isempty(tr.replay) && tr.obs.count == 0
        finally
            close(s)
        end
    end
end
