# julia -O0 --startup-file=no --project=rl examples/vtrace.jl
module StalePolicy
using Flux
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

function run()
    # All 16 equally likely two-step paths of a behavior policy which
    # chooses the second action only one quarter of the time at both steps.
    x = zeros(Float32,3,2,16)
    a = zeros(Int,2,16)
    r = zeros(Float64,2,16)
    for (b,(i,j)) in enumerate(Iterators.product(1:4,1:4))
        a[:,b] = [i==4 ? 2 : 1,j==4 ? 2 : 1]
        x[1,1,b] = x[1+a[1,b],2,b] = 1
        r[2,b] = a[1,b]==1 ? 0.55 : Float64(a[2,b]==2)
    end
    behavior = log.(ifelse.(a .== 1,0.75,0.25))
    done = falses(size(a))
    done[2,:] .= true
    model = ActorCriticNetwork(identity,Dense(zeros(Float32,2,3),false),
                              Dense(zeros(Float32,1,3),false))
    opt = Flux.setup(Adam(0.05),model)
    function evaluate()
        p = softmax(model(Float32[1 0 0; 0 1 0; 0 0 1]).logits;dims=1)
        return p[1,1]*0.55 + p[2,1]*p[2,3]
    end
    initial = evaluate()
    for _ in 1:200
        stats = vtrace_update!(model,opt,x,a,r,behavior,fill(NaN32,size(x)),done;
                               discount=1,rho_clip=4,pg_rho_clip=4,entropy_coefficient=0)
        @assert isfinite(stats.loss)
    end
    final = evaluate()
    println("episodes=16 updates=200 behavior_return=",sum(r)/16,
            " initial=",initial," learned=",final," optimal=1")
    @assert initial ≈ 0.525 && final > 0.98
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && StalePolicy.run()
