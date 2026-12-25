# julia -O0 --startup-file=no --project=rl examples/policy_search.jl
module DelayedChoice
using Printf
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

function run()
    # Cash out now or enter a second state. There, only action 2 pays
    # and with probability 0.4 another reward can be earned later.
    p = zeros(2,2,2)
    p[2,2,1],p[2,2,2] = 1.,0.4
    m = FiniteMDP([0.4 -0.5;0. 1.],p;discount=0.95)
    start = [1.,0.]
    init = [1.5 1.;-1.5 -1.]
    optimum = 0.95/(1-0.95*0.4)
    initial = policy_gradient(m,init,start)
    @printf("initial=%.8f optimal=%.8f visits_B=%.8f steps=20\n",
            initial.objective,optimum,initial.occupancy[2])
    for method in (:gradient,:natural,:trpo)
        x = copy(init)
        max_kl = 0.
        accepted = 0
        for _ in 1:20
            current = policy_gradient(m,x,start)
            if method==:gradient
                x .+= current.gradient
            elseif method==:natural
                x = natural_policy_step(m,x,start;step_size=1)
            else
                step = tabular_trpo(m,x,start;max_kl=0.03)
                x = step.logits
                accepted += step.accepted
                max_kl = max(max_kl,step.kl)
            end
            @assert policy_gradient(m,x,start).objective >= current.objective-1e-12
        end
        result = policy_gradient(m,x,start)
        @printf("%s return=%.8f enter_B=%.8f stay_action=%.8f\n",
                string(method),result.objective,result.policy[2,1],result.policy[2,2])
        if method==:trpo
            @printf("TRPO accepted=%d largest_mean_KL=%.8f limit=0.03\n",accepted,max_kl)
            @assert 0 < max_kl <= 0.03
        end
        @assert initial.objective < result.objective <= optimum+1e-12
        method==:gradient || @assert result.objective > 0.98*optimum
    end
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && DelayedChoice.run()
