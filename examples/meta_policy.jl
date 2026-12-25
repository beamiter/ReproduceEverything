# julia -O0 --startup-file=no --project=rl examples/meta_policy.jl
module AdaptAnArm
using Printf
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Left tasks pay 1 on arm 1. Right tasks pay 4 on arm 2. A shared
# initialization gets one exact gradient step once the task is known.
task(a,b) = (mdp=FiniteMDP(reshape([a,b],2,1),zeros(1,2,1)),start=[1.])
const LEFT,RIGHT = task(1,0),task(0,4)
const TASKS = (LEFT,LEFT,LEFT,RIGHT)
const RATE = 3.
sigmoid(x) = 1/(1+exp(-x))

# Independent one-dimensional reference. A softmax update changes the
# logit difference by 2 * rate * p(1-p) * (reward_1 - reward_2).
function reference(gap)
    p = sigmoid(gap)
    delta = 2 * RATE * p*(1-p)
    return 0.75*sigmoid(gap+delta) + sigmoid(4delta-gap)
end

function run()
    grid = -8.:0.001:8.
    optimal = maximum(reference,grid)
    @printf("one_step inner_lr=%.1f uniform_after=%.8f grid_best=%.8f\n",RATE,reference(0.),optimal)
    for method in (:maml,:fomaml,:reptile)
        logits = zeros(2,1)
        for _ in 1:120
            meta_policy_update!(logits,TASKS;method,inner_lr=RATE,outer_lr=0.5)
        end
        stats = meta_policy_gradient(logits,TASKS;method,inner_lr=RATE)
        gap = logits[1]-logits[2]
        @printf("%s initial_left=%.8f before=%.8f after=%.8f\n",
                string(method),sigmoid(gap),stats.before,stats.after)
        @assert isapprox(reference(gap),stats.after;atol=1e-12)
        if method==:maml
            @assert stats.after > reference(0.) && abs(stats.after-optimal)<1e-5
        end
    end
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && AdaptAnArm.run()
