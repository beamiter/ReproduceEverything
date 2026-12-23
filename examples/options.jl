# julia -O0 --startup-file=no --project=rl examples/options.jl
module ExitOrContinue
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Move one stop, stay on the express to stop 5, or take the local payout.
const PAY = [0.1,0.4,0.95,0.65,1.]
const GAMMA = 0.9
function run()
    make() = TabularAgent(Int;n_actions=3,discount=GAMMA,learning_rate=1)
    smdp,intra = make(),make()
    full_steps = primitive_steps = 0
    for s in 4:-1:1
        r = s==4 ? PAY[5] : 0.
        trip = [zeros(4-s);PAY[5]]
        smdp_q_update!(smdp,s,1,[r],s+1,s==4)
        smdp_q_update!(smdp,s,2,trip,5,true)
        smdp_q_update!(smdp,s,3,[PAY[s]],s,true)
        full_steps += 2+length(trip)
        # Both moving options begin with action 1. Only the first ends
        # after a single step. Cashing out always ends the episode.
        intra_option_update!(intra,s,1,r,s+1,s==4,[1,1,2],[1,0,1])
        intra_option_update!(intra,s,2,PAY[s],s,true,[1,1,2],nothing)
        primitive_steps += 2
    end
    for s in 1:4
        # Independently enumerate all reachable payout stops.
        best = maximum(GAMMA^max(0,min(t,4)-s)*PAY[t] for t in s+1:5)
        # Payout at 5 is received on leaving 4, without a fifth decision.
        truth = [best,GAMMA^(4-s),PAY[s]]
        @assert smdp.q[s] ≈ truth atol=1e-6
        @assert intra.q[s] ≈ truth atol=1e-6
    end
    println("option_rollout_steps=",full_steps," shared_primitive_steps=",primitive_steps)
    println("start_values=",smdp.q[1]," greedy_options=",argmax.([intra.q[s] for s in 1:3]))
    @assert argmax.([intra.q[s] for s in 1:3]) == [1,1,3]
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && ExitOrContinue.run()
