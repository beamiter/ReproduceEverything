# julia -O0 --startup-file=no --project=rl examples/tree_search.jl
module LastReply
using Random
include(joinpath(@__DIR__,"..","rl","rl_final.jl"))
using .JuliaFunRL

# Take a draw or let the opponent reply. Only reply 8 beats us, but a
# rational opponent can always pick it. Terminal payoffs use side to move.
legal(s) = s==:root ? collect(1:8) .<= 2 : trues(8)
function play(s,a)
    @assert legal(s)[a]
    s==:root && return a==1 ? :draw : :reply
    return a==8 ? :loss : :win
end
result(s) = s==:draw ? 0 : s==:loss ? -1 : s==:win ? 1 : nothing
const GAME = (;legal,play,outcome=result)
# The prior favors the risky move at the root, but also represents
# the strong reply at the opponent's turn. The leaf value starts neutral.
evaluate(s) = (;logits=[i==(s==:root ? 2 : 8) ? log(4.) : 0. for i in 1:8],value=0.)

function run()
    println("random_opponent_risky_value=",6/8," perfect_opponent_risky_value=-1")
    uct = uct_search(GAME,:root;simulations=512,rng=MersenneTwister(464))
    puct = puct_search(GAME,:root,evaluate;simulations=512)
    for (name,r) in (("UCT",uct),("PUCT",puct))
        println(name," visits=",r.visits[1:2]," q=",r.q[1:2]," choice=",r.action)
        @assert sum(r.visits)==512 && all(iszero,r.visits[3:end])
        @assert r.action==1 && r.q[1]==0 && r.q[2]<0
    end
end
end

abspath(PROGRAM_FILE)==(@__FILE__) && LastReply.run()
