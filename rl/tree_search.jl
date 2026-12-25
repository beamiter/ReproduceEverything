# Edge statistics are always from the parent (acting player's) perspective.
struct _SearchNode
    legal::BitVector
    prior::Vector{Float64}
    visits::Vector{Int}
    total::Vector{Float64}
    children::Dict{Int,_SearchNode}
end

function _game_result(game,s)
    z = game.outcome(s)
    z === nothing && return nothing
    z isa Real && !(z isa Bool) && -1 <= z <= 1 ||
        throw(ArgumentError("outcome must be nothing or a payoff in [-1,1]"))
    return Float64(z)
end

function _legal_moves(game,s,width)
    legal = game.legal(s)
    legal isa AbstractVector{Bool} && any(legal) ||
        throw(ArgumentError("a live position needs a nonempty Boolean action mask"))
    width === nothing || length(legal)==width ||
        throw(DimensionMismatch("game action count must stay fixed"))
    return BitVector(legal)
end

function _expand(game,s,evaluate,width)
    legal = _legal_moves(game,s,width)
    n = length(legal)
    if evaluate === nothing
        prior = legal ./ count(legal)
        value = 0.0
    else
        prediction = evaluate(s)
        x,v = prediction.logits,prediction.value
        x isa AbstractVector{<:Real} && length(x)==n ||
            throw(DimensionMismatch("expected one logit per action"))
        v isa Real && isfinite(v) && -1 <= v <= 1 ||
            throw(ArgumentError("expected a value in [-1,1]"))
        scores = Float64.(x)
        all(isfinite,scores[legal]) || throw(ArgumentError("invalid legal action logits"))
        scores[.!legal] .= -Inf
        prior = softmax(scores;dims=1)
        value = Float64(v)
    end
    return _SearchNode(legal,prior,zeros(Int,n),zeros(n),Dict{Int,_SearchNode}()),value
end

function _tree_action(node,c,uct,rng)
    visits = sum(node.visits)
    if uct
        untried = findall(node.legal .& iszero.(node.visits))
        isempty(untried) || return rand(rng,untried)
    end
    best,action = -Inf,0
    for i in eachindex(node.visits)
        node.legal[i] || continue
        n = node.visits[i]
        bonus = uct ? sqrt(log(visits)/n) : node.prior[i]*sqrt(1.0+visits)/(1.0+n)
        score = (n==0 ? 0.0 : node.total[i]/n) + c*bonus
        if score>best
            best,action = score,i
        end
    end
    return action
end

function _rollout_value(game,s,width,remaining,rng)
    sign = 1.0
    for _ in 1:remaining
        moves = _legal_moves(game,s,width)
        s = game.play(s,rand(rng,findall(moves)))
        sign = -sign
        z = _game_result(game,s)
        z === nothing || return sign*z
    end
    return 0.0
end

function _tree_search(game,state,evaluate,simulations,exploration,max_depth,root_noise,rng)
    budget = _positive_integer("simulations",simulations)
    depth_limit = _positive_integer("max_depth",max_depth)
    c = Float64(exploration)
    isfinite(c) && c >= 0 || throw(ArgumentError("exploration must be finite and nonnegative"))
    0 <= root_noise <= 1 || throw(ArgumentError("root_noise must be in [0,1]"))
    _game_result(game,state) === nothing || throw(ArgumentError("terminal root"))
    root,_ = _expand(game,state,evaluate,nothing)
    width = length(root.legal)
    if root_noise>0
        # Normalized independent exponentials are Dirichlet(1,...,1).
        noise = randexp(rng,count(root.legal))
        root.prior .*= 1-root_noise
        root.prior[root.legal] .+= root_noise .* (noise ./ sum(noise))
    end
    uct = evaluate === nothing
    path = Tuple{_SearchNode,Int}[]
    for _ in 1:budget
        empty!(path)
        s,node = state,root
        value = 0.0
        for depth in 1:depth_limit
            a = _tree_action(node,c,uct,rng)
            push!(path,(node,a))
            s = game.play(s,a)
            result = _game_result(game,s)
            if result !== nothing
                value = result
                break
            end
            depth == depth_limit && break
            if !haskey(node.children,a)
                child,estimate = _expand(game,s,evaluate,width)
                node.children[a] = child
                value = uct ? _rollout_value(game,s,width,depth_limit-depth,rng) : estimate
                break
            end
            node = node.children[a]
        end
        for (parent,a) in Iterators.reverse(path)
            value = -value
            parent.visits[a] += 1
            parent.total[a] += value
        end
    end
    visits = root.visits
    q = root.total ./ max.(1,visits)
    return (;action=argmax(visits),visits,q,policy=visits ./ budget,
            prior=root.prior,legal=root.legal,value=sum(root.total)/budget)
end

"""
    uct_search(game, state; simulations=128, exploration=sqrt(2), max_depth=256, rng)

Monte Carlo tree search with UCT and uniform random rollouts. Use a
deterministic, strictly alternating, two-player zero-sum game. Its pure
callbacks are game.legal(s) (fixed-width Boolean mask), game.play(s,a)
(new position), and game.outcome(s) (nothing if live, otherwise payoff
in [-1,1] to the player to move, even at terminal positions). A live
depth cutoff counts as a draw. Entries of q for unvisited moves are 0.
Return the most visited action and root edge statistics.
"""
function uct_search(game,state;simulations::Integer=128,exploration::Real=sqrt(2),
                    max_depth::Integer=256,rng::AbstractRNG=Random.default_rng())
    return _tree_search(game,state,nothing,simulations,exploration,max_depth,0.,rng)
end

"""
    puct_search(game, state, evaluate; simulations=128, exploration=1.5,
                root_noise=0, max_depth=256, rng)

Prior-guided search with the same game and result as uct_search.
evaluate(s) returns (logits=vector, value=scalar) for the player to move.
Use the evaluator only on first expansion. Blend a fraction root_noise
of Dirichlet(1) noise into the legal root priors for exploration.
"""
function puct_search(game,state,evaluate;simulations::Integer=128,exploration::Real=1.5,
                     root_noise::Real=0,max_depth::Integer=256,
                     rng::AbstractRNG=Random.default_rng())
    evaluate === nothing && throw(ArgumentError("PUCT needs an evaluator"))
    return _tree_search(game,state,evaluate,simulations,exploration,max_depth,root_noise,rng)
end
