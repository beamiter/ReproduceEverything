"""Streaming checkpoint selection using a fixed grid transition model and supplied Q tables."""
module GridWorldPicker
export Picker, update!, trace_route

struct Routes
    reached::Int
    shortest::Int
    max_extra_steps::Union{Nothing,Int}
    worst_start::Tuple{Int,Int}
end

struct Snapshot
    update::Int
    q::Matrix{Float64}
    actions::Vector{Int}
    payload::Any
    residual::Float64
    routes::Routes
end

mutable struct Picker
    cells::Vector{Tuple{Int,Int}}
    edges::Matrix{Int}  # 0 is goal, -1 is trap, positive entries are state indices.
    trap::Tuple{Int,Int}
    goal::Tuple{Int,Int}
    distances::Vector{Int}
    rule::Symbol
    max_extra_steps::Int
    last_update::Int
    first_update::Int
    latest::Union{Nothing,Snapshot}
    best::Union{Nothing,Snapshot}
    best_residual::Float64
end

function goal_distances(edges)
    # Nonterminal moves are reversible. Seed BFS with all goal neighbors,
    # skipping the trap. A disconnected cell keeps its -1 sentinel.
    distances = fill(-1,size(edges,2))
    queue = Int[]
    for i in axes(edges,2)
        if 0 in view(edges,:,i)
            distances[i] = 1
            push!(queue,i)
        end
    end
    head = 1
    while head <= length(queue)
        i = queue[head]
        head += 1
        for j in view(edges,:,i)
            if j>0 && distances[j]==-1
                distances[j] = distances[i]+1
                push!(queue,j)
            end
        end
    end
    return distances
end

"""
    Picker(size, trap, goal; rule=:graph, max_extra_steps=0)

Use one picker per training trajectory. Coordinates are one-based, moves
are up/down/left/right with clamped walls, and rewards and discount match
the GridWorld study. Graph eligibility guarantees goal reachability on this
deterministic map. With `rule=:bounded`, every start must also reach the
goal within `max_extra_steps` of its shortest trap-free path. A budget of
zero requires shortest paths everywhere. The default `:graph` has no
detour limit.
"""
function Picker(size,trap,goal;rule=:graph,max_extra_steps=0)
    rule in (:graph,:ascent,:residual,:bounded) || throw(ArgumentError("unknown selection rule"))
    max_extra_steps isa Integer && !(max_extra_steps isa Bool) && 0<=max_extra_steps<=typemax(Int) ||
        throw(ArgumentError("max_extra_steps must be a nonnegative integer that fits in Int"))
    rule==:bounded || max_extra_steps==0 || throw(ArgumentError("a detour budget requires rule=:bounded"))
    length(size)==length(trap)==length(goal)==2 || throw(ArgumentError("expected two-dimensional grid coordinates"))
    all(x -> x isa Integer && !(x isa Bool) && x>0,size) || throw(ArgumentError("invalid grid size"))
    for cell in (trap,goal)
        all(i -> cell[i] isa Integer && !(cell[i] isa Bool) && 1<=cell[i]<=size[i],1:2) ||
            throw(ArgumentError("terminal outside grid"))
    end
    prod(big.(size)) <= div(typemax(Int),4) || throw(ArgumentError("grid is too large"))
    size,trap,goal = Tuple(Int.(size)),Tuple(Int.(trap)),Tuple(Int.(goal))
    trap!=goal || throw(ArgumentError("goal and trap must differ"))
    cells = [(r,c) for c in 1:size[2] for r in 1:size[1] if (r,c)!=trap && (r,c)!=goal]
    isempty(cells) && throw(ArgumentError("grid needs a nonterminal cell"))
    indices = Dict(cell=>i for (i,cell) in enumerate(cells))
    directions = ((-1,0),(1,0),(0,-1),(0,1))
    edges = Matrix{Int}(undef,4,length(cells))
    for (i,cell) in enumerate(cells), (a,d) in enumerate(directions)
        next = (clamp(cell[1]+d[1],1,size[1]),clamp(cell[2]+d[2],1,size[2]))
        edges[a,i] = next==goal ? 0 : next==trap ? -1 : indices[next]
    end
    Picker(cells,edges,trap,goal,goal_distances(edges),rule,Int(max_extra_steps),0,0,nothing,nothing,Inf)
end

function route_stats(picker,actions)
    # -1 is unseen, 0 is active or failed, positive counts lead to the goal.
    # Reusing a solved suffix keeps all start lengths linear in the grid size.
    steps = fill(-1,length(actions))
    path = Int[]
    for start in eachindex(actions)
        steps[start]==-1 || continue
        empty!(path)
        current = start
        while current>0 && steps[current]==-1
            steps[current]=0
            push!(path,current)
            current=picker.edges[actions[current],current]
        end
        # A trap, a cycle or a previously failed suffix leaves the entire path at zero.
        (current==-1 || (current>0 && steps[current]==0)) && continue
        remaining = current==0 ? 0 : steps[current]
        for node in Iterators.reverse(path)
            remaining += 1
            steps[node] = remaining
        end
    end
    reached = count(>(0),steps)
    shortest = count(i -> steps[i]==picker.distances[i],eachindex(steps))
    failed = findfirst(iszero,steps)
    failed===nothing || return Routes(reached,shortest,nothing,picker.cells[failed])
    extra,worst = findmax(i -> steps[i]-picker.distances[i],eachindex(steps))
    return Routes(reached,shortest,extra,picker.cells[worst])
end

function diagnostics(q,picker)
    edges = picker.edges
    n = size(q,2)
    actions = [argmax(view(q,:,i)) for i in 1:n]
    values = [q[actions[i],i] for i in 1:n]
    gamma,reward = Float64(0.9f0),Float64(-0.02f0)
    residual = 0.
    violations = 0
    for i in 1:n
        for a in 1:4
            next = edges[a,i]
            target = next==0 ? 1. : next==-1 ? -1. : reward+gamma*values[next]
            residual = max(residual,abs(target-q[a,i]))
        end
        next = edges[actions[i],i]
        violations += next==-1 || (next>0 && values[next]<=values[i])
    end
    isfinite(residual) || throw(ArgumentError("Bellman residual overflows Float64"))
    routes = route_stats(picker,actions)
    return (;actions,residual,violations,routes,cycle_safe=routes.reached==n)
end

"""
    update!(picker,k,Q;payload=nothing)

Process one strictly increasing positive update. Q is action × nonterminal state,
with cells in column-major order. Copies Q and payload, retaining the earliest
minimum residual eligible snapshot. Until one qualifies, returns the latest.
The returned snapshot is also copied so callers cannot mutate retained state.
Eligibility uses graph safety, bounded detours, strict greedy value ascent,
or every candidate, according to `rule=:graph`, `:bounded`, `:ascent`, or
`:residual`. Both `result.routes` and `result.picked.routes` report counts
of starts reaching the goal (`reached`) and taking shortest paths (`shortest`).
`max_extra_steps` is the largest detour, or `nothing` if any route fails.
`worst_start` is the first failed start, otherwise the first start with the
largest detour, in `picker.cells` order.
"""
function update!(picker::Picker,k,Q::AbstractMatrix{<:Real};payload=nothing)
    k isa Integer && !(k isa Bool) && 0<k<=typemax(Int) && k>picker.last_update ||
        throw(ArgumentError("updates must be positive and strictly increasing"))
    size(Q)==size(picker.edges) || throw(DimensionMismatch("Q must have four actions and one column per nonterminal cell"))
    q = Matrix{Float64}(Q)
    all(isfinite,q) || throw(ArgumentError("Q must be finite in Float64"))
    info = diagnostics(q,picker)
    eligible = picker.rule==:residual ||
               (picker.rule==:ascent && info.violations==0) ||
               (picker.rule==:graph && info.cycle_safe) ||
               (picker.rule==:bounded && info.cycle_safe && info.routes.max_extra_steps<=picker.max_extra_steps)
    snapshot = Snapshot(Int(k),q,info.actions,deepcopy(payload),info.residual,info.routes)
    if eligible && (picker.best===nothing || info.residual<picker.best_residual)
        picker.best = snapshot
        picker.best_residual = info.residual
    end
    picker.latest = snapshot
    picker.last_update = Int(k)
    picker.first_update==0 && (picker.first_update=Int(k))
    fallback = picker.best===nothing
    picked = deepcopy(fallback ? snapshot : picker.best)
    return (;picked=(;update=picked.update,q=picked.q,actions=picked.actions,payload=picked.payload,
                      residual=picked.residual,routes=picked.routes),
            residual=info.residual,eligible,fallback,cycle_safe=info.cycle_safe,violations=info.violations,
            routes=info.routes)
end

"""
    trace_route(picker, picked, start=picked.routes.worst_start)

Replay a nonterminal start using `result.picked` from this picker. The cell
sequence includes the start and ends at the goal, trap or first repeated
cell (`outcome` is `:goal`, `:trap` or `:cycle`). The action at index i moves
from cells[i] to cells[i+1]. `shortest_steps` is `nothing` if the trap
disconnects the start from the goal. Only arrivals have `extra_steps`.
"""
function trace_route(picker::Picker,picked,start=picked.routes.worst_start)
    valid = start isa Union{Tuple,AbstractVector} && length(start)==2 &&
            all(x -> x isa Integer && !(x isa Bool),start)
    current = valid ? findfirst(==(Tuple(start)),picker.cells) : nothing
    current===nothing && throw(ArgumentError("start must be a nonterminal grid cell"))
    length(picked.actions)==length(picker.cells) ||
        throw(DimensionMismatch("expected one action per nonterminal cell"))
    all(a -> a isa Integer && !(a isa Bool) && 1<=a<=4,picked.actions) ||
        throw(ArgumentError("expected action indices in 1:4"))

    distance = picker.distances[current]
    shortest_steps = distance<0 ? nothing : distance
    seen = falses(length(picker.cells))
    cells = [picker.cells[current]]
    actions = Int[]
    while current>0 && !seen[current]
        seen[current] = true
        action = picked.actions[current]
        push!(actions,action)
        current = picker.edges[action,current]
        push!(cells,current==0 ? picker.goal : current==-1 ? picker.trap : picker.cells[current])
    end
    steps = length(actions)
    outcome = current==0 ? :goal : current==-1 ? :trap : :cycle
    extra_steps = outcome==:goal ? steps-shortest_steps : nothing
    return (;cells,actions,steps,outcome,shortest_steps,extra_steps)
end
end
