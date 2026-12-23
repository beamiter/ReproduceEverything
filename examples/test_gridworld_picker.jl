# julia --startup-file=no examples/test_gridworld_picker.jl [--archive DIR]
using Test
include("gridworld_picker.jl")
include("gridworld_archive.jl")
using .GridWorldPicker

function safe_table(picker)
    # Small synthetic grid routes right, then down to its goal at (3,3).
    q = fill(-2.,4,length(picker.cells))
    for (i,(r,c)) in enumerate(picker.cells)
        a = c<3 && (r,c+1)!=(2,2) ? 4 : 2
        q[a,i] = r+c
    end
    q
end

@testset "Streaming checkpoint picker" begin
    picker = Picker((3,3),(2,2),(3,3))
    q = safe_table(picker)
    good = update!(picker,100,q;payload=[1,2])
    @test good.cycle_safe && good.eligible && !good.fallback
    @test good.violations==0 && good.picked.update==100
    repeated = update!(picker,200,q)
    @test repeated.picked.update==100 # earliest residual tie
    q[1,1]=99.
    good.picked.q[1,1]=88.
    good.picked.actions[1]=3
    good.picked.payload[1]=9
    @test repeated.picked.q[1,1]==-2.
    @test repeated.picked.payload==[1,2]
    @test repeated.picked.actions[1]==4
    repeated.picked.q[1,1]=77.
    @test update!(picker,300,safe_table(picker)).picked.q[1,1]==-2.

    fallback = Picker((3,3),(2,2),(3,3))
    cycle = zeros(4,length(fallback.cells)) # first tie points up, clamped at row 1
    one = update!(fallback,1,cycle)
    two = update!(fallback,2,cycle)
    @test !one.cycle_safe && !one.eligible && one.fallback
    @test one.picked.update==1 && two.picked.update==2
    trap = safe_table(fallback)
    i = findfirst(==((2,1)),fallback.cells)
    trap[:,i].=-9.
    trap[4,i]=1.
    @test !update!(fallback,3,trap).cycle_safe
    @test !update!(fallback,4,trap).eligible
    @test update!(fallback,5,safe_table(fallback)).picked.update==5
    @test update!(fallback,6,cycle).picked.update==5

    ascent = Picker((3,3),(2,2),(3,3);rule=:ascent)
    @test update!(ascent,1,safe_table(ascent)).eligible
    flat = safe_table(ascent)
    for j in axes(flat,2)
        flat[argmax(view(flat,:,j)),j]=1.
    end
    r = update!(ascent,2,flat)
    @test r.cycle_safe && r.violations>0 && !r.eligible && !r.fallback
    @test r.picked.update==1
    unconstrained = Picker((3,3),(2,2),(3,3);rule=:residual)
    @test update!(unconstrained,1,cycle).eligible

    original = deepcopy(picker.latest.q)
    for k in (0,-1,100,300,true,NaN)
        @test_throws ArgumentError update!(picker,k,original)
    end
    @test_throws DimensionMismatch update!(picker,400,zeros(4,1))
    bad = copy(original); bad[1]=NaN
    @test_throws ArgumentError update!(picker,400,bad)
    bad[1]=Inf
    @test_throws ArgumentError update!(picker,400,bad)
    @test picker.last_update==300 && picker.latest.q==original
    @test_throws ArgumentError Picker((0,3),(1,1),(1,2))
    @test_throws ArgumentError Picker((typemax(Int),2),(1,1),(1,2))
    @test_throws ArgumentError Picker((3,3),(2,2),(2,2))
    @test_throws ArgumentError Picker((3,3),(4,2),(3,3))
    @test_throws ArgumentError Picker((3,3),(2,2),(3,3);rule=:unknown)
end

@testset "Per-start detour budget" begin
    grid = ((3,3),(2,2),(3,3))
    strict = Picker(grid...;rule=:bounded)
    q = safe_table(strict)
    # From (2,1), going up instead of down adds two steps. Scale the table
    # so the detour has a better residual than the all-shortest checkpoint.
    detour = q ./ 10
    detour[1,2],detour[2,2] = detour[2,2],detour[1,2]
    first = update!(strict,1,detour)
    @test first.cycle_safe && !first.eligible && first.fallback
    @test first.routes.reached==7 && first.routes.shortest==6
    @test first.routes.max_extra_steps==2 && first.routes.worst_start==(2,1)
    @test first.picked.routes==first.routes
    best = update!(strict,2,q;payload="shortest")
    @test best.eligible && !best.fallback && best.picked.update==2
    @test best.routes.max_extra_steps==0 && best.routes.worst_start==(1,1)
    rejected = update!(strict,3,detour)
    @test rejected.residual<best.residual && !rejected.eligible && !rejected.fallback
    @test rejected.routes==first.routes && rejected.picked.routes==best.routes
    @test rejected.picked.residual==best.residual && rejected.picked.payload=="shortest"
    @test update!(strict,4,q).picked.update==2

    for budget in (1,2,typemax(Int))
        picker = Picker(grid...;rule=:bounded,max_extra_steps=budget)
        update!(picker,1,q)
        choice = update!(picker,2,detour)
        @test choice.eligible==(budget>=2)
        @test choice.picked.update==(budget>=2 ? 2 : 1)
        @test !update!(picker,3,zeros(size(q))).eligible
    end
    # The trap splits this one-dimensional grid. The isolated cell must
    # not be counted as shortest, even with the largest possible budget.
    split_grid = Picker((1,4),(1,2),(1,4);rule=:bounded,max_extra_steps=typemax(Int))
    right = zeros(4,2)
    right[4,:] .= 1
    blocked = update!(split_grid,1,right)
    @test blocked.fallback && !blocked.eligible && !blocked.cycle_safe
    @test blocked.routes.reached==blocked.routes.shortest==1
    @test blocked.routes.max_extra_steps===nothing && blocked.routes.worst_start==(1,1)
    @test trace_route(split_grid,blocked.picked) ==
          (;cells=[(1,1),(1,2)],actions=[4],steps=1,outcome=:trap,shortest_steps=nothing,extra_steps=nothing)

    for invalid in (-1,true,1.5,Inf,NaN,"0",nothing,big(typemax(Int))+1)
        @test_throws ArgumentError Picker(grid...;rule=:bounded,max_extra_steps=invalid)
    end
    @test_throws ArgumentError Picker(grid...;max_extra_steps=2)
end

@testset "Trace a selected checkpoint" begin
    picker = Picker((3,3),(2,2),(3,3);rule=:bounded)
    q = safe_table(picker)
    q[4,2] = 9 # walk into the trap from (2,1)
    trapped = update!(picker,1,q)
    @test trace_route(picker,trapped.picked) ==
          (;cells=[(2,1),(2,2)],actions=[4],steps=1,outcome=:trap,shortest_steps=3,extra_steps=nothing)
    q[1,2] = 10 # enter a two-cell loop from (2,1)
    q[3,4] = 9
    loop = update!(picker,2,q)
    @test trace_route(picker,loop.picked,(2,1)) ==
          (;cells=[(2,1),(1,1),(1,2),(1,1)],actions=[1,4,3],steps=3,outcome=:cycle,
           shortest_steps=3,extra_steps=nothing)
    wall = update!(picker,3,zeros(size(q)))
    @test trace_route(picker,wall.picked).cells==[(1,1),(1,1)]
    @test trace_route(picker,wall.picked).outcome==:cycle
    update!(picker,4,safe_table(picker))
    selected = update!(picker,5,q).picked
    @test selected.update==4
    @test trace_route(picker,selected) ==
          (;cells=[(1,1),(1,2),(1,3),(2,3),(3,3)],actions=[4,4,2,2],steps=4,outcome=:goal,
           shortest_steps=4,extra_steps=0)
    @test trace_route(picker,selected,[3,2]).steps==1
    for invalid in ((0,1),(4,1),(2,2),(3,3),(1,),(true,1),(1.0,1),nothing)
        @test_throws ArgumentError trace_route(picker,selected,invalid)
    end
    selected.actions[1] = 5
    @test_throws ArgumentError trace_route(picker,selected)
    pop!(selected.actions)
    @test_throws DimensionMismatch trace_route(picker,selected)

    # Actions restored at update 4,500 for seed 9708 in the transfer study.
    # Replay this fixed case even when --archive points to a fresh CPU run.
    policy = "4444444444444444444242244242444444144242224442422242444222242242222222"
    model = Picker((8,9),(4,5),(8,9);rule=:bounded,max_extra_steps=2)
    table = Float32[a==action-'0' for a in 1:4, action in policy]
    result = update!(model,4500,table)
    @test result.eligible && result.routes.shortest==61
    route = trace_route(model,result.picked,(2,1))
    @test route.outcome==:goal && route.steps==16 && route.shortest_steps==14
    @test route.extra_steps==2 && route.cells[end]==(8,9)
    @test route.actions==[4,4,4,2,4,1,4,2,2,4,4,2,4,2,2,2]
end

@testset "All greedy policies on a 3×3 grid with a trap above the goal" begin
    picker = Picker((3,3),(2,3),(3,3);rule=:bounded,max_extra_steps=2)
    moves = ((-1,0),(1,0),(0,-1),(0,1))
    cells = [(1,1),(2,1),(3,1),(1,2),(2,2),(3,2),(1,3)]
    # (1,3) must go around (2,3), so Manhattan distance would be wrong.
    distances = [4,3,2,3,2,1,4]
    @test picker.cells==cells && picker.distances==distances
    for (k,actions) in enumerate(Iterators.product(ntuple(_ -> 1:4,7)...))
        # Replay each start independently without sharing suffixes or edges.
        extras = map(eachindex(cells)) do i
            cell = cells[i]
            for step in 1:length(cells)
                move = moves[actions[findfirst(==(cell),cells)]]
                cell = clamp.(cell .+ move,1,3)
                cell==(3,3) && return step-distances[i]
                cell==(2,3) && break
            end
            return Inf
        end
        worst = maximum(extras)
        q = Float32[a==actions[i] for a in 1:4, i in eachindex(cells)]
        result = update!(picker,k,q)
        routes = result.routes
        @test (routes.reached,routes.shortest,routes.max_extra_steps,routes.worst_start,result.eligible) ==
              (count(isfinite,extras),count(iszero,extras),isfinite(worst) ? worst : nothing,
               cells[argmax(extras)],worst<=2)
    end
end

function archive_check(directory)
    trial = nothing
    pickers = nothing
    @testset "Python transfer archive" begin
        checked = foreach_checkpoint(directory) do key, q, getfieldrow, dimensions, trap, goal
            k = last(key)
            if trial!=key[1:4]
                trial = key[1:4]
                pickers = [Picker(dimensions,trap,goal;rule) for rule in (:residual,:ascent,:graph)]
            end
            actions = join(argmax.(eachcol(q)))
            @test actions==getfieldrow("actions")
            for (picker,column) in zip(pickers,("residual_pick","ascent_pick","graph_pick"))
                r = update!(picker,k,q)
                @test r.picked.update==parse(Int,getfieldrow(column))
                @test isapprox(r.residual,parse(Float64,getfieldrow("residual"));rtol=2e-14,atol=1e-15)
                @test r.cycle_safe==(getfieldrow("cycle_safe")=="1")
                @test r.routes.reached==parse(Int,getfieldrow("successes"))
                @test r.routes.shortest==parse(Int,getfieldrow("shortest"))
                @test r.violations==parse(Int,getfieldrow("violations"))
                @test r.eligible==(picker.rule==:residual || (picker.rule==:graph ? r.cycle_safe : r.violations==0))
                @test picker.first_update==parse(Int,getfieldrow("frozen"))
                @test join(argmax.(eachcol(r.picked.q)))==join(r.picked.actions)
                @test trace_route(picker,r.picked).extra_steps==r.picked.routes.max_extra_steps
            end
        end
        @test checked==5510
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__) && !isempty(ARGS)
    length(ARGS)==2 && first(ARGS)=="--archive" || error("use --archive DIR")
    archive_check(last(ARGS))
end
