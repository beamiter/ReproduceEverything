# julia --startup-file=no examples/test_gridworld_picker.jl [--archive DIR]
using Test
include("gridworld_picker.jl")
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

function archive_check(directory)
    lines = split(chomp(String(read(`gzip -dc $(joinpath(directory,"records.csv.gz"))`))),'\n')
    names = split(first(lines),',')
    fields = Dict(name=>i for (i,name) in enumerate(names))
    streams = Dict{String,IOBuffer}()
    trial = nothing
    pickers = nothing
    checked = 0
    previous_key = nothing
    @testset "Python transfer archive" begin
        for line in lines[2:end]
            row = split(line,',')
            getfieldrow(name) = row[fields[name]]
            layout = getfieldrow("layout")
            seed = parse(Int,getfieldrow("seed"))
            alpha,schedule = getfieldrow("alpha"),getfieldrow("schedule")
            k = parse(Int,getfieldrow("updates"))
            key = (layout,seed,alpha,schedule,k)
            @test previous_key===nothing || isless(previous_key,key)
            previous_key = key
            if !haskey(streams,layout)
                path = joinpath(directory,layout*".f32.gz")
                streams[layout]=IOBuffer(read(`gzip -dc $path`))
            end
            h,w = parse.(Int,split(first(split(layout,'-')),'x'))
            trap = endswith(layout,"gate") ? (h-1,w) : (cld(h,2),cld(w,2))
            if trial!=(layout,seed,alpha,schedule)
                trial=(layout,seed,alpha,schedule)
                pickers = [Picker((h,w),trap,(h,w);rule) for rule in (:residual,:ascent,:graph)]
            end
            n = length(first(pickers).cells)
            words = read!(streams[layout],Vector{UInt32}(undef,4n))
            q = reshape(reinterpret(Float32,ltoh.(words)),4,n)
            actions = join(argmax.(eachcol(q)))
            @test actions==getfieldrow("actions")
            for (picker,column) in zip(pickers,("residual_pick","ascent_pick","graph_pick"))
                r = update!(picker,k,q)
                @test r.picked.update==parse(Int,getfieldrow(column))
                @test isapprox(r.residual,parse(Float64,getfieldrow("residual"));rtol=2e-14,atol=1e-15)
                @test r.cycle_safe==(getfieldrow("cycle_safe")=="1")
                @test r.violations==parse(Int,getfieldrow("violations"))
                @test r.eligible==(picker.rule==:residual || (picker.rule==:graph ? r.cycle_safe : r.violations==0))
                @test picker.first_update==parse(Int,getfieldrow("frozen"))
                @test join(argmax.(eachcol(r.picked.q)))==join(r.picked.actions)
            end
            checked+=1
        end
        @test checked==5510
        @test all(eof,values(streams))
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__) && !isempty(ARGS)
    length(ARGS)==2 && first(ARGS)=="--archive" || error("use --archive DIR")
    archive_check(last(ARGS))
end
