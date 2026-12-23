"""
    foreach_checkpoint(f, directory)

Read the transfer study's records and little-endian Float32 Q tables in
lockstep. For every row call `f(key, q, getfieldrow, dimensions, trap, goal)`.
The key is (layout, seed, alpha, schedule, updates). Return the record count.
"""
function foreach_checkpoint(f, directory)
    lines = split(chomp(String(read(`gzip -dc $(joinpath(directory,"records.csv.gz"))`))),'\n')
    names = split(first(lines),',')
    fields = Dict(name=>i for (i,name) in enumerate(names))
    streams = Dict{String,IOBuffer}()
    previous_key = nothing
    for line in Iterators.drop(lines,1)
        row = split(line,',')
        length(row)==length(fields) || error("malformed checkpoint record")
        getfieldrow(name) = row[fields[name]]
        layout = getfieldrow("layout")
        seed = parse(Int,getfieldrow("seed"))
        alpha,schedule = getfieldrow("alpha"),getfieldrow("schedule")
        k = parse(Int,getfieldrow("updates"))
        key = (layout,seed,alpha,schedule,k)
        previous_key===nothing || isless(previous_key,key) || error("unexpected checkpoint order at $key")
        previous_key = key
        occursin(r"^(4x4|5x6|8x9)-(center|gate)$",layout) || error("unknown layout $layout")
        if !haskey(streams,layout)
            path = joinpath(directory,layout*".f32.gz")
            streams[layout]=IOBuffer(read(`gzip -dc $path`))
        end
        h,w = parse.(Int,split(first(split(layout,'-')),'x'))
        trap = endswith(layout,"gate") ? (h-1,w) : (cld(h,2),cld(w,2))
        n = h*w-2
        words = read!(streams[layout],Vector{UInt32}(undef,4n))
        q = reshape(reinterpret(Float32,ltoh.(words)),4,n)
        f(key,q,getfieldrow,(h,w),trap,(h,w))
    end
    all(eof,values(streams)) || error("trailing Q values in checkpoint archive")
    return length(lines)-1
end
