"""Linux RSS probe for repeated creation and closing of the G1 training world."""
module RPLMemory
using RPL, JSON3, Random, Libdl

function rss_mib()
    status = read("/proc/self/status",String)
    row = match(r"(?m)^VmRSS:\s+(\d+)\s+kB",status)
    isnothing(row) && error("VmRSS is unavailable")
    return parse(Int,row.captures[1])/1024
end

function measure(root; rounds=8)
    Sys.islinux() || error("this probe requires Linux procfs")
    rounds >= 2 || throw(ArgumentError("need at least two worlds"))
    # Optional glibc trim separates live memory from allocator reserves. The
    # simulation itself does not force GC or invoke malloc_trim.
    trim = Libdl.dlsym_e(Libdl.dlopen(""),:malloc_trim)
    rows = NamedTuple[]
    for i in 1:rounds
        terrain = RPL.Terrain(:stairs_up;rng=Xoshiro(i))
        s = RPL.Simulator(root;terrain)
        loaded = try
            rss_mib()
        finally
            close(s)
        end
        closed = rss_mib()
        GC.gc()
        collected = rss_mib()
        trim == C_NULL || ccall(trim,Cint,(Csize_t,),0)
        push!(rows,(;iteration=i,loaded,closed,collected,trimmed=rss_mib()))
    end
    return (;julia=string(VERSION),unit="MiB",malloc_trim=(trim != C_NULL),rounds,rows)
end
if abspath(PROGRAM_FILE)==(@__FILE__)
    1 <= length(ARGS) <= 2 || error("usage: memory.jl RPL_ROOT [ROUNDS]")
    JSON3.pretty(measure(ARGS[1];rounds=parse(Int,get(ARGS,2,"8"))))
    println()
end
end
