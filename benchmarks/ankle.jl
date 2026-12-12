# julia --startup-file=no benchmarks/ankle.jl [--compare | --smoke]
# Compare with the standalone implementation in c3363cd when that commit
# is available locally. The default and smoke paths need no Git history.
using LinearAlgebra, Statistics
include(joinpath(@__DIR__, "..", "ankle", "src", "ParallelAnkle.jl"))
using .ParallelAnkle

module PreviousAnkle end

function previous_version()
    root = dirname(@__DIR__)
    revision = "c3363cd4378cfb55742dfa149f15207c190406de:ankle/src/ParallelAnkle.jl"
    source = read(`git -C $root show $revision`, String)
    Base.include_string(PreviousAnkle, source, revision)
    return nothing
end

function sample(n)
    t = collect(range(0., 32.; length=n))
    q = permutedims(hcat(0.18sin.(t), 0.11cos.(2t)))
    v = permutedims(hcat(0.18cos.(t), -0.22sin.(2t)))
    a = permutedims(hcat(-0.18sin.(t), -0.44cos.(2t)))
    return t, q, v, a
end

function verify(plan, reference, q, v, a)
    g = g1_geometry()
    @assert all(plan.valid) && all(reference.valid)
    @assert plan.times == reference.times && plan.ankle_positions == reference.ankle_positions
    @assert maximum(abs, plan.rod_errors) < 1e-12
    for field in (:motor_positions, :motor_velocities, :transmissions, :rod_errors)
        x, y = getproperty(plan, field), getproperty(reference, field)
        @assert maximum(abs, x-y) < 1e-12
    end
    err = 0.
    for i in eachindex(plan.times)
        d, old = plan.diagnostics[i], reference.diagnostics[i]
        @assert (d.status, d.seed_source) == (old.status, old.seed_source)
        @assert isapprox(d.transmission_condition, old.transmission_condition; rtol=1e-12)
        # Differentiate IK along the known quadratic Taylor expansion of
        # joint position to check the analytic acceleration independently.
        ik(h) = inverse_kinematics(g, q[:,i]+h*v[:,i]+h^2/2*a[:,i]; seed=plan.motor_positions[:,i])
        h = 0.003
        fd = (-ik(2h)+16ik(h)-30ik(0.)+16ik(-h)-ik(-2h))/(12h^2)
        err = max(err, maximum(abs, fd-plan.motor_accelerations[:,i]))
    end
    @assert err < 1e-8
    println("frames=$(length(plan.times)) maximum acceleration discrepancy=$err rad/s²")
end

# Alternate the order after warming every path. Compare velocity-only
# results on both versions, and measure the extra acceleration path apart.
function compare(legacy, n, smoke)
    t, q, v, a = sample(n)
    g = g1_geometry()
    velocity() = analyze_trajectory(g,t,q; ankle_velocities=v)
    acceleration() = analyze_trajectory(g,t,q; ankle_velocities=v, ankle_accelerations=a)
    old_g = legacy.g1_geometry()
    baseline() = legacy.analyze_trajectory(old_g,t,q; ankle_velocities=v)
    verify(acceleration(), baseline(), q, v, a)
    smoke && return
    paths = legacy === ParallelAnkle ? [velocity,acceleration] : [baseline,velocity,acceleration]
    labels = legacy === ParallelAnkle ? ["velocity","acceleration"] : ["c3363cd","velocity","acceleration"]
    for path in paths
        for _ in 1:3
            @assert all(path().valid)
        end
    end
    seconds = zeros(length(paths), 12)
    bytes = similar(seconds)
    GC.gc()
    for k in axes(seconds,2)
        for i in (isodd(k) ? eachindex(paths) : reverse(eachindex(paths)))
            m = @timed paths[i]()
            @assert all(m.value.valid)
            seconds[i,k],bytes[i,k] = m.time,m.bytes
        end
    end
    for (i,label) in enumerate(labels)
        println(label," median ms=",1000median(seconds[i,:])," median bytes=",Int(median(bytes[i,:])))
    end
    if legacy !== ParallelAnkle
        println("velocity speedup=",median(seconds[1,:])/median(seconds[2,:]),
                " allocation ratio=",median(bytes[1,:])/median(bytes[2,:]))
    end
end

isempty(ARGS) || ARGS in (["--smoke"],["--compare"]) || error("pass --smoke or --compare")
BLAS.set_num_threads(1)
println("Julia ",VERSION," threads=",Threads.nthreads()," BLAS threads=",BLAS.get_num_threads())
ARGS == ["--compare"] && previous_version()
compare(ARGS == ["--compare"] ? PreviousAnkle.ParallelAnkle : ParallelAnkle,
        ARGS == ["--smoke"] ? 51 : 4096, ARGS == ["--smoke"])
