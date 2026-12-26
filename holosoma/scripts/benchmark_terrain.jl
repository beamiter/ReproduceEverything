# Factorial comparison: same standing reset, controller, gains and reference
# clock. Only the collision scene and the specified reference vary per policy.
using Holosoma, JSON3, LinearAlgebra, Statistics, SHA
BLAS.set_num_threads(1)

function gap_metrics(gaps)
    foot = vec(minimum(gaps[1:2,:],dims=1))
    rest = gaps[3,:]
    stats(d) = (over_1mm=count(<(-.001),d),over_1cm=count(<(-.01),d),
                worst_m=max(0.,-minimum(d)),worst_frame=minimum(d)<0 ? argmin(d)-1 : nothing)
    (feet=stats(foot),other=stats(rest),both_feet_over_2cm=count(>(.02),foot))
end

function trial(p,dir,terrain,reference,spawn)
    file = "$(p.name)-$terrain-$reference.jsonl"
    sim = Simulator(p;terrain,spawn)
    try
        open(joinpath(dir,file),"w") do io
            function record(t,x,cmd,out,next)
                println(io,JSON3.write((;t,x,target=out.target,next)))
            end
            result = rollout(sim;record)
            (;terrain,reference,file,result...)
        end
    finally
        close(sim)
    end
end

function benchmark(fit,dir)
    ispath(dir) && error("choose a new output directory")
    info = JSON3.read(read(joinpath(fit,"retarget.json")))
    info.source == Holosoma.CLIMB_SHA && info.scale == Holosoma.CLIMB_SCALE &&
        info.frames == 2801 || error("expected the original climbing sequence")
    source = read(joinpath(fit,"qpos.f64"))
    poses = reshape(reinterpret(Float64,source),36,info.frames)
    raw = Holosoma._resample_climb(poses,30.)
    spawn = climb_start()
    sim = Simulator(load_policy(:g1_ppo);terrain=:climb)
    unanchored,fit_result = try
        correct_contacts(sim,raw;preserve_support=false),correct_contacts(sim,raw)
    finally
        close(sim)
    end
    corrected = fit_result.poses
    all(Holosoma.G1_LO .<= corrected[8:end,:] .<= Holosoma.G1_HI) || error("joint limit violation")
    n = size(raw,2)
    delta = corrected-raw
    correction = (before=gap_metrics(fit_result.before),unanchored=gap_metrics(unanchored.after),
                  after=gap_metrics(fit_result.after),
                  root_max_m=maximum(norm,eachcol(delta[1:3,:])),
                  joint_rms_rad=sqrt(mean(abs2,delta[8:end,:])),
                  joint_max_rad=maximum(abs,delta[8:end,:]),
                  peak_joint_correction_rate=50*maximum(abs,diff(delta[8:end,:],dims=2)))
    mkpath(dir)
    refs = [(raw=raw[:,i],corrected=corrected[:,i],before=fit_result.before[1:2,i],
             after=fit_result.after[1:2,i],other_before=fit_result.before[3,i],other_after=fit_result.after[3,i]) for i in 1:n]
    write(joinpath(dir,"reference.json"),JSON3.write(refs)*"\n")
    println(JSON3.write(correction))
    flush(stdout)
    cases = NamedTuple[]
    for (reference,q) in ((:raw,raw),(:corrected,corrected))
        path = joinpath(dir,"$reference.npz")
        export_wbt(q,path)
        for name in (:dance_ppo,:dance_fastsac)
            p = load_policy(name;motion=path)
            @assert size(p.clip,2)==n
            for terrain in (:flat,:climb)
                row = trial(p,dir,terrain,reference,spawn)
                push!(cases,row)
                println("$name $reference $terrain: $(row.steps)/$n, fell=$(row.fell)")
                flush(stdout)
            end
        end
    end
    summary = (;source_sha256=bytes2hex(sha256(source)),frames=n,physics_hz=200,policy_hz=50,
               spawn,boxes=climb_boxes(),correction,cases)
    write(joinpath(dir,"terrain.json"),JSON3.write(summary)*"\n")
end
length(ARGS)==2 || error("benchmark_terrain.jl FIT_DIR NEW_OUTPUT_DIR")
benchmark(ARGS...)
