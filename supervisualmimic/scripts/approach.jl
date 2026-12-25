# Replay just the approach to each PHP5 low step. Removing the boxes
# affects both depth and contacts. Hold the initial state and commands fixed.
using SuperVisualMimic, JSON3, SHA, Serialization, LinearAlgebra

function approach_trial!(p,clip; flat=false,stand=false,seed=1)
    # Obstacles use zero-based frame numbers. Stop on the last frame before
    # the reference pelvis enters the first footprint. No steering or scoring
    # logic may change the command sequence in the flat counterfactual.
    n = first(clip.obstacles).first
    n >= 2 || throw(ArgumentError("no approach before the first obstacle"))
    boxes = flat ? empty(clip.boxes) : clip.boxes
    reset!(p,(;clip.qpos,clip.qvel,boxes);seed)
    commands = commands_of(clip)
    d = SuperVisualMimic._Deviation()
    lowest, travel = Inf, 0.0
    for t in 1:n-1
        # A third control keeps the stand command and the initial reference
        # pose throughout, isolating balance from the switch to locomotion.
        step!(p,stand ? 0 : commands[t])
        q,v = sim_state(p.sim)
        SuperVisualMimic._deviation!(d,clip,t,stand ? 1 : t+1,q,v,0.25,0.8,1.0)
        lowest = min(lowest,q[3])
        travel = max(travel,hypot(q[1]-clip.qpos[1],q[2]-clip.qpos[2]))
    end
    (;d.first_stray,d.first_stray_cause,lowest,max_displacement=travel,d.lost)
end

function check_approach(file,output;seed=1,variant=8)
    variant in (8,9) || throw(ArgumentError("expected a held-out variant"))
    policy, policy_sha256 = open(file) do io
        deserialize(io), bytes2hex(sha256(seekstart(io)))
    end
    p = Player(;policy)
    try
        dir = joinpath(SuperVisualMimic.asset_root(),"php_g1_npz_split","test")
        paths = filter(x->startswith(basename(x),"low_step__") && endswith(x,".npz"),
                       readdir(dir;join=true))
        isempty(paths) && error("missing PHP5 low-step clips")
        results = map(paths) do path
            clip = load_clip(path,p.sim.meta;variant)
            boxed = approach_trial!(p,clip;seed)
            flat = approach_trial!(p,clip;seed,flat=true)
            flat_stand = approach_trial!(p,clip;seed,flat=true,stand=true)
            initial_stand = something(findfirst(!iszero,commands_of(clip)),clip.frames+1)-1
            (;clip.name,initial_stand,steps=first(clip.obstacles).first-1,boxed,flat,flat_stand)
        end
        report = (;policy_sha256,variant,seed,mode=:clock,results)
        mkpath(dirname(abspath(output)))
        write(output,JSON3.write(report)*"\n")
        println(JSON3.write(report))
    finally
        close(p)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==2 || error("usage: approach.jl vision.jls output.json")
    BLAS.set_num_threads(1)
    check_approach(ARGS...)
end
