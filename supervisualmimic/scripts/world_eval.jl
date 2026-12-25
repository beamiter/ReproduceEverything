# Fixed open-loop inputs for comparing dynamics models, independent of the actor.
# julia --project=. scripts/world_eval.jl runs/world.json runs/php5/checkpoint.jls
using SuperVisualMimic, JSON3, LinearAlgebra, SHA, Random
using Statistics: mean
const WM = SuperVisualMimic

# Reset at the three quartiles of each trajectory. Actuate toward the next reference
# joint angles with a fixed excitation. Only MuJoCo supplies the target states.
function validation_windows(s,paths; variant=8, seed=1, horizon=7)
    variant in (8,9) || throw(ArgumentError("use a held-out variant"))
    horizon > 0 && !isempty(paths) || throw(ArgumentError("no validation transitions"))
    task, rng = training_task(s), Xoshiro(seed)
    n = 3 * length(paths)
    states = Array{Float32}(undef,71,n,horizon+1)
    actions = Array{Float32}(undef,29,n,horizon)
    boxes = Vector{typeof(s.boxes)}(undef,n)
    for (i,path) in enumerate(paths)
        clip = load_clip(path,s.meta;variant)
        clip.frames > horizon || throw(ArgumentError("short validation clip $path"))
        for k in 1:3
            j = 3(i-1)+k
            start = 1 + fld((clip.frames-horizon-1)*k,4)
            reset!(s,clip.positions[:,start],clip.velocities[:,start],clip.boxes)
            boxes[j] = s.boxes
            states[:,j,1] .= WM._full(s)
            for t in 1:horizon
                target = Float32.(clip.positions[8:36,start+t])
                a = (target .- task.neutral_position) ./ task.action_scale
                actions[:,j,t] .= clamp.(a .+ 0.1f0 .* randn(rng,Float32,29),-10f0,10f0)
                apply!(s,view(actions,:,j,t))
                states[:,j,t+1] .= WM._full(s)
            end
        end
    end
    (;states,actions,boxes)
end

function world_errors(s,windows,trainer=nothing)
    (;states,actions,boxes) = windows
    task = isnothing(trainer) ? training_task(s) : trainer.task
    x = states[:,:,1]
    map(axes(actions,3)) do t
        # Feed the previous prediction back, including into the terrain probes.
        # The target is only read when calculating the error.
        if isnothing(trainer)
            x = WM.integrate_state(task,x,zeros(Float32,35,size(x,2)))
        else
            terrain = terrain_features(s,trainer.probe,x,boxes)
            x = WM._predict(trainer,trainer.world.params,x,actions[:,:,t],terrain)
        end
        y = states[:,:,t+1]
        all(isfinite,x) || error("nonfinite rollout at step $t")
        (;step=t, loss=WM.dynamics_error(task,x,y),
          root_rms_m=sqrt(mean(sum(abs2,x[1:3,:] .- y[1:3,:];dims=1))),
          joint_rms_rad=sqrt(mean(abs2,x[8:36,:] .- y[8:36,:])),
          joint_speed_rms_rad_s=sqrt(mean(abs2,x[43:71,:] .- y[43:71,:])))
    end
end

function evaluate_world(output,files;variant=8,seed=1,horizon=7)
    isempty(files) && throw(ArgumentError("supply at least one trusted training checkpoint"))
    ispath(output) && any(file->samefile(file,output),files) &&
        throw(ArgumentError("output must differ from checkpoints"))
    s = Simulator()
    try
        set = load_checkpoint(first(files)).set
        folder = Dict("php5"=>"php_g1_npz_split","parkour16"=>"php_stage6_split")[set]
        dir = joinpath(WM.asset_root(),folder,"test")
        paths = filter(p->endswith(p,".npz"),readdir(dir;join=true))
        windows = validation_windows(s,paths;variant,seed,horizon)
        baseline = world_errors(s,windows)
        models = map(files) do file
            cp, checkpoint_sha256 = open(file) do io
                snapshot = WM._read_checkpoint(io;set)
                snapshot, bytes2hex(sha256(seekstart(io)))
            end
            cfg = cp.trainer.config
            errors = world_errors(s,windows,cp.trainer)
            (;cp.iteration,cp.batch,cfg.recipe,cfg.wm_updates,
              joint_residual=cp.trainer.world isa WM._ResidualWorld,
              policy_horizon=cfg.horizon,dynamics_hidden=cfg.dynamics_hidden,
              checkpoint_sha256,errors)
        end
        result = (;set,seed,variant,horizon,clips=length(paths),
                  windows=length(windows.boxes),constant_velocity=baseline,models)
        mkpath(dirname(abspath(output)))
        write(output,JSON3.write(result)*"\n")
        println(JSON3.write(result))
        result
    finally
        close(s)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)>=2 || error("usage: world_eval.jl output.json checkpoint.jls [checkpoint.jls ...]")
    BLAS.set_num_threads(1)
    evaluate_world(first(ARGS),ARGS[2:end])
end
