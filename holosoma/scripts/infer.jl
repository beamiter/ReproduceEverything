using Holosoma, JSON3, LinearAlgebra
BLAS.set_num_threads(1)
function infer(args)
    motion = nothing
    if length(args)>=2 && args[end-1]=="--motion"
        motion = args[end]
        args = args[1:end-2]
    end
    1 <= length(args) <= 2 || error("infer.jl POLICY [OBSERVATION.json] [--motion MOTION.npz]")
    p = load_policy(Symbol(args[1]);motion)
    dance = Holosoma.tracking(p)
    if length(args) == 2
        data = JSON3.read(read(args[2]))
        obs = Vector{Float32}(data.obs)
        t = get(data,:t,0)
    else
        s = [0.;0;.75;1;0;0;0;Holosoma.home(p);zeros(35)]
        obs = observe(Controller(p),s,dance ? Holosoma.ZERO_CMD : (.5,0.,0.))
        t = 0
    end
    action = predict(p,obs)
    target = Holosoma.home(p) + clamp.(action,-100f0,100f0) .* Holosoma._action_scale(p)
    result = (policy=p.name,sha256=p.sha256,joints=p.names,obs,action,target,
              reference=dance ? reference(p,t) : nothing)
    if dance
        result = (;result...,frames=size(p.clip,2),motion_sha256=motion_sha256(p))
    end
    println(JSON3.write(result))
end
infer(ARGS)
