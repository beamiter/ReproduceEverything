#!/usr/bin/env julia
# julia -O0 --project=motion motion/scripts/check_nabla_window.jl G1.xml
module CheckNablaWindow

using MotionControl, LinearAlgebra, JSON3, Random, SHA
import Zygote
include("check_nabla_gradients.jl")
const SM, NE = SuperMimic, NablaEngine
const HORIZON = 3
const STEP = 1e-7
const ATOL, RTOL = 1e-7, 1e-5

# Use real standing feedback without a trained residual. The intervention
# is in radians AFTER the head. Later actions still depend on earlier ones.
function controller(policy,features,goals,parameters)
    head = policy.head
    return (Mimic.balance_target(head,features,goals) .- head.neutral) ./ head.scale
end

function fixture(model)
    task = model.task
    cfg = SM.TrainingConfig(horizon=HORIZON,goal_frames=2,goal_stride=1,actor_batch=1)
    pose = SM.state(NE.Env(model))
    pose[3] = 0.758f0
    clip = repeat(pose,1,8)
    shoulder = only(findall(==("left_shoulder_pitch_joint"),model.joint_names))
    for j in axes(clip,2)
        clip[7+shoulder,j] -= 0.003f0 * (j-1)
        clip[13+task.joints+shoulder,j] = -0.003f0 / task.dt
    end
    library = SM.MotionLibrary([clip])
    head = Mimic.G1Balance(task,model.joint_names)
    policy = (; head,parameters=nothing)
    sensors = 10+2task.joints
    goals = (2task.joints+6)*cfg.goal_frames
    width = sensors + goals + 3cfg.goal_frames
    # A known affine critic isolates the terminal contribution. It uses
    # local pelvis velocity, pitch rate and shoulder rate, in that order.
    w = zeros(1,width)
    w[1,[5,9,10+task.joints+shoulder]] .= [0.12,-0.04,0.02]
    layer = (; weight=w,bias=[0.5])
    critic = (;model=SM.mimic_mlp(width,(),1),parameters=(layer_1=layer,),state=(layer_1=(;),))
    core = (;task,library,config=cfg,policy,critic)
    tape = (observations=zeros(width,1,HORIZON+1),rewards=zeros(1,1,HORIZON),
        dones=zeros(1,1,HORIZON),features=zeros(sensors,1,HORIZON),
        goals=zeros(goals,1,HORIZON),actions=zeros(task.joints,1,HORIZON))
    return (;core,averaged=(;head=controller),tape)
end

# An independent forward loop. Reconstruct targets and discounted returns
# directly, without calling nabla_window, its adjoint or the value network.
function replay(model,t,start,du)
    (;task,library,policy,config,critic) = t.core
    x,previous = start.state,start.previous_action
    clip = only(library.clips)
    reward_sum,weight = 0.,1.
    branches = Vector{Int}[]
    loads = Int[]
    for k in 1:HORIZON
        refs = reshape(clip[:,k+1:k+2],:,1,2)
        target = Mimic.balance_target(policy.head,SM.state_features(task,x),SM.actor_goal(task,x,refs))
        u = target + du[:,:,k]
        action = (u .- task.neutral_position) ./ task.action_scale
        y, signature, ticks = CheckNablaGradients.inspect_step(model,vec(x),vec(u))
        append!(branches,signature)
        append!(loads,[s.loaded for s in ticks])
        x = reshape(y,:,1)
        reward,done = SM.tracking_reward(task,x,refs[:,:,1],action,previous)
        reward_sum += weight*only(reward)
        weight *= config.gamma*(1-only(done))
        previous = action
    end
    layer = critic.parameters.layer_1
    value = only(layer.bias) + dot(vec(layer.weight)[1:68],vec(SM.state_features(task,x)))
    value < SM.max_step_reward(task)/(1-config.gamma) || error("critic cap active")
    return (; reward_sum,total=reward_sum+weight*value,branches,loads)
end

function check(model,t,kind,seed)
    rng = MersenneTwister(seed)
    x,_,_ = CheckNablaGradients.setup(model,kind,rng)
    if kind == "slide"
        x[37:39] .= (0.22,-0.12,-0.08)
    elseif kind == "land"
        x[39] = -0.16
    end
    start = (;state=reshape(x,:,1),previous_action=zeros(29,1),clip=[1],frame=[2])
    envs = [NE.Env(model)]
    du = zeros(29,1,HORIZON)
    # Batch size one keeps the per-step median cotangent clip inactive.
    objective(bootstrap,d) = Mimic.nabla_window(t,envs,start,d,t.tape,1e-4,bootstrap)
    direct = Zygote.withgradient(d -> objective(false,d),du)
    boot = Zygote.withgradient(d -> objective(true,d),du)
    g,gb = only(direct.grad),only(boot.grad)
    baseline = replay(model,t,start,du)
    isapprox(baseline.reward_sum,direct.val;atol=1e-11) || error("reward mismatch")
    isapprox(baseline.total,boot.val;atol=1e-11) || error("bootstrapped return mismatch")
    physical = kind == "air" ? all(iszero,baseline.loads) : any(>(0),baseline.loads)
    checks = NamedTuple[]
    for k in 1:HORIZON
        direction = zero(du)
        direction[:,1,k] .= normalize(randn(rng,29))
        plus = replay(model,t,start,STEP*direction)
        minus = replay(model,t,start,-STEP*direction)
        stable = plus.branches == minus.branches == baseline.branches
        for (key,gradient) in ((:reward_sum,g),(:total,gb))
            ad = dot(gradient,direction)
            fd = (getproperty(plus,key)-getproperty(minus,key))/(2STEP)
            absolute = abs(ad-fd)
            passed = stable && absolute <= ATOL + RTOL*max(abs(ad),abs(fd))
            push!(checks,(;step=k,objective=key,ad,fd,absolute,stable,passed))
        end
    end
    difference = [norm(g[:,:,k]-gb[:,:,k]) for k in 1:HORIZON]
    passed = physical && all(>(1e-6),difference) && all(c.passed for c in checks)
    return (;kind,seed,baseline.loads,physical,reward_sum=direct.val,total=boot.val,
        reward_gradient_norm=norm(g),total_gradient_norm=norm(gb),difference,
        cosine=dot(g,gb)/(norm(g)*norm(gb)),checks,passed)
end

function main(args)
    length(args)==1 || error("usage: check_nabla_window.jl G1.xml")
    xml = only(args)
    BLAS.set_num_threads(1)
    model = NE.load_g1(xml;dt=1f0/60)
    t = fixture(model)
    cases = [check(model,t,k,s) for (k,s) in zip(("air","air","land","slide"),221:224)]
    result = (; julia=string(VERSION),xml_sha256=bytes2hex(open(sha256,xml)),hz=60,
        decimation=model.task.decimation,horizon=HORIZON,batch=1,gamma=t.core.config.gamma,
        controller="G1Balance without a learned residual",critic="fixed affine probe",
        step_rad=STEP,atol=ATOL,rtol=RTOL,cases,comparisons=sum(length(c.checks) for c in cases),
        passed=all(c.passed for c in cases))
    println(JSON3.write(result))
    result.passed || error("NablaMimic window gradient verification failed")
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
end
