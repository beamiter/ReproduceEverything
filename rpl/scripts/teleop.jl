"""Replay time-ordered G1 gamepad events. Input is a JSON array of event segments."""
module RPLTeleop
using RPL, JSON3, LinearAlgebra

function replay(root,events;model="holosoma")
    paths = RPL.checkpoint_paths(root)
    net = model in ("holosoma","original") ? RPL.load_student(getproperty(paths,Symbol(model))) :
          RPL.load_export(model;root)
    c = RPL.OperatorPolicy(net)
    sim = RPL.Simulator(root)
    try
        RPL.reset_sim!(sim;position=(0,0,0.793))
        for _ in 1:15
            RPL.operator_step!(c,sim;advance=false)
        end
        segments = NamedTuple[]
        for event in events
            options = Dict(Symbol(k)=>v for (k,v) in pairs(event))
            count = pop!(options,:ticks,1)
            count isa Integer && count > 0 || throw(ArgumentError("invalid segment duration"))
            all(k in (:key,:ly,:lx,:rx,:failed,:stale_s) for k in keys(options)) ||
                throw(ArgumentError("unrecognized input field"))
            key = get(options,:key,"")
            isempty(key) || haskey(RPL.FALCON_JOYSTICK_COMMANDS,key) || error("unknown chord $key")
            for i in 1:count
                out = RPL.operator_step!(c,sim;options...)
                x = out.state
                tilt = acosd(clamp(1-2*(x[5]^2+x[6]^2),-1,1))
                tilt <= 60 || error("episode ended early at tick $(sim.ticks)")
                i==count || continue
                hands = RPL.hand_positions(x[23:36])
                push!(segments,(;tick=sim.ticks,key,out.mode,out.stale,out.kp_level,vx=out.command.vx,
                    pelvis=x[1:3],tilt,ik_converged=c.pad.ik.converged,
                    left_target=copy(c.pad.left),right_target=copy(c.pad.right),hands))
            end
        end
        return (;model,completed=sim.ticks,segments)
    finally
        close(sim)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    1 <= length(ARGS) <= 3 || error("usage: teleop.jl RPL_ROOT [events.json] [MODEL]")
    BLAS.set_num_threads(1)
    input = get(ARGS,2,joinpath(@__DIR__,"..","examples","gamepad.json"))
    JSON3.pretty(replay(ARGS[1],JSON3.read(read(input,String));model=get(ARGS,3,"holosoma")))
    println()
end
end
