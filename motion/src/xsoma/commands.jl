"""
    CommandCurriculum(; initial_scale=0.2, ramp_steps=5000, hold_steps=32,
                      stand_probability=0.2)

Grow the per-component velocity limit (m/s for x,y and rad/s for yaw)
from initial_scale to 1 over ramp_steps collected control ticks per
simulator, including warmup. Resample on reset and every hold_steps
within a trial. Only a reset draws a new gait frequency and phase.
"""
struct CommandCurriculum
    initial_scale::Float32
    ramp_steps::Int
    hold_steps::Int
    stand_probability::Float32
    function CommandCurriculum(;initial_scale=0.2, ramp_steps=5000,
                               hold_steps=32, stand_probability=0.2)
        all(x -> x isa Real && !(x isa Bool) && 0 <= x <= 1,
            (initial_scale,stand_probability)) ||
            throw(ArgumentError("initial_scale and stand_probability must be in [0,1]"))
        all(n -> n isa Integer && !(n isa Bool) && 0 < n <= typemax(Int),
            (ramp_steps,hold_steps)) ||
            throw(ArgumentError("ramp_steps and hold_steps must be positive integers"))
        new(initial_scale,ramp_steps,hold_steps,stand_probability)
    end
end

"""Current limit for newly sampled commands after elapsed control ticks."""
function command_scale(c::CommandCurriculum, elapsed::Integer)
    !(elapsed isa Bool) && elapsed >= 0 || throw(ArgumentError("invalid elapsed step count"))
    elapsed >= c.ramp_steps && return 1f0
    return c.initial_scale + (1f0-c.initial_scale)*Float32(elapsed/c.ramp_steps)
end

function _velocity(rng, count, curriculum, elapsed)
    scale = isnothing(curriculum) ? 1f0 : command_scale(curriculum,elapsed)
    stand = isnothing(curriculum) ? 0.2f0 : curriculum.stand_probability
    v = scale .* (2f0 .* rand(rng, Float32, 3, count) .- 1f0)
    v[:, rand(rng, Float32, count) .< stand] .= 0f0
    return v
end

function command(rng, count, curriculum=nothing, elapsed=0)
    velocity = _velocity(rng,count,curriculum,elapsed)
    return vcat(velocity, 0.8f0 .+ 0.4f0 .* rand(rng, Float32, 1, count),
        2f0 .* Float32(pi) .* rand(rng, Float32, 1, count))
end

function _switch_velocity!(rng, cmd, i, age, c::CommandCurriculum, elapsed)
    age % c.hold_steps == 0 || return false
    cmd[1:3,i] .= vec(_velocity(rng,1,c,elapsed))
    return true
end

# Draw the entire command sequence outside the differentiated rollout.
# The recorded frame is one-based, so frame k consumes the k-th control
# tick of this episode. Keep difficulty fixed at the current training
# level during imagination. Only real collection advances the curriculum.
function _command_plan(rng, starts, dt, horizon, c, elapsed)
    cmd = starts.context[1:5,:]
    batch = size(cmd,2)
    half = batch ÷ 2
    if isnothing(c)
        cmd[:,1:half] .= command(rng,half)
    else
        cmd[1:3,1:half] .= _velocity(rng,half,c,elapsed)
    end
    plan = Array{Float32}(undef,5,batch,horizon)
    plan[:,:,1] .= cmd
    switches = 0
    for step in 2:horizon
        cmd = advance(cmd,dt)
        if !isnothing(c)
            for i in 1:batch
                age = starts.frame[i] + step - 2
                switches += _switch_velocity!(rng,cmd,i,age,c,elapsed)
            end
        end
        plan[:,:,step] .= cmd
    end
    return plan,switches
end
