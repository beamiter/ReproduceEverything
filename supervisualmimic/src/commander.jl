# Adapted from SuperVisualMimic's Apache-2.0 web_demo/src/{commander,crossing,course-run}.js.
# Keep frame numbers, command IDs and serialized box references zero-based at the boundary.
const ROLL_CLIMB_COURSE = "course__269_lowroll90-highclimb-lowclimb58"
const _STAND, _WALK, _RUN, _BACKWARD = 0, 1, 6, 11
_wrap_angle(a) = atan(sin(a),cos(a))

"""Expand the recorded run-length encoded command stream, one command per reference frame."""
function commands_of(course)
    n = Int(course.frames)
    n > 0 || throw(ArgumentError("empty course"))
    commands = Vector{Int}(undef,n)
    at = 0
    for run in course.commands
        length(run) == 2 || throw(ArgumentError("expected a command and a duration"))
        id, duration = Int.(run)
        id >= 0 && 0 < duration <= n-at || throw(ArgumentError("invalid command run"))
        fill!(view(commands,at+1:at+duration),id)
        at += duration
    end
    at == n || throw(ArgumentError("commands do not cover the course"))
    return commands
end

# A slow stretch between moving frames is timed throughout if it contains a stop.
function _timed_frames(speed,commands,cfg)
    timed = commands .== _STAND
    for indices in (eachindex(speed),reverse(eachindex(speed)))
        stopped = false
        for i in indices
            stopped = speed[i] < cfg.moving && (stopped || speed[i] < cfg.slow)
            timed[i] |= stopped
        end
    end
    return timed
end

# On the roll-and-two-climbs recording, the roll cue follows the measured
# landing. Each playback must own this state, independent of the course data.
mutable struct _RollGuide
    approach::Int
    top::Float64
    limit::Int
    steps::Int
    inverted::Bool
    leaving::Bool
end

function _roll_guide(course,commands)
    course.name == ROLL_CLIMB_COURSE || return nothing
    ledge = first(course.obstacles)
    top = maximum(ledge.boxes) do k
        box = course.boxes[k+1]
        box[3] + box[10]/2
    end
    approach = ledge.first
    while approach > 0 && commands[approach] == _WALK
        approach -= 1
    end
    limit = first(run[2] for run in course.commands if run[1] == _BACKWARD)
    return _RollGuide(approach,top,limit,0,false,false)
end

"""Stateful steering along a recorded course. `frame` and returned commands are zero-based."""
mutable struct Commander{C}
    cfg::C
    dt::Float64
    window::Int
    path::Vector{SVector{2,Float64}}
    heading::Vector{Float64}
    commands::Vector{Int}
    speed::Vector{Float64}
    tangent::Vector{Float64}
    timed::BitVector
    turn::Vector{Int}
    steers::BitVector
    left_of::Vector{Int}
    right_of::Vector{Int}
    guide::Union{Nothing,_RollGuide}
    frame::Int
    error::Float64
    swap::Int
    done::Bool
end

_pelvis_yaw(q) = atan(2*(q[4]*q[7]+q[5]*q[6]),1-2*(q[6]^2+q[7]^2))

function _steering_path(course,n,web_demo)
    if !web_demo
        hasproperty(course,:positions) ||
            throw(ArgumentError("unquantized steering requires an NPZ reference from load_clip"))
        q = course.positions
        size(q) == (36,n) || throw(DimensionMismatch("expected 36 positions per frame"))
        path = [SVector{2,Float64}(q[1,i],q[2,i]) for i in 1:n]
        heading = [_pelvis_yaw(view(q,:,i)) for i in 1:n]
        return path,heading
    end
    steps = collect(Int,course.path_mm)
    angles = collect(Int,course.heading_e4)
    length(steps) == 2n && length(angles) == n ||
        throw(DimensionMismatch("route must supply an xy offset and a heading offset per frame"))
    # Accumulate the quantized deltas as integers before converting to SI units.
    path = Vector{SVector{2,Float64}}(undef,n)
    x = y = 0
    for i in 1:n
        x += steps[2i-1]
        y += steps[2i]
        path[i] = SVector(x/1000,y/1000)
    end
    return path,cumsum(angles) ./ 10000
end

function Commander(tables,meta,course;web_demo=true)
    cfg = (; (Symbol(k)=>v for (k,v) in pairs(tables.commander))...)
    dt = Float64(meta.control_dt)
    dt > 0 && cfg.slow > 0 && cfg.reach >= 0 && cfg.window >= 0 ||
        throw(ArgumentError("invalid steering parameters"))
    commands = commands_of(course)
    n = length(commands)
    path,heading = _steering_path(course,n,web_demo)
    rates = meta.command_turn_rate
    maximum(commands) < length(rates) == length(tables.left_of) == length(tables.right_of) ||
        throw(ArgumentError("invalid command table"))
    travelled = zeros(n)
    for i in 2:n
        travelled[i] = travelled[i-1] + hypot((path[i]-path[i-1])...)
    end
    stride = max(1,round(Int,cfg.stride/dt,RoundNearestTiesUp))
    window = round(Int,cfg.window/dt,RoundNearestTiesUp)
    speed, tangent = zeros(n), zeros(n)
    for i in 1:n
        a, b = max(1,i-stride), min(n,i+stride)
        dx, dy = path[b]-path[a]
        speed[i] = hypot(dx,dy)/(max(1,b-a)*dt)
        tangent[i] = atan(dy,dx)
    end
    timed = _timed_frames(speed,commands,cfg)
    turn = Int[timed[i] ? 0 : sign(rates[commands[i]+1]) for i in 1:n]
    near = falses(n)
    for obs in course.obstacles
        0 <= obs.first <= obs.last < n || throw(ArgumentError("invalid obstacle interval"))
        lo = searchsortedfirst(travelled,travelled[obs.first+1]-cfg.lead)
        hi = searchsortedlast(travelled,travelled[obs.last+1]+cfg.trail)
        near[lo:hi] .= true
    end
    steers = BitVector(commands[i] in (_WALK,_RUN) && !timed[i] && !near[i] for i in 1:n)
    return Commander(cfg,dt,window,path,heading,commands,speed,tangent,timed,turn,steers,
        collect(Int,tables.left_of),collect(Int,tables.right_of),web_demo ? _roll_guide(course,commands) : nothing,
        0,0.0,0,n==1)
end

"""Advance the reference from measured pelvis position (metres) and yaw (radians)."""
function steer!(c::Commander,x,y,yaw)
    cfg = c.cfg
    here, n = c.frame+1, length(c.path)
    nearest, best = here, Inf
    for i in here:min(n,here+c.window)
        d = hypot(c.path[i][1]-x,c.path[i][2]-y)
        if d < best
            nearest, best = i, d
        end
    end
    nearest = min(nearest,here+cfg.reach)
    # Hold a scripted turn until the pelvis has come around. Standstill
    # advances on the clock, all other positions follow the measured route.
    turn = c.turn[here]
    i = if turn != 0
        turn * _wrap_angle(c.heading[here]-yaw) > cfg.turned ? here : max(nearest,here+1)
    else
        max(nearest,here+c.timed[here])
    end
    i = min(i,n)
    c.frame, c.done = i-1, i == n
    cmd = c.commands[i]
    if !c.steers[i]
        c.error, c.swap = 0.0, 0
        return cmd
    end
    dx, dy = x-c.path[i][1], y-c.path[i][2]
    left = cos(c.tangent[i])*dy - sin(c.tangent[i])*dx
    back = clamp(atan(cfg.gain*left/max(c.speed[i],cfg.slow)),-cfg.approach,cfg.approach)
    blend = cfg.smooth <= 0 ? 1.0 : min(c.dt/cfg.smooth,1.0)
    c.error += blend * (_wrap_angle(c.heading[i]-back-yaw) - c.error)
    if abs(c.error) > cfg.engage
        c.swap = c.error > 0 ? 1 : -1
    end
    c.swap*c.error < cfg.release && (c.swap = 0)
    return c.swap > 0 ? c.left_of[cmd+1] : c.swap < 0 ? c.right_of[cmd+1] : cmd
end

struct _Obstacle
    first::Int
    boxes::Vector{SVector{10,Float64}}
    exit::SVector{2,Float64}
    heading::SVector{2,Float64}
end

"""Obstacle visits, exits and completed crossings for one playback."""
mutable struct Crossings
    obstacles::Vector{_Obstacle}
    finish::SVector{2,Float64}
    beyond::Float64
    on::BitVector
    entered::BitVector
    crossed::BitVector
    count::Int
end
function Crossings(course,beyond::Real=0.5)
    boxes = SVector{10,Float64}.(course.boxes)
    obstacles = _Obstacle[_Obstacle(o.first,boxes[collect(Int,o.boxes) .+ 1],
                                    o.exit,o.heading) for o in course.obstacles]
    n = length(obstacles)
    return Crossings(obstacles,course.end[1:2],Float64(beyond),falses(n),falses(n),falses(n),0)
end

function _over_box(x,y,b)
    b[3] + b[10]/2 > 0 || return false
    w, z = b[4], b[7]
    c, s = w*w-z*z, 2*w*z
    dx, dy = x-b[1], y-b[2]
    return abs(c*dx+s*dy) <= b[8]/2 && abs(c*dy-s*dx) <= b[9]/2
end

"""Count once after visiting the footprint, leaving it and moving sufficiently far past the exit."""
function update!(c::Crossings,x,y;ordered::Bool=false)
    for (i,obs) in enumerate(c.obstacles)
        ordered && c.crossed[i] && continue
        c.on[i] = any(box -> _over_box(x,y,box),obs.boxes)
        c.entered[i] |= c.on[i]
        past = (x-obs.exit[1])*obs.heading[1] + (y-obs.exit[2])*obs.heading[2]
        if !c.crossed[i] && c.entered[i] && !c.on[i] && past >= c.beyond
            c.crossed[i] = true
            c.count += 1
        end
        ordered && break
    end
    return c
end

function _walk_toward(target,x,y,yaw)
    turn = _wrap_angle(atan(target[2]-y,target[1]-x)-yaw)
    abs(turn) > 0.65 && return _WALK + (turn > 0 ? 2 : 4)
    abs(turn) > 0.14 && return _WALK + (turn > 0 ? 1 : 3)
    return _WALK
end

"""Select the web demo's live command from MuJoCo qpos before each control step.
Call `update!(crossings,x,y)` with the resulting pelvis position after stepping."""
function route_command!(c::Commander,crossings::Crossings,qpos)
    x,y,h,_,qx,qy = qpos
    yaw = _pelvis_yaw(qpos)
    base = steer!(c,x,y,yaw)
    guide = c.guide
    isnothing(guide) && return base
    ledge, climb = crossings.obstacles
    upright = 1-2*(qx*qx+qy*qy)
    if guide.steps == 0
        edge = (ledge.exit[1]-x)*ledge.heading[1] + (ledge.exit[2]-y)*ledge.heading[2]
        if !(crossings.on[1] && h > guide.top+0.58 && upright > 0.75 && edge < 0.4)
            if !crossings.on[1] && guide.approach < c.frame < ledge.first
                return _walk_toward(c.path[ledge.first+1],x,y,yaw)
            end
            return base
        end
    end
    if !guide.leaving
        guide.inverted |= upright < 0 && h < 0.7
        recovered = guide.inverted && upright > 0.78 && h > 0.6
        if !recovered && guide.steps < guide.limit
            guide.steps += 1
            return _BACKWARD
        end
        guide.leaving = true
    end
    i = findfirst(!,crossings.crossed)
    i == 1 && return _walk_toward(climb.exit,x,y,yaw)
    if isnothing(i)
        finish = crossings.finish
        hypot(finish[1]-x,finish[2]-y) < 0.35 && return _STAND
        return _walk_toward(finish,x,y,yaw)
    end
    obstacle = crossings.obstacles[i]
    entry = c.path[obstacle.first+1]
    dx, dy = obstacle.heading
    distance = (entry[1]-x)*dx + (entry[2]-y)*dy
    (crossings.on[i] || (distance < 0.6 && !crossings.entered[i])) && return _WALK
    target = distance > 0.8 ? entry : (obstacle.exit[1]+0.8dx,obstacle.exit[2]+0.8dy)
    return _walk_toward(target,x,y,yaw)
end
