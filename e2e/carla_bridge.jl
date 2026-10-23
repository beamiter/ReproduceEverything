# No PythonCall, Conda or third-party Julia IPC dependency. A child process owns
# the Python API; all commands/bytes use that child's stdin/stdout only.

struct CarlaFrame
    id::Int
    timestamp::Float64
    image::Array{Float32,3}
    speed::Float32
    collisions::Int
    lane_invasions::Int
    teacher::NTuple{3,Float32}
end

mutable struct CarlaSession
    io::IO
    timeout::Float64
    previous_frame::Int
    previous_time::Float64
    mode::Symbol
    closed::Bool
end

function _carla_bounded_read(f,io,timeout)
    task=@async f()
    status=timedwait(()->istaskdone(task),timeout;pollint=0.01)
    if status===:timed_out
        # Only our child, never the CARLA server or other user processes.
        io isa Base.Process && process_running(io) && kill(io)
        close(io)
        throw(ErrorException("CARLA sidecar response timed out"))
    end
    fetch(task)
end

function read_carla_frame(io::IO;previous_frame=-1,previous_time=-Inf)
    line=readline(io)
    startswith(line,"ERROR ") && throw(ErrorException(line))
    fields=split(line)
    length(fields)==12 && fields[1]=="FRAME" || throw(ArgumentError("invalid CARLA frame header"))
    id=parse(Int,fields[2]); timestamp=parse(Float64,fields[3])
    W,H=parse.(Int,fields[4:5])
    speed=parse(Float32,fields[6])
    collisions,invasions=parse.(Int,fields[7:8])
    teacher=Tuple(parse.(Float32,fields[9:11]))
    # Header has 12 fields: marker + 11 scalar values. See sidecar emit_frame.
    bytes=parse(Int,fields[end])
    1<=W<=1920 && 1<=H<=1080 && bytes==W*H*3 || throw(ArgumentError("invalid camera payload size"))
    previous_frame<0 || id==previous_frame+1 || throw(ArgumentError("nonconsecutive CARLA world frame"))
    id>=0 && isfinite(timestamp) && timestamp>previous_time || throw(ArgumentError("invalid camera timestamp"))
    isfinite(speed) && 0<=speed<=100 && all(isfinite,teacher) || throw(ArgumentError("invalid frame measurements"))
    collisions>=0 && invasions>=0 || throw(ArgumentError("negative event counts"))
    rgb=read(io,bytes)
    length(rgb)==bytes || throw(EOFError())
    image=Float32.(permutedims(reshape(rgb,3,W,H),(2,3,1)))./255f0
    CarlaFrame(id,timestamp,image,speed,collisions,invasions,teacher)
end

function start_carla(;python="python3",client_path=nothing,host="127.0.0.1",port=2000,
                     timeout=5.0,dt=0.05,exclusive=false,expected_map="",lateral_jitter=0.,yaw_jitter=0.,
                     sidecar_path=joinpath(@__DIR__,"carla","sidecar.py"),sidecar_args=String[],protocol="JFCARLA1")
    exclusive || throw(ArgumentError("a dedicated caller-owned server requires exclusive=true"))
    isfinite(timeout) && 0<timeout<=30 || throw(ArgumentError("invalid timeout"))
    isfinite(dt) && 0<dt<=0.1 || throw(ArgumentError("invalid fixed time step"))
    isfinite(lateral_jitter) && 0<=lateral_jitter<=.5 && isfinite(yaw_jitter) && 0<=yaw_jitter<=6 ||
        throw(ArgumentError("invalid spawn perturbation envelope"))
    sidecar=sidecar_path
    cmd=`$python -u $sidecar --host $host --port $port --timeout $timeout --dt $dt --exclusive --expected-map $expected_map --lateral-jitter $lateral_jitter --yaw-jitter $yaw_jitter $sidecar_args`
    if client_path!==nothing
        cmd=addenv(cmd,"PYTHONPATH"=>abspath(client_path))
    end
    io=open(cmd,"r+")
    try
        greeting=_carla_bounded_read(()->readline(io),io,timeout+5)
        greeting=="READY $protocol 0.9.16" || throw(ErrorException("CARLA startup failed: $greeting"))
    catch
        close(io)
        rethrow()
    end
    CarlaSession(io,timeout+5,-1,-Inf,:infer,false)
end

"Submit full brake and latch the session; acknowledgement is not physical stopping."
function emergency_stop_carla!(session)
    session.closed && return false
    session.mode=:fault
    try
        println(session.io,"EMERGENCY_STOP");flush(session.io)
        return _carla_bounded_read(()->readline(session.io),session.io,min(session.timeout,2.))=="STOPPED"
    catch
        return false
    end
end
function _carla_response!(session)
    session.closed && throw(ArgumentError("CARLA session is closed"))
    frame=try
        _carla_bounded_read(session.io,session.timeout) do
            read_carla_frame(session.io;previous_frame=session.previous_frame,previous_time=session.previous_time)
        end
    catch
        emergency_stop_carla!(session);rethrow()
    end
    session.previous_frame,session.previous_time=frame.id,frame.timestamp
    frame
end

function reset_carla!(session::CarlaSession;seed=19001,spawn_index=0,mode::Symbol=:infer)
    mode in (:infer,:collect) || throw(ArgumentError("unknown mode"))
    session.closed && throw(ArgumentError("CARLA session is closed"))
    seed>=0 && spawn_index>=0 || throw(ArgumentError("invalid seed/spawn"))
    session.previous_frame,session.previous_time=-1,-Inf
    session.mode=mode
    println(session.io,"RESET $seed $spawn_index $mode"); flush(session.io)
    _carla_response!(session)
end

function step_carla!(session::CarlaSession,control=nothing)
    session.closed && throw(ArgumentError("CARLA session is closed"))
    session.mode===:fault && throw(ArgumentError("input fault latched;RESET required"))
    if session.mode===:collect
        control===nothing || throw(ArgumentError("teacher collection does not accept policy actions"))
        println(session.io,"STEP")
    else
        if !(control!==nothing && length(control)==3 && all(isfinite,control))
            emergency_stop_carla!(session)
            throw(ArgumentError("finite normalized steer/throttle/brake required"))
        end
        steer,throttle,brake=Float32.(control)
        println(session.io,"STEP $steer $throttle $brake")
    end
    flush(session.io)
    _carla_response!(session)
end

"The policy boundary intentionally excludes frame IDs, teacher and event metadata."
carla_observation(frame::CarlaFrame)=visual_observation(frame.image,frame.speed)

function close_carla!(session::CarlaSession)
    session.closed && return
    try
        println(session.io,"CLOSE");flush(session.io)
        ack=_carla_bounded_read(()->readline(session.io),session.io,session.timeout)
        ack=="CLOSED" || throw(ErrorException("CARLA cleanup unconfirmed: $ack"))
    finally
        session.closed=true
        close(session.io)
    end
end

"""CARLA-native action units: steer[-1,1], throttle[0,1], brake[0,1]."""
function carla_policy_control(model::VisualDrivingPolicy,obs::VisualObservation)
    visual_observation(obs.image,obs.speed)
    size(obs.image)==(model.image_size...,3) || throw(DimensionMismatch("CARLA image/model mismatch"))
    raw=visual_actions(model,reshape(obs.image,size(obs.image)...,1),Float32[obs.speed])
    steer,signed=raw[1,1],raw[2,1]
    (clamp(steer,-0.7f0,0.7f0),clamp(signed,0f0,0.6f0),clamp(-signed,0f0,1f0))
end
