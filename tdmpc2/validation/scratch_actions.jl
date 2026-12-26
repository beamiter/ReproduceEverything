# Recompute motor commands in a fresh Julia process using only the saved
# policy and recorded observations. No World or MuJoCo assets required.
include(joinpath(@__DIR__,"..","scripts","scratch_td.jl"))

function check_actions(act,controller,dir,group;digest=nothing)
    out = zeros(6)
    files = filter(f->endswith(f,".json"),readdir(dir;join=true))
    isempty(files) && error("No traces for $group")
    for file in files
        ep = JSON3.read(read(file))
        ep.model==group && ep.task=="walker-walk" && length(ep.actions)==500 ||
            error("Metadata mismatch for $file")
        isnothing(digest) || ep.config.policy_sha256==digest || error("Wrong policy for $file")
        s = SW.State()
        for i in 1:500
            o = collect(Float64,ep.observations[i])
            act(s,o,i-1)==ep.actions[i] || error("Action $i differs in $file")
            SW.action!(out,controller,o,i-1)==ep.actions[i] || error("Buffered action $i differs in $file")
        end
    end
    println(group," matched ",500*length(files)," decisions")
end

function verify(models,dir)
    for group in ("initial","trained")
        path = joinpath(models,"$group.walk")
        p = SW.load_policy(path)
        digest = bytes2hex(open(SHA.sha256,path))
        check_actions(SW.Controller(p),joinpath(dir,group),group;digest) do s,o,t
            SW.action!(s,p,o,t)
        end
    end
end

function verify_td(models,dir)
    rise = getrise(models)
    m = load_policy(joinpath(models,"gait.tdm"))
    check_actions(SW.Controller(rise,m),dir,"scratch_td") do s,o,t
        SW.Rise.action!(s,rise,o,t,(x,k)->td_action(m,x,k))
    end
end

if length(ARGS)==2
    verify(ARGS...)
elseif length(ARGS)==3 && ARGS[1]=="--td"
    verify_td(ARGS[2],ARGS[3])
else
    error("Expected [--td] <checkpoint directory> <trajectory directory>")
end
