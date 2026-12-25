"""Replay independent observations recorded from the upstream TorchScript loop."""
module UnitreeVerify
using UnitreeRLGym, JSON3, ZipArchives, SHA, LinearAlgebra
const U = UnitreeRLGym
const DATA = joinpath(@__DIR__,"..","test","data")
const DIGEST = "bbe1eef1b57594947f4a943c92659d925486e2611c59f46a4b85f460aad1a62c"

function frames(archive,robot)
    c = U.config(robot)
    function matrix(field,n,T=Float32)
        data = zip_readentry(archive,"$robot/$field")
        word = T === Float32 ? UInt32 : UInt64
        values = reinterpret(T,ltoh.(reinterpret(word,data)))
        return reshape(values,n,160)
    end
    return (;qpos=matrix("qpos",7+c.n,Float64),qvel=matrix("qvel",6+c.n,Float64),
             cmd=matrix("cmd",3),obs=matrix("obs",c.nobs),action=matrix("action",c.n),
             target=matrix("target",c.n),hidden=matrix("hidden",64),cell=matrix("cell",64),
             tau=matrix("tau",c.n,Float64))
end

function verify_policy(archive,robot)
    f = frames(archive,robot)
    c = U.Controller(robot)
    policy = c.policy
    mem = U.Memory(policy)
    dest = similar(c.action)
    observation = similar(c.observation)
    target = similar(c.target)
    previous = zeros(Float32,c.cfg.n)
    err = Dict{Symbol,Float64}()
    function check(field,actual,expected)
        diff = maximum(abs,actual.-expected)
        err[field] = max(get(err,field,0.),diff)
    end
    # Separate network error on identical observations from error accumulated
    # by our own action history on the same trajectory of robot states.
    for i in axes(f.obs,2)
        U.act!(dest,mem,policy,f.obs[:,i])
        check(:action,dest,f.action[:,i])
        check(:hidden,mem.hidden,f.hidden[:,i])
        check(:cell,mem.cell,f.cell[:,i])
        q,v = f.qpos[:,i],f.qvel[:,i]
        U.observe!(observation,c.cfg,q,v,previous,f.cmd[:,i],i*c.cfg.decimation)
        check(:observation,observation,f.obs[:,i])
        previous .= f.action[:,i]
        U.targets!(target,c.cfg,previous)
        check(:decoded_target,target,f.target[:,i])
        U.update!(c,q,v,f.cmd[:,i])
        check(:feedback_observation,c.observation,f.obs[:,i])
        check(:feedback_action,c.action,f.action[:,i])
        check(:target,c.target,f.target[:,i])
        U.pd!(c.torque,c.cfg,f.target[:,i],q,v)
        check(:pd_torque,c.torque,f.tau[:,i])
    end
    all(e -> isfinite(e) && e < 5e-5,values(err)) || error("reference mismatch on $robot: $err")
    return (;robot,sha256=U.weights_sha256(robot),frames=size(f.obs,2),
             actions=length(f.action),max_abs=err)
end

function verify()
    bytes = read(joinpath(DATA,"reference.zip"))
    bytes2hex(sha256(bytes)) == DIGEST || error("reference archive mismatch")
    archive = ZipReader(bytes)
    return (;julia=string(VERSION),upstream=U.REVISION,reference_sha256=DIGEST,
             models=[verify_policy(archive,r) for r in U.ROBOTS])
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    isempty(ARGS) || error("usage: verify.jl")
    BLAS.set_num_threads(1)
    JSON3.pretty(verify())
    println()
end
end
