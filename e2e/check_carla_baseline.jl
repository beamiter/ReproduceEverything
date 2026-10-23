# Validate only the trusted successful raw-RGB checkpoint, before native startup.
include("run_carla_ready_policy.jl")
function baseline_checkpoint_main(args=ARGS)
    length(args)==6&&args[1]=="--checkpoint"&&args[3]=="--sha"&&args[5]=="--parameter-sha"||error("trusted checkpoint/hash required")
    bytes2hex(JuliaFunE2E.sha256(read(args[2])))==args[4]||error("checkpoint file hash mismatch; no deserialization")
    VERSION==v"1.12.6"&&pkgversion(Flux)==v"0.16.10"||error("baseline Julia/Flux runtime mismatch")
    saved=deserialize(args[2]);m=saved["model"]
    m isa VisualDrivingPolicy&&get(saved,"backend","")=="carla-road"&&sum(length,Flux.trainables(m))==36626||error("successful baseline type/backend required; diagnostics rejected")
    before=fit_parameter_hash(m);before==args[6]||error("parameter hash mismatch")
    x=zeros(Float32,64,40,3,1);y=visual_actions(m,x,Float32[3],reshape(Float32[0,1,0],3,1));size(y)==(2,1)&&all(isfinite,y)||error("baseline forward failed")
    before==fit_parameter_hash(m)||error("preflight mutated weights")
    TOML.print(stdout,Dict("julia"=>string(VERSION),"flux"=>string(pkgversion(Flux)),"checkpoint_sha256"=>args[4],"parameter_sha256"=>before,"parameters"=>36626,"forward_finite"=>true,"synthetic_smoke_only"=>true))
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&baseline_checkpoint_main()
