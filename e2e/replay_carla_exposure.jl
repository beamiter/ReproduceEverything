using Random,SHA,TOML
function replay_exposure(logfile,output;seed=1209001,n=512,batch=64)
    ispath(output)&&error("new exposure output required");n==512&&batch==64&&Sys.WORD_SIZE==64&&VERSION==v"1.12.6"||error("original sampler runtime/shape required")
    lines=readlines(logfile);lines[1]=="update,arm,loss,cnn_gradient_norm,slot_order_sha256,images_exposed"||error("unexpected update ledger")
    rows=split.(lines[2:end],',');length(rows)==1600||error("exact800paired updates required");rng=MersenneTwister(seed);exposure=zeros(Int,n);order=Int[]
    for u in 1:800
        offset=(u-1)%8;offset==0&&(order=randperm(rng,n));ids=order[64offset+1:64offset+64];h=bytes2hex(sha256(reinterpret(UInt8,ids)))
        for arm in 1:2
            r=rows[2(u-1)+arm];length(r)==6&&parse(Int,r[1])==u&&parse(Int,r[2])==arm&&r[5]==h&&parse(Int,r[6])==64u||error("logged actual slot order/exposure mismatch at update $(u) arm $(arm)")
        end
        exposure[ids].+=1
    end
    minimum(exposure)==maximum(exposure)==100&&sum(exposure)==51200||error("nonuniform actual exposure");mkpath(output)
    open(joinpath(output,"exposure.csv"),"w") do f;println(f,"slot,exposure");for i in 1:n;println(f,i,",",exposure[i]);end;end
    open(joinpath(output,"proof.toml"),"w") do f;TOML.print(f,Dict("original_runtime"=>string(VERSION),"seed"=>seed,"batchsize"=>batch,"slots"=>n,"paired_updates"=>800,"logged_hashes_verified"=>1600,"exposure_per_arm"=>sum(exposure),"minimum_per_slot"=>minimum(exposure),"maximum_per_slot"=>maximum(exposure),"ledger_sha256"=>bytes2hex(sha256(read(logfile))),"network_forwards"=>0,"training_updates"=>0));end
    println("all1600logged batch hashes verified;512slots each100 actual exposures;no model loaded")
end
if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    length(ARGS)==4&&ARGS[1]=="--ledger"&&ARGS[3]=="--output"||error("--ledger --output required")
    replay_exposure(ARGS[2],ARGS[4])
end
