# Stdlib-only verification of actual logged history-training slot exposure.
using Random,SHA,TOML
function replay_history_exposure(args=ARGS)
    length(args)==4&&args[1]=="--ledger"&&args[3]=="--output"||error("--ledger --output")
    VERSION==v"1.12.6"&&Sys.WORD_SIZE==64||error("exact original RNG runtime required")
    ledger=args[2];out=args[4];ispath(out)&&error("new proof path required")
    rows=split.(readlines(ledger),',');length(rows)==1601||error("all1600actualupdates required")
    keys=rows[1];at(k)=findfirst(==(k),keys);rng=MersenneTwister(1511001);exposure=zeros(Int,512);index=1;update=0
    for epoch in 1:100
        order=randperm(rng,512)
        for start in 1:64:512
            update+=1;ids=order[start:start+63];hash=bytes2hex(sha256(reinterpret(UInt8,ids)))
            for arm in 1:2
                index+=1;r=rows[index]
                parse(Int,r[at("update")])==update&&parse(Int,r[at("arm")])==arm&&r[at("slot_order_sha256")]==hash&&parse(Int,r[at("images_exposed")])==update*64||error("actual sample order/exposure ledger mismatch")
            end
            exposure[ids].+=1
        end
    end
    all(==(100),exposure)||error("unequal actualslotexposure")
    open(out,"w") do io;TOML.print(io,Dict("ledger_sha256"=>bytes2hex(sha256(read(ledger))),"runtime"=>string(VERSION),"seed"=>1511001,"logged_hashes_verified"=>1600,"actual_updates_per_arm"=>800,"unique_current_slots"=>512,"min_actual_exposure"=>minimum(exposure),"max_actual_exposure"=>maximum(exposure),"total_current_exposure_per_arm"=>sum(exposure),"gradient_updates"=>0,"model_forwards"=>0));end
    println("verified all1600logged hashes;512slots each100actualexposures")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&replay_history_exposure()
