include("run_carla_scale.jl")
function identifiability_main(args=ARGS)
    length(args)==4&&args[1]=="--plan"&&args[3]=="--output"||error("--plan --output required")
    p=TOML.parsefile(args[2]);out=abspath(args[4]);ispath(out)&&error("new output required");mkpath(out)
    for (file,h) in zip(p["input_paths"],p["input_sha256"]);bytes2hex(JuliaFunE2E.sha256(read(file)))==h||error("frozen input changed");end
    rows=_minimal_csv(p["records"]);n=length(rows);n<=1400||error("frozen row budget");images=Array{Float32}(undef,64,40,3,n);speed=zeros(Float32,n);command=zeros(Float32,3,n)
    for (i,r) in enumerate(rows)
        bytes=read(r["file"]);length(bytes)==7680||error("raw RGB size");images[:,:,:,i]=permutedims(reshape(Float32.(bytes)./255f0,3,64,40),(2,3,1));speed[i]=parse(Float32,r["speed"]);command[parse(Int,r["command"]),i]=1
        JuliaFunE2E._image_hash(images[:,:,:,i])==r["image_sha256"]||error("RGB preprocessing changed")
    end
    proofs=Dict{String,Any}[]
    for (name,path) in zip(p["model_names"],p["model_paths"])
        m=deserialize(path)["model"];before=fit_parameter_hash(m);pred=zeros(Float32,2,n);conv=zeros(Float32,640,n);dense=zeros(Float32,48,n);counter=zeros(Float32,2,n,2);selected=findall(i->rows[i]["counterfactual"]=="1",1:n)
        for at in 1:64:n
            ids=at:min(n,at+63);x=images[:,:,:,ids];a=m.encoder[1](x);a=m.encoder[2](a);a=m.encoder[3](a);f=reshape(a,640,:);h=m.encoder[5](f);conv[:,ids]=f;dense[:,ids]=h;pred[:,ids]=visual_actions(m,x,speed[ids],command[:,ids])
            # Assert the extracted path is exactly the production encoder/head.
            tanh.(m.head(vcat(h,reshape(speed[ids],1,:)./8f0,command[:,ids])))≈pred[:,ids]||error("feature path differs")
        end
        for (j,c) in enumerate((1,3))
            cmd=zeros(Float32,3,length(selected));cmd[c,:].=1;counter[:,selected,j]=visual_actions(m,images[:,:,:,selected],speed[selected],cmd)
        end
        for (suffix,values) in (("predictions",pred),("conv3",conv),("dense48",dense),("navigation",counter));open(joinpath(out,name*"-"*suffix*".f32"),"w") do f;write(f,values);end;end
        unchanged=before==fit_parameter_hash(m);unchanged||error("model mutated");push!(proofs,Dict("model"=>name,"parameter_sha256"=>before,"unchanged"=>true,"records"=>n,"actual_predictions"=>n,"counterfactual_predictions"=>2length(selected),"counterfactual_batch_forwards"=>2,"ordinary_batch_forwards"=>cld(n,64),"feature_path_matches"=>true));println(name," frozen inference complete n=",n);flush(stdout)
    end
    open(joinpath(out,"proof.toml"),"w") do f;TOML.print(f,Dict("models"=>proofs,"training_updates"=>0,"CARLA_resets"=>0,"features"=>["conv3flatten640","dense48"],"records"=>n));end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&identifiability_main()
