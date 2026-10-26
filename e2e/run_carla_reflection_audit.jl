include("run_carla_reflection_fit.jl")

function reference_rgb(bytes;w=64,h=40)
    length(bytes)==w*h*3||error("RGB byte count")
    out=Array{Float32}(undef,w,h,3)
    for y in 1:h,x in 1:w,c in 1:3
        out[x,y,c]=Float32(bytes[3((y-1)*w+x-1)+c])/255f0
    end
    out
end
function reference_horizontal(x)
    out=similar(x)
    for n in axes(x,4),c in axes(x,3),y in axes(x,2),column in axes(x,1)
        out[column,y,c,n]=x[size(x,1)+1-column,y,c,n]
    end
    out
end
function reference_projection(a,b)
    size(a)==size(b)&&size(a,1)==2||error("steer/drive actions required")
    out=similar(a)
    for i in axes(a,2)
        out[1,i]=.5f0*a[1,i]-.5f0*b[1,i]
        out[2,i]=.5f0*a[2,i]+.5f0*b[2,i]
    end
    out
end
function manual_context_action(base,x,v,c)
    h=base.encoder(x)
    context=Array{eltype(h)}(undef,52,size(x,4))
    context[1:48,:]=h
    for i in eachindex(v)
        context[49,i]=v[i]/8f0
        for j in 1:3;context[49+j,i]=c[j,i];end
    end
    raw=base.head(context)
    tanh.(raw),raw
end

function reflection_audit(root)
    ispath(joinpath(root,"decomposition.csv"))&&error("preserve existing diagnostic")
    plan=TOML.parsefile(joinpath(root,"paths.toml"))
    for (p,h) in zip(plan["input_paths"],plan["input_sha256"])
        bytes2hex(JuliaFunE2E.sha256(read(p)))==h||error("frozen audit input changed")
    end
    rows=_minimal_csv(plan["records"]);length(rows)==552||error("fixed 552 required")
    proof=Dict{String,Any}[];cnn_calls=0;sample_passes=0;maxpixels=0.;maxmirror=0.;maxcombine=0.;maxmanual=0.;maxsaved=0.;batch_samples=0
    open(joinpath(root,"decomposition.csv"),"w") do io
        println(io,"model,role,slot,side,driver,episode,frame,target_steer,target_drive,raw_original_steer,raw_mirror_steer,corrected_mirror_steer,original_term,mirror_term,projected_steer,actual_checkpoint_steer,raw_original_drive,raw_mirror_drive,projected_drive,preactivation_original_steer,preactivation_mirror_steer")
        for (name,path) in zip(plan["names"],plan["checkpoints"])
            filehash=bytes2hex(JuliaFunE2E.sha256(read(path)));checkpoint=deserialize(path);stored=checkpoint["model"]
            base=stored isa ReflectionDrivingPolicy ? stored.base : stored
            before=fit_parameter_hash(base);projection=ReflectionDrivingPolicy(base,true)
            for role in ("train","development")
                selected=filter(r->r["role"]==role,rows);data=reflection_data(plan["data"],role);n=length(selected)
                x=data.images;reference=similar(x)
                for(i,r) in enumerate(selected)
                    parse(Int,r["slot"])==i||error("row order")
                    image=reference_rgb(read(r["rgb_file"]))
                    maxpixels=max(maxpixels,Float64(maximum(abs.(image.-x[:,:,:,i]))))
                    JuliaFunE2E._image_hash(image)==r["tensor_sha256"]||error("independent current tensor mismatch")
                    reference[:,:,:,i]=image
                end
                mx=reference_horizontal(reference);maxmirror=max(maxmirror,Float64(maximum(abs.(mx.-reverse(x;dims=1)))))
                for(i,r) in enumerate(selected)
                    JuliaFunE2E._image_hash(mx[:,:,:,i])==r["mirror_tensor_sha256"]||error("Python/Julia mirror axis mismatch")
                end
                c=data.commands;mc=similar(c)
                for i in axes(c,2);mc[1,i]=c[3,i];mc[2,i]=c[2,i];mc[3,i]=c[1,i];end
                mc==mirror_navigation(c)||error("navigation reference mismatch")
                a=visual_actions(base,x,data.speeds,c);b=visual_actions(base,mx,data.speeds,mc)
                manual_a,raw_a=manual_context_action(base,x,data.speeds,c);manual_b,raw_b=manual_context_action(base,mx,data.speeds,mc)
                maxmanual=max(maxmanual,Float64(maximum(abs.(manual_a.-a))),Float64(maximum(abs.(manual_b.-b))))
                reference_y=reference_projection(a,b)
                actual_y=visual_actions(projection,x,data.speeds,c);actual_mirror=visual_actions(projection,mx,data.speeds,mc)
                maxcombine=max(maxcombine,Float64(maximum(abs.(reference_y.-actual_y))))
                maximum(abs.(actual_y[1,:].+actual_mirror[1,:]))<=2e-6&&maximum(abs.(actual_y[2,:].-actual_mirror[2,:]))<=2e-6||error("production equivariance mismatch")
                cnn_calls+=8;sample_passes+=8n;batch_samples+=n
                if name=="identity_control"
                    actual_checkpoint=visual_actions(stored,x,data.speeds,c);cnn_calls+=2;sample_passes+=2n
                elseif name=="reflection"
                    stored.projected||error("candidate projection disabled");actual_checkpoint=actual_y
                else
                    actual_checkpoint=a
                end
                if name!="initializer"
                    saved=reshape(copy(reinterpret(Float32,read(joinpath(plan["previous_fit"],name,role*"-predictions.f32")))),2,n)
                    maxsaved=max(maxsaved,Float64(maximum(abs.(saved.-actual_checkpoint))))
                end
                for(i,r) in enumerate(selected)
                    println(io,join((name,role,i,r["side"],r["driver"],r["episode"],r["frame"],data.labels[:,i]...,
                        a[1,i],b[1,i],-b[1,i],.5f0*a[1,i],-.5f0*b[1,i],reference_y[1,i],actual_checkpoint[1,i],a[2,i],b[2,i],reference_y[2,i],raw_a[1,i],raw_b[1,i]),","))
                end
            end
            fit_parameter_hash(base)==before&&bytes2hex(JuliaFunE2E.sha256(read(path)))==filehash||error("audit mutated checkpoint")
            push!(proof,Dict("model"=>name,"file_sha256"=>filehash,"parameter_sha256"=>before,"unchanged"=>true))
        end
    end
    maxpixels==maxmirror==0&&maxcombine<=2e-6&&maxmanual<=2e-6&&maxsaved<=2e-6&&cnn_calls<=60||error("independent contract discrepancy")
    open(joinpath(root,"model-proof.toml"),"w") do io
        TOML.print(io,Dict("models"=>proof,"raw_RGB_tensor_max_delta"=>maxpixels,"horizontal_mirror_max_delta"=>maxmirror,
            "independent_projection_max_delta"=>maxcombine,"manual_context_max_delta"=>maxmanual,"saved_output_max_delta"=>maxsaved,
            "logical_base_CNN_batch_calls"=>cnn_calls,"logical_sample_CNN_evaluations"=>sample_passes,"current_input_model_pairs"=>batch_samples,
            "gradients"=>0,"optimizer_steps"=>0,"CARLA_runs"=>0,"heldout"=>0);sorted=true)
    end
    println("independent reflection contract and component replay completed; no training or simulation")
end
abspath(PROGRAM_FILE)==abspath(@__FILE__)&&reflection_audit(only(ARGS))
