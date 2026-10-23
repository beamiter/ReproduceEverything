#!/usr/bin/env julia
# Read-only checkpoint gradients and six explicitly fresh-Adam counterfactual steps.
include("run_carla_matched.jl")
gradient_sign(x)=x<-.02 ? "negative" : x>.02 ? "positive" : "near_zero"
function gradient_groups(rows,labels)
    names=[r["side"]*"_"*r["driver"]*"_"*gradient_sign(labels[1,i]) for (i,r) in enumerate(rows)]
    Dict(name=>findall(==(name),names) for name in sort(unique(names)))
end
function exposure_loss(model,data,ids,weights)
    pred=visual_actions(model,data.images[:,:,:,ids],data.speeds[ids],data.commands[:,ids])
    errors=reshape(Float32[1,.2],2,1).*(pred.-data.labels[:,ids])
    sum(vec(sum(abs2,errors;dims=1)).*weights)/2
end
function section_vectors(object)
    result=Dict("all"=>Float64.(fit_parameter_vector(object)),"encoder"=>Float64.(fit_parameter_vector(object.encoder)),"head"=>Float64.(fit_parameter_vector(object.head)))
    vcat(result["encoder"],result["head"])==result["all"] || error("parameter section order")
    result
end
function vector_relation(a,b)
    na=norm(a);nb=norm(b);value=dot(a,b)
    Dict("dot"=>value,"cosine"=>na>0 && nb>0 ? value/(na*nb) : 0.,"cosine_defined"=>na>0 && nb>0,"norm_a"=>na,"norm_b"=>nb)
end
function counterfactual_ids(batch,rows,labels)
    all(r["role"]=="train" for r in rows) || error("counterfactual optimizer accepts TRAIN rows only")
    focus=[i for i in batch if rows[i]["side"]=="right" && rows[i]["driver"]=="learner" && labels[1,i]<-.02]
    rest=[i for i in batch if !(rows[i]["side"]=="right" && rows[i]["driver"]=="learner" && labels[1,i]<-.02)]
    length(batch)==64 && !isempty(focus) && !isempty(rest) || error("fixed last-batch partition unavailable")
    Dict("original_last_batch"=>batch,"right_negative_only"=>focus,"last_batch_without_right_negative"=>rest)
end
function group_observations(data,rows,pred,groups,exposure)
    out=Dict{String,Any}()
    for (name,ids) in groups
        m=scale_output_metrics(pred,data.labels,ids)
        m["episodes"]=sort(unique(rows[i]["episode"] for i in ids));m["episode_count"]=length(m["episodes"]);m["unique_images"]=length(Set(JuliaFunE2E._image_hash(data.images[:,:,:,i]) for i in ids));m["exposure"]=sum(exposure[ids])
        m["target_min"]=Float64(minimum(data.labels[1,ids]));m["target_max"]=Float64(maximum(data.labels[1,ids]));m["target_abs_mean"]=Float64(mean(abs,data.labels[1,ids]))
        m["obvious_wrong_sign"]=count(i->abs(data.labels[1,i])>.02 && abs(pred[1,i])>.05 && pred[1,i]*data.labels[1,i]<0,ids)
        out[name]=m
    end
    out
end
function gradient_main(args=ARGS)
    if "--help" in args;println("Frozen two-checkpoint group gradient audit: --plan <paths.toml> --output <empty>; at most60 gradients/six fresh Adam steps,no fitting or CARLA");return;end
    allowed=Set(["--plan","--output"])
    iseven(length(args)) && all(args[i] in allowed for i in 1:2:length(args)) || error("invalid gradient options")
    option(k)=carla_option(args,k,"");all(!isempty(option(k)) for k in allowed) || error("gradient options required")
    output=option("--output");isdir(output) && !isempty(readdir(output)) && error("output must be empty")
    plan=TOML.parsefile(option("--plan"));paths=TOML.parsefile(plan["data_plan"])
    hashfile(p)=bytes2hex(JuliaFunE2E.sha256(read(p)))
    for (p,h) in zip(plan["input_paths"],plan["input_sha256"]);hashfile(p)==h || error("frozen gradient input changed");end
    data=load_control_dataset(paths["sources"];target=:desired);data.unique_samples==8764 || error("source index drift")
    rows_by_arm=[_minimal_csv(paths[k]) for k in ("old_manifest","new_manifest")];devrows=_minimal_csv(paths["development"]);dev=matched_subset(data,devrows;split=:validation)
    counts=Dict("forward"=>0,"gradient"=>0,"optimizer_steps"=>0);started=time();mkpath(output)
    function tick(kind)
        counts[kind]+=1
        counts["forward"]<=84 && counts["gradient"]<=60 && counts["optimizer_steps"]<=6 && time()-started<180 || error("frozen gradient diagnostic budget")
    end
    function predict(model,ds)
        tick("forward");p=visual_actions(model,ds.images,ds.speeds,ds.commands);all(isfinite,p) || error("nonfinite predictions");p
    end
    function gradient(model,ds,ids;weights=nothing)
        tick("gradient");tick("forward")
        loss,g=Flux.withgradient(m->weights===nothing ? JuliaFunE2E._visual_loss(m,ds.images[:,:,:,ids],ds.speeds[ids],ds.labels[:,ids],ds.commands[:,ids]) : exposure_loss(m,ds,ids,weights),model)
        vectors=section_vectors(g[1]);isfinite(loss) && all(v->all(isfinite,v),values(vectors)) || error("nonfinite group gradient")
        (;loss=Float64(loss),gradient=g[1],vectors)
    end
    records=Dict{String,Any}()
    for (arm,rows) in zip(("old_two","new_six"),rows_by_arm)
        train=matched_subset(data,rows);matched_isolation(train,rows,dev,devrows)
        folder=joinpath(output,arm);mkpath(folder)
        checkpoint=plan[arm*"_checkpoint"];saved=deserialize(checkpoint);get(saved,"optimizer_saved",true)===false || error("unexpected historical optimizer claim")
        model=saved["model"];original_hash=fit_parameter_hash(model)
        exposure_rows=_minimal_csv(plan[arm*"_exposure"]);exposure=parse.(Int,[r["exposures"] for r in exposure_rows]);length(exposure)==128 && sum(exposure)==51200 || error("exposure drift")
        all(exposure_rows[i]["source_index"]==rows[i]["index"] for i in 1:128) || error("exposure row drift")
        groups=gradient_groups(rows,train.labels);devgroups=gradient_groups(devrows,dev.labels);length(groups)==length(devgroups)==8 || error("predefined group inventory drift")
        datasets=Dict("train"=>train,"development"=>dev);rowsets=Dict("train"=>rows,"development"=>devrows);group_sets=Dict("train"=>groups,"development"=>devgroups)
        before=Dict(role=>group_observations(ds,rowsets[role],predict(model,ds),group_sets[role],role=="train" ? exposure : zeros(Int,96)) for (role,ds) in datasets)
        uniform=gradient(model,train,collect(1:128));weighted=gradient(model,train,collect(1:128);weights=Float32.(exposure./sum(exposure)))
        unweighted_groups=Dict{String,Any}();weighted_groups=Dict{String,Any}();dev_gradients=Dict{String,Any}();group_report=Dict{String,Any}()
        for name in sort(collect(keys(groups)))
            ids=groups[name];unweighted_groups[name]=gradient(model,train,ids);weighted_groups[name]=gradient(model,train,ids;weights=Float32.(exposure[ids]./sum(exposure[ids])))
            group_report[name]=Dict("uniform_loss"=>unweighted_groups[name].loss,"conditional_exposure_loss"=>weighted_groups[name].loss,"probability"=>sum(exposure[ids])/sum(exposure),"norms"=>Dict(k=>norm(v) for (k,v) in weighted_groups[name].vectors))
        end
        for name in sort(collect(keys(devgroups)));dev_gradients[name]=gradient(model,dev,devgroups[name]);end
        reconstruction=Dict{String,Any}()
        for section in ("all","encoder","head")
            u=sum(length(groups[k])/128 .* unweighted_groups[k].vectors[section] for k in keys(groups))
            w=sum(sum(exposure[groups[k]])/sum(exposure) .* weighted_groups[k].vectors[section] for k in keys(groups))
            ru=norm(u.-uniform.vectors[section])/max(norm(uniform.vectors[section]),1e-12);rw=norm(w.-weighted.vectors[section])/max(norm(weighted.vectors[section]),1e-12)
            ru<1e-4 && rw<1e-4 || error("group loss gradient reconstruction")
            reconstruction[section]=Dict("uniform_relative_error"=>ru,"exposure_relative_error"=>rw,"uniform_norm"=>norm(uniform.vectors[section]),"exposure_norm"=>norm(weighted.vectors[section]))
        end
        isapprox(sum(length(groups[k])/128*unweighted_groups[k].loss for k in keys(groups)),uniform.loss;rtol=1e-4) || error("uniform reduction mismatch")
        isapprox(sum(sum(exposure[groups[k]])/sum(exposure)*weighted_groups[k].loss for k in keys(groups)),weighted.loss;rtol=1e-4) || error("exposure reduction mismatch")
        relations=Dict{String,Any}()
        for (domain,gradients) in (("train",weighted_groups),("development",dev_gradients)),name in sort(collect(keys(gradients)))
            relations[domain*"/"*name]=Dict("versus_weighted_total"=>Dict(s=>vector_relation(gradients[name].vectors[s],weighted.vectors[s]) for s in ("all","encoder","head")),"versus_train_groups"=>Dict(k=>Dict(s=>vector_relation(gradients[name].vectors[s],weighted_groups[k].vectors[s]) for s in ("all","encoder","head")) for k in sort(collect(keys(groups)))))
        end
        # Central differences on two deterministic real TRAIN frames, never DEV.
        selected=[first(groups["left_teacher_negative"]),first(groups["right_learner_negative"])];small=(;images=Float64.(train.images[:,:,:,selected]),speeds=Float64.(train.speeds[selected]),labels=Float64.(train.labels[:,selected]),commands=Float64.(train.commands[:,selected]))
        numeric_model=Flux.f64(model);numeric=gradient(numeric_model,small,[1,2];weights=[.25,.75]);checks=Dict{String,Any}[]
        for (name,parameter,ad) in [("encoder_conv1",numeric_model.encoder[1].weight,numeric.gradient.encoder.layers[1].weight),("head_final_bias",numeric_model.head[2].bias,numeric.gradient.head.layers[2].bias)]
            i=argmax(abs.(ad));old=parameter[i];epsilon=1e-6
            parameter[i]=old+epsilon;tick("forward");plus=exposure_loss(numeric_model,small,[1,2],[.25,.75])
            parameter[i]=old-epsilon;tick("forward");minus=exposure_loss(numeric_model,small,[1,2],[.25,.75]);parameter[i]=old
            fd=(plus-minus)/(2epsilon);absolute=abs(fd-ad[i]);relative=absolute/max(abs(fd),abs(ad[i]),1e-12);passed=absolute<=1e-7 || relative<=.005;passed || error("numeric exposure gradient failed")
            push!(checks,Dict("parameter"=>name,"analytic"=>ad[i],"finite_difference"=>fd,"absolute_error"=>absolute,"relative_error"=>relative,"passed"=>passed))
        end
        batch_rows=_minimal_csv(plan[arm*"_batches"]);length(batch_rows)==800 && batch_rows[end]["update"]=="800" || error("fixed last batch changed")
        batch=parse.(Int,split(batch_rows[end]["local_indices"],":"));branches=counterfactual_ids(batch,rows,train.labels);counter=Dict{String,Any}();branch_gradients=Dict{String,Any}()
        for branch in ("original_last_batch","right_negative_only","last_batch_without_right_negative")
            ids=branches[branch];local_model=deepcopy(model);prior=section_vectors(local_model);state=Flux.setup(Flux.Adam(.0003f0),local_model);g=gradient(local_model,train,ids);branch_gradients[branch]=g.vectors
            tick("optimizer_steps");Flux.update!(state,local_model,g.gradient);current=section_vectors(local_model);delta=Dict(s=>current[s].-prior[s] for s in keys(prior))
            after=Dict(role=>group_observations(ds,rowsets[role],predict(local_model,ds),group_sets[role],role=="train" ? exposure : zeros(Int,96)) for (role,ds) in datasets)
            effect=Dict(role=>Dict(name=>Dict("actual_loss_change"=>after[role][name]["loss"]-before[role][name]["loss"],"linear_loss_change"=>dot((role=="train" ? unweighted_groups : dev_gradients)[name].vectors["all"],delta["all"])) for name in keys(group_sets[role])) for role in keys(datasets))
            counter[branch]=Dict("draws"=>length(ids),"unique_slots"=>length(unique(ids)),"local_indices"=>ids,"fresh_adam"=>true,"historical_momentum_restored"=>false,"steps"=>1,"input_split"=>"train","batch_loss_before"=>g.loss,"delta_norms"=>Dict(s=>norm(delta[s]) for s in keys(delta)),"actual_update_versus_negative_gradient"=>Dict(s=>vector_relation(delta[s],-g.vectors[s]) for s in keys(delta)),"before"=>before,"after"=>after,"loss_changes"=>effect)
        end
        batch_reconstruction=Dict{String,Float64}()
        for section in ("all","encoder","head")
            combined=sum(length(branches[k])/64 .* branch_gradients[k][section] for k in ("right_negative_only","last_batch_without_right_negative"))
            exact=branch_gradients["original_last_batch"][section];relative=norm(combined.-exact)/max(norm(exact),1e-12);relative<1e-4 || error("last-batch gradient partition mismatch");batch_reconstruction[section]=relative
        end
        fit_parameter_hash(model)==original_hash || error("frozen checkpoint model mutated")
        record=Dict("checkpoint_parameter_sha256"=>original_hash,"historical_optimizer_available"=>false,"before"=>before,"group_gradients"=>group_report,"gradient_reconstruction"=>reconstruction,"last_batch_gradient_reconstruction"=>batch_reconstruction,"relations"=>relations,"numeric_checks"=>checks,"counterfactuals"=>counter)
        records[arm]=record;open(joinpath(folder,"audit.toml"),"w") do io;TOML.print(io,record;sorted=true);end
        println(arm," audit complete; cumulative counts=",counts);flush(stdout)
    end
    counts==Dict("forward"=>84,"gradient"=>60,"optimizer_steps"=>6) || error("unexpected diagnostic operation count")
    open(joinpath(output,"summary.toml"),"w") do io;TOML.print(io,Dict("counts"=>counts,"elapsed_seconds"=>time()-started,"arms"=>["old_two","new_six"],"training"=>0,"carla"=>0,"heldout"=>0,"checkpoint_saved"=>false);sorted=true);end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && gradient_main()
