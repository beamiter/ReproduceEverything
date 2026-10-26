"""Training supervision only; both arms retain ReflectionDrivingPolicy inference."""
function supervised_branches(m::ReflectionDrivingPolicy,x,v,c)
    m.projected||error("both arms require the same projected inference")
    a=visual_actions(m.base,x,v,c)
    reflected=visual_actions(m.base,reverse(x;dims=1),v,mirror_navigation(c))
    a,vcat(-reflected[1:1,:],reflected[2:2,:])
end
weighted_action_mse(a,y)=mean(abs2,reshape(Float32[1,.2],2,1).*(a.-y))
function separate_branch_loss(m,x,v,y,c)
    a,b=supervised_branches(m,x,v,c)
    .5f0*(weighted_action_mse(a,y)+weighted_action_mse(b,y))
end
function supervision_loss(m,x,v,y,c,kind::Symbol)
    kind===:mean_only&&return reflection_loss(m,x,v,y,c)
    kind===:separate&&return separate_branch_loss(m,x,v,y,c)
    error("unknown frozen supervision arm")
end

function supervision_metrics(m,d)
    a,b=supervised_branches(m,d.images,d.speeds,d.commands)
    composed=(a.+b)./2f0
    actual=reflection_predict(m,d)
    maximum(abs.(actual.-composed))<=2e-6||error("inference composition changed")
    groups=Dict{String,Any}()
    for side in ("left","right","straight")
        ids=findall(r->r["side"]==side,d.rows);isempty(ids)&&continue
        ea=a[1,ids].-d.labels[1,ids];eb=b[1,ids].-d.labels[1,ids];ep=actual[1,ids].-d.labels[1,ids]
        groups[side]=Dict("samples"=>length(ids),"episodes"=>length(Set(d.rows[i]["episode"] for i in ids)),
            "mean_branch_steer_mae"=>Float64((mean(abs,ea)+mean(abs,eb))/2),"composed_steer_mae"=>Float64(mean(abs,ep)),
            "steer_cancellation_gain"=>Float64((mean(abs,ea)+mean(abs,eb))/2-mean(abs,ep)),
            "branch_disagreement_steer_mae"=>Float64(mean(abs,a[1,ids].-b[1,ids])))
    end
    meanloss=weighted_action_mse(actual,d.labels);branchloss=.5f0*(weighted_action_mse(a,d.labels)+weighted_action_mse(b,d.labels))
    penalty=.25f0*weighted_action_mse(a,b)
    abs(branchloss-meanloss-penalty)<=1e-7||error("branch loss decomposition violated")
    Dict("composed"=>history_metrics(actual,d),"original_branch"=>history_metrics(a,d),"corrected_mirror_branch"=>history_metrics(b,d),
         "cancellation"=>groups,"mean_loss"=>Float64(meanloss),"branch_loss"=>Float64(branchloss),"disagreement_penalty"=>Float64(penalty)),actual,a,b
end
