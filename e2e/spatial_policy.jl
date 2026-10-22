# Fixed feature-space prior; no geometry, clock, teacher or recurrent state.
struct RoadFeatureGate{A}
    mask::A
end
Flux.@layer RoadFeatureGate trainable=()
function (gate::RoadFeatureGate)(features)
    size(features)[1:2]==(32,20) || throw(DimensionMismatch("feature gate expects native-camera first-conv shape"))
    features.*gate.mask
end

function spatial_gate_policy(model::VisualDrivingPolicy)
    model.image_size==(64,40) && length(model.encoder.layers)==5 || error("expected original native-RGB CNN")
    mask=ones(Float32,32,20,1,1);mask[:,1:6,:,:].=0
    encoder=Chain(deepcopy(model.encoder[1]),RoadFeatureGate(mask),(deepcopy(layer) for layer in model.encoder.layers[2:end])...)
    VisualDrivingPolicy(encoder,deepcopy(model.head),model.image_size)
end

"Complete used TRAIN trajectories only; selection annotations never enter inference."
function load_curve_data(paths)
    data=load_control_dataset(paths;target=:desired);indices=Int[];offset=0
    for path in paths
        meta=TOML.parsefile(joinpath(path,"dataset.toml"));rows=split.(readlines(joinpath(path,"frames.csv"))[2:end],",")
        for (i,row) in enumerate(rows)
            id=meta["scenario_ids"][parse(Int,row[8])]
            (startswith(id,"left_") || startswith(id,"right_")) && push!(indices,offset+i)
        end
        offset+=length(rows)
    end
    length(indices)==1306 || error("frozen curve corpus must contain 1306 native frames")
    (;images=data.images[:,:,:,indices],speeds=data.speeds[indices],labels=data.labels[:,indices],commands=data.commands[:,indices],
      split=:train,unique_samples=length(indices),source_samples=data.unique_samples,selection_indices=indices)
end
