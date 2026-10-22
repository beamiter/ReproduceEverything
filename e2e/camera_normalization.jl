"Fixed per-image/channel contrast normalization; native RGB only, no state."
function normalize_camera_contrast(image::AbstractArray{Float32})
    ndims(image) in (3,4) && size(image)[1:3]==(64,40,3) || throw(DimensionMismatch("native RGB64x40 required"))
    all(x->isfinite(x)&&0<=x<=1,image) || throw(ArgumentError("finite camera pixels in [0,1] required"))
    center=mean(image;dims=(1,2))
    scale=max.(sqrt.(mean(abs2.(image.-center);dims=(1,2))),.05f0)
    clamp.(.5f0.+.2f0.*(image.-center)./scale,0f0,1f0)
end

struct ContrastNormalizedPolicy{M<:VisualDrivingPolicy}
    model::M
end
policy_network_image(::VisualDrivingPolicy,image)=image
policy_network_image(::ContrastNormalizedPolicy,image)=normalize_camera_contrast(image)
function route_policy_control(model::ContrastNormalizedPolicy,obs::RouteObservation)
    # Validate the public boundary before applying the exact training transform.
    route_observation(obs.image,obs.speed,obs.command)
    route_policy_control(model.model,route_observation(policy_network_image(model,obs.image),obs.speed,obs.command))
end
