# Each bin owns reset frames. The next frame is the policy's first target.
struct ResetBins
    ranges::Vector{UnitRange{Int}}
    clips::Vector{Int}
    first_bin::Vector{Int}
    width::Int
    quality::Vector{Float32}
    falls::Vector{Float32}
    probes::Vector{Float32}
end

function ResetBins(library, dt)
    width = max(1, round(Int, inv(dt)))
    ranges, clips, first_bin = UnitRange{Int}[], Int[], Int[]
    for (i, clip) in pairs(library.clips)
        push!(first_bin, length(ranges) + 1)
        last = size(clip, 2) - 1
        for start in 1:width:last
            push!(ranges, start:min(start + width - 1, last))
            push!(clips, i)
        end
    end
    n = length(clips)
    return ResetBins(ranges, clips, first_bin, width, ones(Float32, n),
        zeros(Float32, n), zeros(Float32, n))
end

bin(b, clip, frame) = b.first_bin[clip] + (frame - 1) ÷ b.width

function spread!(hist, b, clip, frame, lead)
    id = bin(b, clip, frame)
    b.clips[id] == clip && frame in b.ranges[id] || throw(ArgumentError("invalid bin"))
    hist[max(b.first_bin[clip], id - lead):id] .+= 1f0
end

function probabilities(b::ResetBins, probe_share)
    uniform = fill(inv(Float32(length(b.clips))), length(b.clips))
    normalize(x) = sum(x) > 0 ? x ./ sum(x) : uniform
    low = normalize(max.(0f0, 1f0 .- b.quality).^2)
    base = 0.2f0 .* uniform .+ 0.5f0 .* low .+ 0.3f0 .* normalize(b.falls)
    sum(b.probes) == 0 && return base
    return (1f0 - probe_share) .* base .+ probe_share .* normalize(b.probes)
end

function draw_start(rng, b, share)
    cdf = cumsum(probabilities(b, share))
    i = min(length(cdf), searchsortedfirst(cdf, rand(rng, Float32) * last(cdf)))
    frame = rand(rng, b.ranges[i])
    return (; clip=b.clips[i], frame, goal_frame=frame+1)
end

struct FootLabels
    feet::Vector{Int}
    clips::Vector{Matrix{Float32}}
end

function FootLabels(task, library, feet)
    task.skeleton === nothing && throw(ArgumentError("contact reward needs a skeleton"))
    length(feet) == 2 && length(unique(feet)) == 2 || throw(ArgumentError("expected both feet"))
    labels = map(library.clips) do clip
        n = size(clip, 2)
        z, speed = zeros(Float32, n, 2), zeros(Float32, n, 2)
        for columns in Iterators.partition(1:n, 512)
            body = SM.body_kinematics(task, clip[:, columns])
            z[columns, :] .= body.position[3, :, feet]
            speed[columns, :] .= dropdims(sum(abs2, body.linear_velocity[1:2, :, feet]; dims=1); dims=1)
        end
        floor = mapslices(v -> quantile(v, 0.05), z; dims=1)
        Float32.((z .< floor .+ 0.015f0) .& (speed .< 0.5f0^2))
    end
    return FootLabels(collect(feet), labels)
end

function (label::FootLabels)(clips, frames, advance)
    values = zeros(Float32, 1, length(clips), 2)
    for (i, clip) in pairs(clips)
        data = label.clips[clip]
        values[1, i, :] .= data[min(frames[i]+advance, size(data, 1)), :]
    end
    return (; feet=label.feet, labels=values)
end

# Reflection across the sagittal plane. Angular velocities and hinge axes
# transform as axial vectors, while positions and linear velocities are polar.
struct Mirror
    permutation::Vector{Int}
    signs::Vector{Float32}
    neutral::Vector{Float32}
    scale::Vector{Float32}
end

function Mirror(task, names)
    length(unique(names)) == length(names) == task.joints || throw(ArgumentError("invalid joint names"))
    partner(s) = replace(s, "left_" => "right_", "right_" => "left_")
    index = Dict(s => i for (i,s) in pairs(names))
    order = [get(index, partner(s), 0) for s in names]
    all(>(0), order) || throw(ArgumentError("joint has no mirror partner"))
    signs = Float32[occursin(r"roll|yaw", s) ? -1 : 1 for s in names]
    return Mirror(order, signs, task.neutral_position, task.action_scale)
end

function mirror!(batch, mirror, columns)
    n = length(mirror.signs)
    s, a = batch.states, batch.actions
    s[[2, 5, 7, 9+n, 11+n, 13+n], columns, :] .*= -1f0
    for start in (7, 13+n)
        s[start+1:start+n, columns, :] .= mirror.signs .* s[start .+ mirror.permutation, columns, :]
    end
    # Mirror physical targets, including asymmetric neutral angles and scales.
    targets = mirror.neutral .+ mirror.scale .* a[:, columns, :]
    a[:, columns, :] .= (mirror.signs .* targets[mirror.permutation, :, :] .- mirror.neutral) ./ mirror.scale
    return batch
end
