"""Load and run an evaluated actor entirely in Julia, including its input transforms."""
module LuxMotionPolicy

using JSON3, LinearAlgebra, SHA, Statistics
import Lux
import Reactant

# Compute Dense in Float32 with rounded operands. The deployment evaluators
# keep the fp32 accumulator, unlike autocast training.
rounded(x) = Float32.(Reactant.BFloat16.(x))
function rounded(x::Reactant.TracedRArray{Float32,N}) where N
    bf = Reactant.Ops.convert(Reactant.TracedRArray{Reactant.BFloat16,N}, x)
    # Keep the downcast even when a compiler can fuse the adjacent conversions.
    return Reactant.Ops.convert(Reactant.TracedRArray{Float32,N},
                                only(Reactant.Ops.optimization_barrier(bf)))
end
function dense(p, h, mixed)
    layer = Lux.Dense(size(p.w, 2) => size(p.w, 1); use_bias=false)
    x = mixed ? rounded(h) : h
    y, _ = Lux.apply(layer, x, (; weight=p.w), (;))
    return y .+ p.b
end

function normalize(p, x, eps)
    if hasproperty(p, :ln_g)
        v = x .- mean(x, dims=1)
        return (v ./ sqrt.(mean(v .* v, dims=1) .+ eps)) .* p.ln_g .+ p.ln_b
    elseif hasproperty(p, :rms_g)
        return x ./ sqrt.(mean(x .* x, dims=1) .+ eps) .* p.rms_g
    elseif hasproperty(p, :g)
        mu = mean(x, dims=1)
        var = max.(0f0, mean(x .* x, dims=1) .- mu .* mu)
        return (x .- mu) ./ sqrt.(var .+ eps) .* p.g .+ p.beta
    end
    return x
end

elu(x) = ifelse(x > 0f0, x, expm1(min(0f0, x)))
silu(x) = x * Lux.NNlib.sigmoid(x)

function network(layers, h, act, eps, mixed)
    for p in Base.front(layers)
        h = act.(normalize(p, dense(p, h, mixed), eps))
    end
    return dense(last(layers), h, mixed)
end

velocity(p, obs) = network(p.policy, obs, elu, 1f-6, true)

function tracking(p, obs, goal)
    h = (obs .- p.obs_mean) ./ sqrt.(p.obs_var .+ 1f-4)
    g = (goal .- p.goal_mean) ./ sqrt.(p.goal_var .+ 1f-4)
    z = tanh.(network(p.enc, g, elu, 1f-5, true))
    a = network(p.dec, vcat(z, reshape(h, :, size(h, 3))), elu, 1f-5, true)
    return a .+ (goal[16:44, :] .- p.rest) ./ p.scale
end

function nabla(p, obs, goal)
    # Actor output in the released tracking policy's residual-action space.
    if hasproperty(p, :input_mean)
        x = clamp.((vcat(obs, goal) .- p.input_mean) ./ p.input_std, -10f0, 10f0)
        obs = x[1:size(obs, 1), :]
        goal = x[size(obs, 1)+1:end, :]
    end
    d = size(first(p.enc).w, 2)
    z = tanh.(network(p.enc, goal[1:d, :], silu, 1f-5, false))
    v = d == size(goal, 1) ? vcat(z, obs) : vcat(z, obs, goal[d+1:end, :])
    return network(p.dec, v, silu, 1f-5, false)
end

function read_arrays(dir, meta)
    path = joinpath(dir, "arrays.bin")
    bytes2hex(open(sha256, path)) == meta.arrays_sha256 || error("policy checksum failed")
    out = Dict{String,Array{Float32}}()
    open(path, "r") do io
        for row in meta.arrays
            dims = Tuple(reverse(Int.(row.dims)))
            all(>(0), dims) && prod(big.(dims)) * 4 <= filesize(path) - position(io) ||
                error("invalid size for $(row.name)")
            haskey(out, row.name) && error("duplicate array $(row.name)")
            data = read!(io, Array{Float32}(undef, dims))
            all(isfinite, data) || error("nonfinite $(row.name)")
            out[row.name] = data
        end
        eof(io) || error("trailing bytes in policy")
    end
    return out
end

function load_policy(dir)
    meta = JSON3.read(read(joinpath(dir, "policy.json"), String))
    data = read_arrays(dir, meta)
    mixed = meta.method != "nablamimic"
    function layers(name)
        return ntuple(meta[Symbol(name)]) do i
            base = string(name, ".", i - 1, ".")
            w, b = data[base * "w"], data[base * "b"]
            size(w, 1) == length(b) || error("invalid Dense dimensions")
            kw = (; (Symbol(k)=>data[base*k] for k in ("ln_g", "ln_b", "rms_g", "g", "beta")
                     if haskey(data, base*k))...)
            (; w=mixed ? rounded(w) : w, b, kw...)
        end
    end
    if meta.method in ("xsoma", "xsoma2")
        f = velocity
        p = (; policy=layers("policy"))
        inputs = (data["obs"],)
    else
        inputs = (data["obs"], data["goal"])
        p = (; enc=layers("enc"), dec=layers("dec"))
        if !mixed
            f = nabla
            if meta.normalize
                p = (; p..., input_mean=data["input_mean"],
                     input_std=sqrt.(data["input_var"] .+ Float32(meta.eps)))
            end
        else
            f = tracking
            meta.offset == 15 && length(data["rest"]) == length(data["scale"]) == 29 ||
                error("expected G1 residual policy")
            p = (; p..., obs_mean=data["obs_norm.mean"], obs_var=data["obs_norm.var"],
                 goal_mean=data["goal_norm.mean"], goal_var=data["goal_norm.var"],
                 rest=data["rest"], scale=data["scale"])
        end
    end
    return (; f, p, inputs, expected=data["expected"], meta)
end

"""Compile one fixed-size batch. Change parameters or sensor values without recompiling."""
function compile_policy(policy)
    args = map(Reactant.to_rarray, (policy.p, policy.inputs...))
    executable = Reactant.with_config(; dot_general_precision=Reactant.PrecisionConfig.HIGHEST) do
        Reactant.compile(policy.f, args; sync=true)
    end
    return executable, args
end

function check_policy(dir; single=false)
    policy = load_policy(dir)
    if single
        # Keep the features by history by batch layout. Use the first
        # prerecorded example and its matching upstream action.
        inputs = map(x -> copy(selectdim(x, ndims(x), 1:1)), policy.inputs)
        policy = (; policy..., inputs, expected=policy.expected[:, 1:1])
    end
    model, args = compile_policy(policy)
    expected = policy.expected
    action = model(args...)
    platform = lowercase(Reactant.XLA.platform_name(Reactant.XLA.client(action)))
    platform in ("cuda", "gpu") || error("expected the CUDA backend, found $platform")
    device = Reactant.XLA.device_kind(Reactant.XLA.device(action))
    result = Array(action)
    size(result) == size(expected) || error("wrong action shape")
    delta = result .- expected
    rel = norm(delta) / max(norm(expected), eps(Float32))
    worst = maximum(abs, delta) / max(1f0, maximum(abs, expected))
    println(policy.meta.method, " relative L2 ", rel, ", relative max ", worst)
    rel < 0.005 && worst < 0.01 || error("policy differs from release")
    # Same Julia function, same prerecorded batch, inputs already resident on
    # the corresponding device. Count a call only after execution completes.
    baseline = policy.f(policy.p, policy.inputs...)
    baseline_rel = norm(baseline .- expected) / max(norm(expected), eps(Float32))
    baseline_rel < 0.005 || error("CPU policy differs from release")
    for _ in 1:2
        policy.f(policy.p, policy.inputs...)
    end
    cpu_ms = [(@elapsed policy.f(policy.p, policy.inputs...)) * 1000 for _ in 1:15]
    for _ in 1:5
        model(args...)
    end
    times = [(@elapsed model(args...)) * 1000 for _ in 1:100]
    stats = (; method=policy.meta.method, checkpoint_sha256=policy.meta.checkpoint_sha256,
             arrays_sha256=policy.meta.arrays_sha256, policy_sha256=bytes2hex(open(sha256, joinpath(dir, "policy.json"))),
             source_sha256=bytes2hex(open(sha256, @__FILE__)),
             batch=size(expected, 2), backend="gpu", platform, device, reference_backend=policy.meta.reference_backend,
             relative_l2=rel, relative_max=worst, max_abs=maximum(abs, delta), median_ms=median(times),
             p10_ms=quantile(times, 0.1), p90_ms=quantile(times, 0.9), calls=length(times),
             cpu_relative_l2=baseline_rel, cpu_median_ms=median(cpu_ms), cpu_calls=length(cpu_ms),
             blas_threads=BLAS.get_num_threads(), julia_threads=Threads.nthreads(),
             cpu_to_gpu_ratio=median(cpu_ms)/median(times),
             julia=string(VERSION), lux=string(pkgversion(Lux)), reactant=string(pkgversion(Reactant)))
    write(joinpath(dir, single ? "single.json" : "inference.json"), JSON3.write(stats) * "\n")
    println(JSON3.write(stats))
    flush(stdout)
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    single = !isempty(ARGS) && first(ARGS) == "--single"
    dirs = single ? ARGS[2:end] : ARGS
    isempty(dirs) && error("usage: julia --project=benchmarks xla/policy.jl [--single] POLICY_DIR ...")
    LuxMotionPolicy.Reactant.set_default_backend("gpu")
    foreach(d -> LuxMotionPolicy.check_policy(d; single), dirs)
end
