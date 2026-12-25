"""Fingerprint the ordered reference clips once per run. Moving the dataset is allowed."""
function training_manifest(paths)
    isempty(paths) && throw(ArgumentError("no training clips"))
    [(name=basename(p), sha256=bytes2hex(open(SHA.sha256, p))) for p in paths]
end

# Close before replacing the previous file. A failed serialization or rename
# leaves the previous checkpoint in place and mktemp cleans up the staging file.
function _atomic_serialize(path, data)
    mktemp(dirname(abspath(path))) do tmp, io
        serialize(io, data)
        close(io)
        Base.Filesystem.rename(tmp, path)
    end
end

function _check_run(iteration, batch, sampler, manifest, config)
    iteration isa Integer && iteration >= 0 || throw(ArgumentError("invalid iteration"))
    batch isa Integer || throw(ArgumentError("invalid batch size"))
    _tracker_count(config, batch)
    length(sampler.ends) == length(manifest) || throw(ArgumentError("sampler/manifest mismatch"))
    all(>(config.wm_steps), diff([0; sampler.ends])) ||
        throw(ArgumentError("clip shorter than model window"))
end

"""
    save_checkpoint(path, trainer, sampler; iteration, set, batch, manifest)

Atomically save a completed iteration, including optimizer state, normalizers,
replay, RNG and the pending return window. Pass training_manifest(paths) in
the same order used for sampler IDs. Recreate the simulator on resume.
"""
function save_checkpoint(path, trainer::Trainer, sampler::ReturnSampler;
                         iteration, set, batch, manifest, metrics=nothing)
    _check_run(iteration, batch, sampler, manifest, trainer.config)
    _atomic_serialize(path, (; format=:SuperVisualMimic_1, julia=VERSION, iteration,
                              set, batch, manifest, trainer, sampler, metrics))
end

"""
    load_checkpoint(path; set=nothing, batch=nothing, manifest=nothing, config=nothing, joint_residual=nothing)

Read a trusted Julia training checkpoint and check any supplied run settings.
Only load files from a trusted source using the same Julia and package versions.
"""
function load_checkpoint(path; set=nothing, batch=nothing, manifest=nothing, config=nothing, joint_residual=nothing)
    isfile(path) || throw(ArgumentError("missing checkpoint $path"))
    open(path) do io
        _read_checkpoint(io;set,batch,manifest,config,joint_residual)
    end
end

function _read_checkpoint(io;set=nothing,batch=nothing,manifest=nothing,config=nothing,
                          joint_residual=nothing)
    cp = deserialize(io)
    cp isa NamedTuple && get(cp, :format, nothing) == :SuperVisualMimic_1 ||
        throw(ArgumentError("expected a SuperVisualMimic training checkpoint"))
    cp.julia == VERSION || throw(ArgumentError("checkpoint requires Julia $(cp.julia)"))
    cp.trainer isa Trainer && cp.sampler isa ReturnSampler ||
        throw(ArgumentError("invalid training state"))
    _check_run(cp.iteration, cp.batch, cp.sampler, cp.manifest, cp.trainer.config)
    isnothing(set) || cp.set == set || throw(ArgumentError("dataset mismatch"))
    isnothing(batch) || cp.batch == batch || throw(ArgumentError("batch size mismatch"))
    isnothing(manifest) || cp.manifest == manifest ||
        throw(ArgumentError("training file order, names or contents changed"))
    isnothing(config) || cp.trainer.config == config ||
        throw(ArgumentError("training configuration mismatch"))
    isnothing(joint_residual) || joint_residual == (cp.trainer.world isa _ResidualWorld) ||
        throw(ArgumentError("world model type mismatch"))
    cp
end
