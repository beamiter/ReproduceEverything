module SuperVisualMimic

using LinearAlgebra, StaticArrays, JSON3, SHA, NNlib
using Statistics: mean
using Random, Libdl, Serialization
import ChainRulesCore: ignore_derivatives
import SpecialFunctions, NPZ, ZipArchives, Zygote

export GaitPolicy, gait_action!, fit_gait, load_gait, save_gait
export GaitLQRPolicy, SettledGait, fit_gait_lqr, RecoveryGait, LimitedGait
export StandingPolicy, standing_action, fit_standing
export save_checkpoint, load_checkpoint, training_manifest
export diagnose!, compare_policies!
export terrain_features, ReturnSampler, sample_start, record_return!, record_step!
export DepthNoise, noisy_depth, training_task, TrainingConfig, Trainer, train_iteration!, vision_policy, gae_returns
export policy_features, TerrainProbe, probe_features, init_actor, mixed_action
export DepthCamera, render_depth, load_policy, policy_action,
       Commander, Crossings, steer!, update!, commands_of, route_command!,
       Simulator, reset!, sim_state, apply!, proprioception, depth, Player,
       load_tables, play!, step!, verify, load_clip

include("policy.jl")
include("depth.jl")
include("commander.jl")
include("simulator.jl")
include("player.jl")
include("standing.jl")
include("gait.jl")
include("gait_fit.jl")
include("gait_stop.jl")
include("heading.jl")
include("recovery.jl")
include("limited_gait.jl")
include("balance_player.jl")
include("diagnostics.jl")
include("clips.jl")
include("probe.jl")
include("actor.jl")
include("noise.jl")
# Shared differentiable state integration and kinematics, with no simulator backend.
include("../../motion/src/supermimic/gencoord.jl")
include("skeleton.jl")
include("optimizer.jl")
include("residual.jl")
include("learning.jl")
include("sampling.jl")
include("training.jl")
include("checkpoint.jl")

end
