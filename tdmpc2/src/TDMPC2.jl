module TDMPC2

using LinearAlgebra, Random
import JSON3, SHA, ZipArchives, Serialization

include("assets.jl")
include("model.jl")
include("planning.jl")
include("random.jl")
include("simulation.jl")
include("episodes.jl")
include("learning.jl")
include("training.jl")
include("walking.jl")
include("scratch_walk.jl")

export ScratchWalk

export WalkController, walk_action!, walk_rollout, WalkPlanner, walk_mpc_rollout

export Learner, update!, evaluate_loss, SequenceReplay, record!, sample_batch
export Trainer, train_episode!, save_training, load_training, save_policy, load_policy

export Model, ControlTask, TASKS, load_model, encode, transition, predict_reward, qvalues, prior
export Planner, PlanConfig, plan!, World, reset!, step!, observe, pose, rollout

end
