### A Pluto.jl notebook ###
# v0.20.26

using Markdown
using InteractiveUtils

# ╔═╡ 1f754414-ac40-49d0-878b-8360fe2eb372
begin
    # 环境由调用方通过 `--project` 选择，导入文件不会再修改全局 Pkg 环境。
end

# ╔═╡ a1efbdb7-b7d4-42bc-b9c2-32febf2661d2
begin
# 导入必要的包
using Lux
using Optimisers
using Random
using Statistics
using NNlib
using Printf
using OneHotArrays
using Functors: fmap
using Reactant
using ReinforcementLearning
end

# ╔═╡ b7115d2e-0170-45ed-a5e2-e4b82d845a2b
begin
# 设置 Reactant XLA 后端
Reactant.set_default_backend("gpu")
cdev = cpu_device()
exec_dev = reactant_device(; force=true)
end

# ╔═╡ 9c55b115-7606-43dc-b322-df2638738bd5
begin
    # ==========================================
    # 1. 定义 Actor (策略) 网络
    # ==========================================
    struct ActorNet <: Lux.AbstractLuxContainerLayer{(:net,)}
        net
    end
    
    function ActorNet(state_dim::Int, num_actions::Int)
        # 简单的多层感知机输出动作的 Logits
        net = Chain(
            Dense(state_dim, 64, relu),
            Dense(64, 64, relu),
            Dense(64, num_actions)
        )
        return ActorNet(net)
    end
    
    function (l::ActorNet)(x::AbstractArray, ps, st::NamedTuple)
        y, st_net = l.net(x, ps.net, st.net)
    
        st_new = (net = st_net,)
    
        return y, st_new
    end
end

# ╔═╡ 3c75ce63-4a8b-4df3-8f1d-fdf3f8dd644f
begin
# ==========================================
# 2. GRPO 损失函数 (XLA 兼容)
# ==========================================
function grpo_loss_fn(model, ps, st, train_data)
    # 解析传入的 Tuple 数据
    states, actions_onehot, old_log_probs, advantages, masks = train_data
    
    # 动态获取维度：states 形状为 [state_dim, max_steps, G]
    dim = size(states, 1)
    T = size(states, 2)
    G = size(states, 3)
    
    # XLA 偏好二维矩阵乘法，将空间与批次维度展平
    states_flat = reshape(states, dim, T * G)
    logits_flat, st = model(states_flat, ps, st)
    
    # 恢复形状为 [num_actions, max_steps, G]
    num_actions = size(logits_flat, 1)
    logits = reshape(logits_flat, num_actions, T, G)
    
    # 手动计算 Log-Softmax 以保证数值稳定性
    log_probs_all = NNlib.logsoftmax(logits; dims=1)
    
    # 提取被选中动作的对数概率: [1, max_steps, G]
    new_log_probs = sum(log_probs_all .* actions_onehot, dims=1)
    
    # 计算策略比率 (Ratio)。先截断对数比率，避免 exp 溢出成 Inf。
    log_ratio = clamp.(new_log_probs .- old_log_probs, -20.0f0, 20.0f0)
    ratio = exp.(log_ratio)
    
    # PPO 裁剪代理目标 (Clipped Surrogate Objective)
    eps_clip = 0.2f0
    # advantages 形状为 [1, 1, G]，Julia 会自动 Broadcast 到 [1, T, G]
    surr1 = ratio .* advantages 
    surr2 = clamp.(ratio, 1.0f0 - eps_clip, 1.0f0 + eps_clip) .* advantages
    
    # GRPO KL 散度惩罚项近似 (用于约束策略更新幅度)
    beta = 0.04f0
    log_ref_ratio = clamp.(old_log_probs .- new_log_probs, -20.0f0, 20.0f0)
    kl_div = exp.(log_ref_ratio) .- log_ref_ratio .- 1.0f0
    
    # 计算每步的 Loss (加上掩码，忽略 Padding 的无效部分)
    step_loss = -min.(surr1, surr2) .+ beta .* kl_div
    
    # 仅对有效步骤求均值
    total_valid_steps = sum(masks) + 1f-8
    loss = sum(step_loss .* masks) / total_valid_steps
    
    return loss, st, (;)
end
end

# ╔═╡ c39e1c32-be28-4b8f-bdf7-975b318a9b07
# ==========================================
# 3. 环境采样与辅助函数 (CPU 执行)
# ==========================================
function sample_action_cpu(log_probs_cpu::AbstractVector{<:Real}, rng::AbstractRNG)
    probs = exp.(log_probs_cpu)
    # 确保和为 1 避免浮点误差
    probs = probs ./ (sum(probs) + 1f-8) 
    cumsum_probs = cumsum(probs)
    r = rand(rng, Float32)
    action = findfirst(x -> x >= r, cumsum_probs)
    return action === nothing ? length(probs) : action
end

# ╔═╡ 3b323c91-f49a-4f57-8ac0-149763a5e511
# ==========================================
# 4. GRPO 训练主循环
# ==========================================
function train_cartpole_grpo(;
    state_dim = 4, num_actions = 2, 
    G = 8, # Group Size (每次更新采样的轨迹数)
    max_steps = 200, # 最大步数截断
    train_epochs = 3, # 每次采样的训练轮数
    total_iterations = 500,
    seed = 1234,
)
    rng = MersenneTwister(seed)
    
    # 1. 初始化模型与优化器
    model = ActorNet(state_dim, num_actions)
    ps, st = Lux.setup(rng, model)
    ps = ps |> exec_dev
    st = st |> exec_dev

    opt = Optimisers.Adam(3e-4)
    train_state = Lux.Training.TrainState(model, ps, st, opt)
    
    # 2. XLA 编译前向推断 (用于 CPU 收集数据时快速获取概率)
    compiled_forward = begin
        dummy_state = rand(Float32, state_dim, 1) |> exec_dev
        @compile model(dummy_state, train_state.parameters, Lux.testmode(train_state.states))
    end
    
    env = CartPoleEnv()
    
    @printf "[Info] Starting GRPO Training on CartPole...\n"
    
    for iter in 1:total_iterations
        # --- 数据收集阶段 (Rollout) ---
        # 为 XLA 准备固定形状的数组 [Dim, max_steps, G]
        batch_states = zeros(Float32, state_dim, max_steps, G)
        batch_actions = ones(Int, 1, max_steps, G)
        batch_old_logprobs = zeros(Float32, 1, max_steps, G)
        batch_masks = zeros(Float32, 1, max_steps, G)
        group_returns = zeros(Float32, G)
        
        for g in 1:G
            reset!(env)
            cur_state = Float32.(state(env))
            ep_reward = 0.0f0
            
            for t in 1:max_steps
                # 前向推断获取 Logits
                state_tensor = reshape(cur_state, state_dim, 1) |> exec_dev
                logits_gpu, _ = compiled_forward(state_tensor, train_state.parameters, train_state.states)
                logits_cpu = vec(logits_gpu |> cdev)
                
                # 计算对数概率
                log_probs = NNlib.logsoftmax(logits_cpu)
                
                # 采样动作并与环境交互 (注意：RL.jl 动作索引通常从 1 开始)
                action = sample_action_cpu(log_probs, rng)
                act!(env, action)
                
                next_state = Float32.(state(env))
                r = Float32(reward(env))
                done = is_terminated(env)
                
                # 记录数据
                batch_states[:, t, g] .= cur_state
                batch_actions[1, t, g] = action
                batch_old_logprobs[1, t, g] = log_probs[action]
                batch_masks[1, t, g] = 1.0f0 # 标记为有效步骤
                
                ep_reward += r
                cur_state = next_state
                
                if done
                    break
                end
            end
            group_returns[g] = ep_reward
        end
        
        # --- 计算组相对优势 (GRPO 核心) ---
        # 在 G 条轨迹间计算回报的均值和标准差
        mean_return = mean(group_returns)
        std_return = std(group_returns; corrected=false)
        
        # 对每条轨迹进行标准化打分，作为组内 Advantage
        advantages = (group_returns .- mean_return) ./ (std_return .+ 1f-8)
        # 调整形状为 [1, 1, G]，以便在 Loss 函数中广播
        batch_advantages = reshape(Float32.(advantages), 1, 1, G)
        
        # 转换为 One-hot
        batch_actions_onehot = zeros(Float32, num_actions, max_steps, G)
        for g in 1:G, t in 1:max_steps
            if batch_masks[1, t, g] == 1.0f0
                act_idx = batch_actions[1, t, g]
                batch_actions_onehot[act_idx, t, g] = 1.0f0
            end
        end
        
        # --- 训练更新阶段 ---
        train_data = (
            batch_states, 
            batch_actions_onehot, 
            batch_old_logprobs, 
            batch_advantages, 
            batch_masks
        ) |> exec_dev
        
        loss_val = 0.0f0
        # 对收集到的一组数据进行多轮更新 (PPO/GRPO 惯例)
        for epoch in 1:train_epochs
            (_, loss_tensor, _, train_state) = Lux.Training.single_train_step!(
                AutoEnzyme(), grpo_loss_fn, train_data, train_state; return_gradients=Val(false)
            )
            loss_val = loss_tensor |> cdev
        end
        
        if iter % 10 == 0
            @printf "Iter: %4d | Avg Return: %6.1f | Max Return: %6.1f | Loss: %.4f\n" iter mean_return maximum(group_returns) loss_val
        end
    end
    
    @printf "[Info] Training Finished!\n"
    return train_state
end

# ╔═╡ 65553f54-04d5-4ead-9ad6-ede1acc130cb
# 执行训练
final_state = abspath(PROGRAM_FILE) == (@__FILE__) ? train_cartpole_grpo() : nothing

# ╔═╡ Cell order:
# ╠═1f754414-ac40-49d0-878b-8360fe2eb372
# ╠═a1efbdb7-b7d4-42bc-b9c2-32febf2661d2
# ╠═b7115d2e-0170-45ed-a5e2-e4b82d845a2b
# ╠═9c55b115-7606-43dc-b322-df2638738bd5
# ╠═3c75ce63-4a8b-4df3-8f1d-fdf3f8dd644f
# ╠═c39e1c32-be28-4b8f-bdf7-975b318a9b07
# ╠═3b323c91-f49a-4f57-8ac0-149763a5e511
# ╠═65553f54-04d5-4ead-9ad6-ede1acc130cb
