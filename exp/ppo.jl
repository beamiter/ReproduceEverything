### A Pluto.jl notebook ###
# v0.20.27

using Markdown
using InteractiveUtils

# ╔═╡ 1f754414-ac40-49d0-878b-8360fe2eb372
begin
    import Pkg
    Pkg.activate() # 括号内留空，默认就是激活当前的 Julia 主环境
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
    # 1. 定义 Actor-Critic 网络
    # ==========================================
    struct ActorCriticNet <: Lux.AbstractLuxContainerLayer{(:actor, :critic)}
        actor
        critic
    end
    
    function ActorCriticNet(state_dim::Int, num_actions::Int)
        # Actor 输出动作的 Logits
        actor = Chain(
            Dense(state_dim, 64, relu),
            Dense(64, 64, relu),
            Dense(64, num_actions)
        )
        # Critic 输出状态价值 V(s)
        critic = Chain(
            Dense(state_dim, 64, relu),
            Dense(64, 64, relu),
            Dense(64, 1)
        )
        return ActorCriticNet(actor, critic)
    end
    
    function (l::ActorCriticNet)(x::AbstractArray, ps, st::NamedTuple)
        logits, st_actor = l.actor(x, ps.actor, st.actor)
        values, st_critic = l.critic(x, ps.critic, st.critic)
    
        st_new = (actor = st_actor, critic = st_critic)
    
        return (logits=logits, values=values), st_new
    end
end

# ╔═╡ 3c75ce63-4a8b-4df3-8f1d-fdf3f8dd644f
begin
# ==========================================
# 2. PPO 损失函数 (XLA 兼容)
# ==========================================
function ppo_loss_fn(model, ps, st, train_data)
    # 解析传入的 Tuple 数据 (增加了 returns)
    states, actions_onehot, old_log_probs, advantages, returns, masks = train_data
    
    dim = size(states, 1)
    T = size(states, 2)
    B = size(states, 3) # Batch size (轨迹数)
    
    # 展平进行矩阵乘法
    states_flat = reshape(states, dim, T * B)
    out, st = model(states_flat, ps, st)
    
    # 恢复形状
    num_actions = size(out.logits, 1)
    logits = reshape(out.logits, num_actions, T, B)
    values = reshape(out.values, 1, T, B)
    
    # --- Actor 逻辑 ---
    max_logits = maximum(logits, dims=1)
    exp_logits = exp.(logits .- max_logits)
    log_probs_all = (logits .- max_logits) .- log.(sum(exp_logits, dims=1))
    
    new_log_probs = sum(log_probs_all .* actions_onehot, dims=1)
    @show size(actions_onehot), size(log_probs_all), size(new_log_probs)
    ratio = exp.(new_log_probs .- old_log_probs)
    
    eps_clip = 0.2f0
    surr1 = ratio .* advantages 
    surr2 = clamp.(ratio, 1.0f0 - eps_clip, 1.0f0 + eps_clip) .* advantages
    actor_loss = -min.(surr1, surr2)
    
    # --- Critic 逻辑 (MSE Loss) ---
    critic_loss = 0.5f0 .* (values .- returns) .^ 2
    
    # --- 熵奖励 (Entropy Bonus) 鼓励探索 ---
    probs_all = exp.(log_probs_all)
    entropy = -sum(probs_all .* log_probs_all, dims=1)
    
    # --- 组合总 Loss ---
    c1 = 0.5f0  # Critic 损失系数
    c2 = 0.01f0 # 熵奖励系数
    
    step_loss = actor_loss .+ c1 .* critic_loss .- c2 .* entropy
    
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
function sample_action_cpu(log_probs_cpu::AbstractVector{Float32})
    probs = exp.(log_probs_cpu)
    # 确保和为 1 避免浮点误差
    probs = probs ./ (sum(probs) + 1f-8) 
    cumsum_probs = cumsum(probs)
    r = rand(Float32)
    action = findfirst(x -> x >= r, cumsum_probs)
    return action === nothing ? length(probs) : action
end

# ╔═╡ 3b323c91-f49a-4f57-8ac0-149763a5e511
begin
# ==========================================
# 3. PPO 训练主循环 (包含 GAE 计算)
# ==========================================
function train_cartpole_ppo(;
    state_dim = 4, num_actions = 2, 
    B = 8, # 每次更新采样的轨迹数 (Batch Size)
    max_steps = 200, 
    train_epochs = 4, # PPO 通常会使用收集到的数据更新多次
    total_iterations = 500,
    gamma = 0.99f0,  # 折扣因子
    lambda = 0.95f0  # GAE 衰减因子
)
    rng = Random.default_rng()
    
    # 1. 初始化模型与优化器
    model = ActorCriticNet(state_dim, num_actions)
    ps, st = Lux.setup(rng, model)
    ps = ps |> exec_dev
    st = st |> exec_dev

    opt = Optimisers.Adam(3e-4)
    train_state = Lux.Training.TrainState(model, ps, st, opt)
    
    # 2. 编译前向推断
    compiled_forward = begin
        dummy_state = rand(Float32, state_dim, 1) |> exec_dev
        @compile model(dummy_state, train_state.parameters, Lux.testmode(train_state.states))
    end
    
    env = CartPoleEnv()
    
    @printf "[Info] Starting PPO Training on CartPole...\n"
    
    for iter in 1:total_iterations
        # --- 数据收集阶段 ---
        batch_states = zeros(Float32, state_dim, max_steps, B)
        batch_actions = ones(Int, 1, max_steps, B)
        batch_old_logprobs = zeros(Float32, 1, max_steps, B)
        batch_rewards = zeros(Float32, 1, max_steps, B)
        batch_values = zeros(Float32, 1, max_steps, B)
        batch_masks = zeros(Float32, 1, max_steps, B)
        
        ep_returns = zeros(Float32, B)
        
        for b in 1:B
            reset!(env)
            cur_state = Float32.(state(env))
            
            for t in 1:max_steps
                state_tensor = reshape(cur_state, state_dim, 1) |> exec_dev
                out_gpu, _ = compiled_forward(state_tensor, train_state.parameters, train_state.states)
                
                logits_cpu = vec(out_gpu.logits |> cdev)
                value_cpu = (out_gpu.values |> cdev)[1]
                
                log_probs = logits_cpu .- log(sum(exp.(logits_cpu)))
                action = sample_action_cpu(log_probs)
                
                act!(env, action)
                next_state = Float32.(state(env))
                r = Float32(reward(env))
                done = is_terminated(env)
                
                # 记录数据
                batch_states[:, t, b] .= cur_state
                batch_actions[1, t, b] = action
                batch_old_logprobs[1, t, b] = log_probs[action]
                batch_rewards[1, t, b] = r
                batch_values[1, t, b] = value_cpu
                batch_masks[1, t, b] = 1.0f0
                
                ep_returns[b] += r
                cur_state = next_state
                
                if done
                    break
                end
            end
        end
        
        # --- 计算 GAE (Generalized Advantage Estimation) ---
        batch_advantages = zeros(Float32, 1, max_steps, B)
        batch_returns = zeros(Float32, 1, max_steps, B)
        
        for b in 1:B
            gae = 0.0f0
            for t in max_steps:-1:1
                if batch_masks[1, t, b] == 0.0f0
                    continue
                end
                
                # 获取下一步的价值，如果是最后一步或下一步结束，则 next_val 为 0
                next_val = (t == max_steps || batch_masks[1, t+1, b] == 0.0f0) ? 0.0f0 : batch_values[1, t+1, b]
                
                # TD 误差
                delta = batch_rewards[1, t, b] + gamma * next_val - batch_values[1, t, b]
                # GAE 累加
                gae = delta + gamma * lambda * gae
                
                batch_advantages[1, t, b] = gae
                batch_returns[1, t, b] = gae + batch_values[1, t, b]
            end
        end
        
        # 优势标准化 (Standard PPO Trick，对整个有效 Batch 进行)
        valid_advs = batch_advantages[batch_masks .== 1.0f0]
        adv_mean = mean(valid_advs)
        adv_std = std(valid_advs; corrected=false)
        batch_advantages .= (batch_advantages .- adv_mean) ./ (adv_std .+ 1f-8)
        
        # 动作转换为 One-hot
        batch_actions_onehot = zeros(Float32, num_actions, max_steps, B)
        for b in 1:B, t in 1:max_steps
            if batch_masks[1, t, b] == 1.0f0
                act_idx = batch_actions[1, t, b]
                batch_actions_onehot[act_idx, t, b] = 1.0f0
            end
        end
        
        # --- 训练更新阶段 ---
        train_data = (
            batch_states, 
            batch_actions_onehot, 
            batch_old_logprobs, 
            batch_advantages, 
            batch_returns, # PPO 新增：用于训练 Critic
            batch_masks
        ) |> exec_dev
        
        loss_val = 0.0f0
        for epoch in 1:train_epochs
            (_, loss_tensor, _, train_state) = Lux.Training.single_train_step!(
                AutoEnzyme(), ppo_loss_fn, train_data, train_state; return_gradients=Val(false)
            )
            loss_val = loss_tensor |> cdev
        end
        
        if iter % 10 == 0
            @printf "Iter: %4d | Avg Return: %6.1f | Max Return: %6.1f | Loss: %.4f\n" iter mean(ep_returns) maximum(ep_returns) loss_val
        end
    end
    
    @printf "[Info] Training Finished!\n"
    return train_state
end
end

# ╔═╡ 65553f54-04d5-4ead-9ad6-ede1acc130cb
# 执行训练
final_state = train_cartpole_ppo()

# ╔═╡ Cell order:
# ╠═1f754414-ac40-49d0-878b-8360fe2eb372
# ╠═a1efbdb7-b7d4-42bc-b9c2-32febf2661d2
# ╠═b7115d2e-0170-45ed-a5e2-e4b82d845a2b
# ╠═9c55b115-7606-43dc-b322-df2638738bd5
# ╠═3c75ce63-4a8b-4df3-8f1d-fdf3f8dd644f
# ╠═c39e1c32-be28-4b8f-bdf7-975b318a9b07
# ╠═3b323c91-f49a-4f57-8ac0-149763a5e511
# ╠═65553f54-04d5-4ead-9ad6-ede1acc130cb
