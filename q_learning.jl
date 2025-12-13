### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ e95f714c-a24c-462a-a809-8304b381482c
md"""
基础概念：时序差分学习 (Temporal Difference Learning)
Q-Learning 和 SARSA 都属于 时序差分 (TD) 学习方法。

核心思想：Agent 不需要等到回合（Episode）结束才更新价值，而是利用“下一步的估计值”来更新“当前的估计值”。这就是所谓的 Bootstrapping（自举）。

通用更新公式：
NewEstimate ← OldEstimate + StepSize × [Target − OldEstimate]
"""

# ╔═╡ f2960cf3-95a4-4d01-b392-d15f943732ff
begin
	# 定义动作空间：上、下、左、右
	const ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
	const ACTION_NAMES = ["↑", "↓", "←", "→"]
	
	mutable struct SimpleGridWorld
	    pos::Tuple{Int, Int} # 当前位置 (行, 列)
	    size::Tuple{Int, Int}
	    goal::Tuple{Int, Int}
	    trap::Tuple{Int, Int}
	end
	
	# 初始化环境
	function SimpleGridWorld()
	    return SimpleGridWorld((1, 1), (4, 4), (4, 4), (2, 2))
	end
	
	# 重置环境
	function reset!(env::SimpleGridWorld)
	    env.pos = (1, 1)
	    return env.pos
	end
	
	# 环境交互核心逻辑：输入动作 -> 返回 (新状态, 奖励, 是否结束)
	function step!(env::SimpleGridWorld, action_idx::Int)
	    move = ACTIONS[action_idx]
	    # 计算新位置
	    new_pos = env.pos .+ move
	    
	    # 边界检查：如果出界，位置保持不变
	    rows, cols = env.size
	    new_r = clamp(new_pos[1], 1, rows)
	    new_c = clamp(new_pos[2], 1, cols)
	    env.pos = (new_r, new_c)
	    
	    # 判断奖励和结束条件
	    if env.pos == env.goal
	        return env.pos, 10.0, true  # 到达终点
	    elseif env.pos == env.trap
	        return env.pos, -10.0, true # 掉进陷阱
	    else
	        return env.pos, -0.1, false # 普通一步，给予微小惩罚以鼓励快速到达
	    end
	end
end

# ╔═╡ 9392ac42-4217-44e1-a84d-19556fdc8db4
begin
	mutable struct SARSAAgent
	    Q::Dict{Tuple{Int, Int}, Vector{Float64}}
	    α::Float64 # 学习率
	    γ::Float64 # 折扣因子
	    ϵ::Float64 # 探索率
	    n_actions::Int
	end
	
	function SARSAAgent(; α=0.1, γ=0.9, ϵ=0.1, n_actions=4)
	    return SARSAAgent(Dict{Tuple{Int, Int}, Vector{Float64}}(), α, γ, ϵ, n_actions)
	end
	
	function get_q_values!(agent::SARSAAgent, state)
	    if !haskey(agent.Q, state)
	        agent.Q[state] = zeros(agent.n_actions)
	    end
	    return agent.Q[state]
	end
	
	# 选择动作逻辑与 Q-Learning 完全一致
	function choose_action(agent::SARSAAgent, state)
	    q_vals = get_q_values!(agent, state)
	    if rand() < agent.ϵ
	        return rand(1:agent.n_actions)
	    else
	        return argmax(q_vals)
	    end
	end
	
	# --- 核心区别在这里 ---
	function update_sarsa!(agent::SARSAAgent, state, action, reward, next_state, next_action, done)
	    q_vals = get_q_values!(agent, state)
	    current_q = q_vals[action]
	    
	    target = 0.0
	    if done
	        target = reward
	    else
	        # SARSA: 直接使用 next_action 对应的 Q 值，而不是 maximum
	        next_q_vals = get_q_values!(agent, next_state)
	        target = reward + agent.γ * next_q_vals[next_action]
	    end
	    
	    # 更新公式
	    q_vals[action] += agent.α * (target - current_q)
	end
end

# ╔═╡ e128fb56-fd73-4034-98bb-b6a45c261d1c
md"""
Q-Learning：异策略 (Off-Policy) 控制
Q-Learning 是目前最著名的强化学习算法之一。它的核心特点是异策略（Off-Policy）。

2.1 数学公式
在代码 update! 函数中，核心更新逻辑对应以下公式：
Q(S,A)←Q(S,A)+α[R+γmax⁡a′Q(S′,a′)−Q(S,A)]

2.2 变量解释

S,A：当前状态和当前动作。

R：执行动作后获得的即时奖励（代码中的 reward）。

S′：下一个状态（代码中的 next_state）。

α：学习率（Learning Rate），决定了新信息覆盖旧信息的程度。

γ：折扣因子（Discount Factor），决定了对未来奖励的重视程度。

max a′ Q(S ′,a ′)：关键点。在计算目标值时，算法假设下一步会采取理论上最优的动作（即便实际上可能不会执行该动作）。

2.3 理论特性
Off-Policy：这意味着它学习的是最优策略（即总是选 Q 值最大的动作），而不管 Agent 当前实际在探索（Exploration）时采取了什么动作。
行为表现：在您的网格世界中，Q-Learning 倾向于寻找最短路径。由于它假设自己永远会选最优解，它可能会贴着陷阱（Trap）边缘走，因为它认为自己“不会失误掉下去”。
"""

# ╔═╡ 77acdf55-083d-4ae8-8b24-53a8fae09d52
begin
	struct QLearningAgent
	    Q::Dict{Tuple{Int, Int}, Vector{Float64}}
	    α::Float64 # 学习率 (Learning Rate)
	    γ::Float64 # 折扣因子 (Discount Factor)
	    ϵ::Float64 # 探索率 (Epsilon Greedy)
	    n_actions::Int
	end
	
	# 初始化 Agent
	function QLearningAgent(; α=0.1, γ=0.9, ϵ=0.1, n_actions=4)
	    return QLearningAgent(Dict{Tuple{Int, Int}, Vector{Float64}}(), α, γ, ϵ, n_actions)
	end
	
	# 获取状态的 Q 值表 (如果在表中不存在，则初始化为全 0)
	function get_q_values!(agent::QLearningAgent, state)
	    if !haskey(agent.Q, state)
	        agent.Q[state] = zeros(agent.n_actions)
	    end
	    return agent.Q[state]
	end
	
	# 选择动作 (ε-greedy 策略)
	function choose_action(agent::QLearningAgent, state)
	    q_vals = get_q_values!(agent, state)
	    
	    # 探索 (Exploration): 随机选择
	    if rand() < agent.ϵ
	        return rand(1:agent.n_actions)
	    end
	    
	    # 利用 (Exploitation): 选择 Q 值最大的动作
	    # argmax 在存在多个最大值时通常返回第一个，这里为了简单直接用
	    return argmax(q_vals)
	end
	
	# 核心：更新 Q 表
	function update!(agent::QLearningAgent, state, action, reward, next_state, done)
	    q_vals = get_q_values!(agent, state)
	    old_q = q_vals[action]
	    
	    # 计算 TD Target
	    if done
	        target = reward
	    else
	        # 获取下一个状态的最大 Q 值 (Max Q over all actions at next state)
	        next_q_vals = get_q_values!(agent, next_state)
	        target = reward + agent.γ * maximum(next_q_vals)
	    end
	    
	    # TD Error 更新
	    q_vals[action] += agent.α * (target - old_q)
	end
end

# ╔═╡ 7b012165-4bdc-416f-9d92-0021cb25f584
function train_sarsa!(agent, env, episodes)
    for ep in 1:episodes
        state = reset!(env)
        
        # SARSA 特性：进入循环前先选好第一个动作
        action = choose_action(agent, state)
        
        total_reward = 0.0
        
        while true
            # 1. 执行动作
            next_state, reward, done = step!(env, action)
            
            # 2. 立即选择下一个动作 (Next Action - A')
            #    注意：这里如果 done 了，next_action 其实无所谓，但在代码里还是会跑一下
            next_action = choose_action(agent, next_state)
            
            # 3. 使用 (S, A, R, S', A') 进行更新
            update_sarsa!(agent, state, action, reward, next_state, next_action, done)
            
            total_reward += reward
            
            # 4. 状态和动作迭代
            state = next_state
            action = next_action
            
            if done
                break
            end
        end
        
        if ep % 100 == 0
            println("Episode $ep: Total Reward = $total_reward")
        end
    end
end

# ╔═╡ a6d47bb3-65d5-4e4d-95e6-03c55343065e
function train!(agent, env, episodes)
    for ep in 1:episodes
        state = reset!(env)
        total_reward = 0.0
        
        while true
            # 1. 选择动作
            action = choose_action(agent, state)
            
            # 2. 执行动作，获取环境反馈
            next_state, reward, done = step!(env, action)
            
            # 3. 更新 Q 表
            update!(agent, state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
            if done
                break
            end
        end
        
        # 每 100 轮打印一次进度
        if ep % 100 == 0
            println("Episode $ep: Total Reward = $total_reward")
        end
    end
end

# ╔═╡ c7e34ab3-26fe-42d1-9298-49e9a7d03b24
begin
	# --- 主程序 ---
	
	# 1. 创建实例
	env = SimpleGridWorld()
	agent = QLearningAgent(α=0.1, γ=0.9, ϵ=0.1) # 10% 的概率随机探索
	
	# 2. 开始训练 
	println("开始训练...")
	train!(agent, env, 1000) # 训练 1000 轮足够收敛
	println("训练完成！")
	
	# 3. 可视化最终策略
	function print_policy(agent, env_size)
	    rows, cols = env_size
	    println("\n最终策略图解:")
	    println("T = 陷阱, G = 目标, ^v<> = 移动方向")
	    
	    for r in 1:rows
	        for c in 1:cols
	            state = (r, c)
	            if state == (4, 4)
	                print(" [ G ] ")
	            elseif state == (2, 2)
	                print(" [ T ] ")
	            else
	                # 获取该位置最好的动作
	                best_a = argmax(get_q_values!(agent, state))
	                print("  $(ACTION_NAMES[best_a])  ")
	            end
	        end
	        println() # 换行
	    end
	end
	
	print_policy(agent, env.size)
end

# ╔═╡ d31dc1cc-2aad-4bc2-a7df-3c7d47286d4e
begin
	# --- 运行 SARSA ---
	env0 = SimpleGridWorld()
	sarsa_agent = SARSAAgent(α=0.1, γ=0.9, ϵ=0.1) # 同样的参数
	
	println("开始 SARSA 训练...")
	train_sarsa!(sarsa_agent, env0, 1000)
	println("SARSA 训练完成！")
	
	# 打印策略
	println("\nSARSA 最终策略 (倾向于安全):")
	# 复用之前的 print_policy 函数，只需传入 sarsa_agent
	print_policy(sarsa_agent, env.size)
end

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.10.10"
manifest_format = "2.0"
project_hash = "da39a3ee5e6b4b0d3255bfef95601890afd80709"

[deps]
"""

# ╔═╡ Cell order:
# ╠═e95f714c-a24c-462a-a809-8304b381482c
# ╠═f2960cf3-95a4-4d01-b392-d15f943732ff
# ╠═9392ac42-4217-44e1-a84d-19556fdc8db4
# ╠═e128fb56-fd73-4034-98bb-b6a45c261d1c
# ╠═77acdf55-083d-4ae8-8b24-53a8fae09d52
# ╠═7b012165-4bdc-416f-9d92-0021cb25f584
# ╠═a6d47bb3-65d5-4e4d-95e6-03c55343065e
# ╠═c7e34ab3-26fe-42d1-9298-49e9a7d03b24
# ╠═d31dc1cc-2aad-4bc2-a7df-3c7d47286d4e
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
