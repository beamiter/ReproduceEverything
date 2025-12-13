### A Pluto.jl notebook ###
# v0.20.21

using Markdown
using InteractiveUtils

# ╔═╡ 1968ebba-d69b-11f0-954d-bf1e169ec4bc
begin
	using Flux
	using Statistics
	using DataStructures: CircularBuffer # 用于经验回放池
	using Random
	import Optimisers
end

# ╔═╡ 7b9771f1-f691-4a21-94c1-8ea99b6362f7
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

# ╔═╡ 6d4faac8-08da-4518-bbb5-c065ce4e1f44
begin
	# 辅助函数：将坐标转换为 1 到 16 的整数索引
	function state_to_idx(pos, env_size)
	    rows, cols = env_size
	    # 列优先索引 (Julia 默认) 或 行优先均可，这里用行优先直观些：(r-1)*cols + c
	    return (pos[1] - 1) * cols + pos[2]
	end
	
	# 辅助函数：将坐标转换为 One-Hot 向量 (Float32 用于 Flux)
	function state_to_vector(pos, env_size)
	    idx = state_to_idx(pos, env_size)
	    total_states = env_size[1] * env_size[2]
	    # Flux 的 onehotbatch 需要 batch 维度，这里我们造一个 batch_size=1
	    return Float32.(Flux.onehotbatch([idx], 1:total_states))
	end
end

# ╔═╡ cef0bab2-0270-4ffc-8bcf-50000cd0fc02
Float32.(Flux.onehotbatch([2], 1:16))

# ╔═╡ 0cd057ec-bc88-4795-a931-c0901f2db3b5
# sumtree_struct
begin
    mutable struct SumTree
        capacity::Int
        tree::Vector{Float32}  # 使用 Float32 配合 Flux
        data::Vector{Any}      # 存储实际经验
        write_ptr::Int         # 写入位置指针
        count::Int             # 当前数据量

        function SumTree(capacity::Int)
            # 树的大小通常为 2*capacity - 1，为了方便索引映射，我们开 2*capacity
            tree = zeros(Float32, 2 * capacity)
            data = Vector{Any}(undef, capacity)
            new(capacity, tree, data, 1, 0)
        end
    end

    # 向上传播更新
    function propagate!(st::SumTree, idx::Int, change::Float32)
        parent = idx ÷ 2
        while parent > 0
            st.tree[parent] += change
            parent = parent ÷ 2
        end
    end

    # 更新特定节点的优先级
    function update!(st::SumTree, idx::Int, priority::Float32)
        change = priority - st.tree[idx]
        st.tree[idx] = priority
        propagate!(st, idx, change)
    end

    # 添加新数据
    function add!(st::SumTree, experience, priority::Float32)
        # 计算叶子节点在 tree 数组中的索引
        # 假设树的叶子节点从 capacity 开始 (对于满二叉树的简化映射)
        tree_idx = st.write_ptr + st.capacity - 1
        
        st.data[st.write_ptr] = experience
        update!(st, tree_idx, priority)
        
        st.write_ptr += 1
        if st.write_ptr > st.capacity
            st.write_ptr = 1
        end
        st.count = min(st.count + 1, st.capacity)
    end

    # 根据数值 v 检索叶子节点
    function get_leaf(st::SumTree, v::Float32)
        parent_idx = 1
        
        while true
            left_child = 2 * parent_idx
            right_child = left_child + 1
            
            # 如果左子节点超出数组范围，说明已经到了叶子层（或者超出树底）
            if left_child >= length(st.tree)
                break
            end
            
            if v <= st.tree[left_child]
                parent_idx = left_child
            else
                v -= st.tree[left_child]
                parent_idx = right_child
            end
        end
        
        # 最后的 parent_idx 应该是叶子节点索引
        # 做一下边界防护
        leaf_idx = clamp(parent_idx, st.capacity, st.capacity + st.count - 1)
        
        data_idx = leaf_idx - st.capacity + 1
        return leaf_idx, st.tree[leaf_idx], st.data[data_idx]
    end

    total_priority(st::SumTree) = st.tree[1]
end

# ╔═╡ d572c446-d17a-47f0-abf5-4a5557f26027
begin
    mutable struct PrioritizedReplayBuffer
        tree::SumTree
        α::Float32  # 0~1, 多少程度依赖优先级
        β::Float32  # 0~1, 多少程度修正偏差 (训练初期小，后期趋向1)
        β_increment::Float32
        ϵ::Float32  # 防止优先级为0
		max_priority::Float32
        
        function PrioritizedReplayBuffer(capacity::Int; alpha=0.6f0, beta=0.4f0, total_steps=10000)
            st = SumTree(capacity)
            # beta 随着训练步数线性增长到 1.0
            beta_inc = (1.0f0 - beta) / total_steps
            new(st, alpha, beta, beta_inc, 0.01f0, 1.0f0)
        end
    end

    # 存经验：新经验默认给最大优先级，保证至少被采样一次
	function remember!(buffer::PrioritizedReplayBuffer, experience)
	    # 直接使用记录的最大优先级
	    add!(buffer.tree, experience, buffer.max_priority)
	end
	
    # 采样
    function sample(buffer::PrioritizedReplayBuffer, batch_size::Int)
        batch = []
        idxs = Int[]
        priorities = Float32[]
        
        # 将总优先级分段进行分层采样 (Stratified Sampling)
        segment = total_priority(buffer.tree) / batch_size
        
        for i in 1:batch_size
            a = segment * (i - 1)
            b = segment * i
            v = rand() * (b - a) + a
            (idx, p, data) = get_leaf(buffer.tree, Float32(v))
            
            push!(batch, data)
            push!(idxs, idx)
            push!(priorities, p)
        end
        
        # 计算重要性采样权重 (IS Weights)
        # w = (N * P)^(-β)
        prob = priorities ./ total_priority(buffer.tree)
        is_weights = (buffer.tree.count .* prob) .^ (-buffer.β)
        is_weights ./= maximum(is_weights) # 归一化，保持稳定性
        
        # 增加 beta
        buffer.β = min(1.0f0, buffer.β + buffer.β_increment)
        
        return batch, idxs, Float32.(is_weights)
    end

    # 更新优先级
	function update_priorities!(buffer::PrioritizedReplayBuffer, idxs::Vector{Int}, td_errors::Vector{Float32})
	    for (i, idx) in enumerate(idxs)
	        p = (abs(td_errors[i]) + buffer.ϵ) ^ buffer.α
	        update!(buffer.tree, idx, p)
	        
	        # 时刻更新 max_priority
	        if p > buffer.max_priority
	            buffer.max_priority = p
	        end
	    end
	end
end

# ╔═╡ d63557de-2b18-4ff7-a8d3-fad22f055512
begin
	
	# 1. 定义 Dueling 网络结构
	struct DuelingNetwork
	    feature_layer::Chain    # 提取公共特征
	    value_stream::Chain     # 计算状态价值 V(s)
	    advantage_stream::Chain # 计算动作优势 A(s, a)
	end
	
	# 2. 让 Flux 能够识别它的参数 (这一步很关键，否则 gradient 无法传递)
	Flux.@layer DuelingNetwork
	
	# 3. 构造函数
	function build_dueling_model(input_dim::Int, output_dim::Int)
	    feat = Chain(
	        Dense(input_dim, 128, relu),
	        Dense(128, 128, relu)
	    )
	    
	    # Value 流: 输出维度固定为 1
	    val = Chain(
	        Dense(128, 64, relu),
	        Dense(64, 1) 
	    )
	    
	    # Advantage 流: 输出维度为 动作数量 (output_dim)
	    adv = Chain(
	        Dense(128, 64, relu),
	        Dense(64, output_dim)
	    )
	    
	    return DuelingNetwork(feat, val, adv)
	end
	
	# 4. 定义前向传播 (Forward Pass)
	# 这是 Dueling 的核心公式：Q = V + (A - mean(A))
	function (m::DuelingNetwork)(state)
	    x = m.feature_layer(state)
	    
	    val = m.value_stream(x)      # 维度: (1, batch_size)
	    adv = m.advantage_stream(x)  # 维度: (action_dim, batch_size)
	    
	    # 广播机制会自动处理维度匹配
	    # adv .- mean(adv, dims=1) 让优势函数的均值为0
	    return val .+ (adv .- mean(adv, dims=1)) 
	end
end

# ╔═╡ 328093f0-94e1-4602-9d66-e97f4e36622f
begin
	mutable struct DQNAgent
	    q_network::DuelingNetwork
	    target_network::DuelingNetwork
	    replay_buffer::PrioritizedReplayBuffer
	    
	    opt_state::Any  
	    
	    batch_size::Int
	    γ::Float32
	    ϵ::Float32
	    min_ϵ::Float32
	    ϵ_decay::Float32
	    update_freq::Int
	    step_counter::Int
	end
	
	function DQNAgent(env_size, n_actions; buffer_size=1000)
	    input_dim = env_size[1] * env_size[2]
	    
	    q_net = build_dueling_model(input_dim, n_actions)
	    target_net = build_dueling_model(input_dim, n_actions)
	    
	    opt_rule = Optimisers.Adam(0.001)
	    opt_state = Flux.setup(opt_rule, q_net)
	    
	    return DQNAgent(
	        q_net, target_net, 
	        PrioritizedReplayBuffer(buffer_size), 
	        opt_state, # 存入状态
	        32,     # Batch Size
	        0.99f0, # Gamma
	        1.0f0,  # 初始 Epsilon
	        0.1f0,  # Min Epsilon
	        0.995f0,# Decay
	        100,    # Update Freq
	        0       # Counter
	    )
	end
end

# ╔═╡ d449f7b5-ee35-4e54-a949-a0e18f2b83be
begin
	# 将 source 网络的参数复制给 target 网络
	function sync_target_model!(agent::DQNAgent)
	    Flux.loadmodel!(agent.target_network, agent.q_network)
	    # println("Target Network 已更新")
	end
	
	# 存入经验
	function remember!(agent::DQNAgent, state, action, reward, next_state, done)
	    # 注意：这里存进 buffer 的只是原始数据，不做 Tensor 转换，节省显存
	    experience = (
	        Float32.(state),      # State
	        Int(action),          # Action
	        Float32(reward),      # Reward
	        Float32.(next_state), # Next State
	        Float32(done)         # Done
	    )
	    # 2. 调用 PER Buffer 的存储逻辑
	    remember!(agent.replay_buffer, experience)
	end
	
	# 选择动作 (Epsilon-Greedy)
	function choose_action(agent::DQNAgent, state_vec)
	    if rand() < agent.ϵ
	        return rand(1:4) # 假设4个动作
	    else
	        # 神经网络预测
	        q_values = agent.q_network(state_vec)
	        # argmax 获取索引
	        return argmax(vec(q_values)) 
	    end
	end
end

# ╔═╡ cd8c7c6e-2835-42a8-b4e5-a48fdad85365
function train_step!(agent::DQNAgent)
    if agent.replay_buffer.tree.count < agent.batch_size
        return
    end
    
    # 1. PER 采样：获取数据、树索引、IS权重
    batch, tree_idxs, is_weights = sample(agent.replay_buffer, agent.batch_size)
    
    # 数据整理 (同之前)
    states = hcat([b[1] for b in batch]...)
    actions = [b[2] for b in batch]
    rewards = Float32.([b[3] for b in batch])
    next_states = hcat([b[4] for b in batch]...)
    dones = Float32.([b[5] for b in batch])
    
    # 用于在梯度计算外存储 TD Error
    local td_errors_cpu
    
    # 2. 计算梯度
    val, grads = Flux.withgradient(agent.q_network) do m
        # --- Double DQN Logic ---
        # 2.1 主网络选动作
        next_q_online = m(next_states) # 使用当前梯度追踪中的 m
        # 这里需要 detach 掉 next_states 的计算图吗？Flux 通常不需要，只要不反向传播到 target 即可
        next_best_actions = [argmax(col) for col in eachcol(next_q_online)]
        
        # 2.2 目标网络算分 (无梯度)
        next_q_target = agent.target_network(next_states)
        next_indices = [CartesianIndex(next_best_actions[i], i) for i in 1:length(next_best_actions)]
        double_q_next = next_q_target[next_indices]
        
        # 2.3 计算 Target
        targets = rewards' .+ agent.γ .* (1 .- dones') .* double_q_next'
        
        # --- Current Q Calculation ---
        q_pred_all = m(states)
        q_indices = [CartesianIndex(actions[i], i) for i in 1:length(actions)]
        q_picked = q_pred_all[q_indices]
        
        # --- Loss Calculation with PER ---
        # 计算 TD Error: δ = Target - Q
        # 注意: targets 是行向量 (1, batch), q_picked 也是 (1, batch) 或 (batch,)
        # 确保维度匹配
        td_error = vec(targets) .- vec(q_picked)
        
        # *关键*: 使用 Zygote.ignore 将 td_error 导出，避免影响梯度图，
        # 同时也为了后续更新 Buffer 优先级
        Flux.Zygote.ignore() do
            td_errors_cpu = Vector(td_error) # 拷贝到 CPU 用于更新树
        end
        
        # 加权 MSE Loss: sum(w * (y - Q)^2)
        # mean 也可以，只要 scale 对即可
        elementwise_loss = td_error .^ 2
        weighted_loss = mean(vec(is_weights) .* elementwise_loss)
        
        return weighted_loss
    end
    
    # 3. 更新网络
    Flux.update!(agent.opt_state, agent.q_network, grads[1])
    
    # 4. 更新 Buffer 优先级
    # 这是 PER 闭环的关键一步
    update_priorities!(agent.replay_buffer, tree_idxs, td_errors_cpu)
    
    # 5. 其他常规更新 (Target 同步等)
    agent.step_counter += 1
    if agent.step_counter % agent.update_freq == 0
        sync_target_model!(agent)
    end
end

# ╔═╡ 61b6066b-996a-4658-91bf-89b9ffb89786
function train_dqn!(agent, env, episodes)
    # 初始先同步一次
    sync_target_model!(agent)
    
    for ep in 1:episodes
        raw_state = reset!(env)
        state_vec = state_to_vector(raw_state, env.size) # 预处理
        total_reward = 0.0
        
        while true
            # 1. 选动作
            action = choose_action(agent, state_vec)
            
            # 2. 执行
            raw_next_state, reward, done = step!(env, action)
            next_state_vec = state_to_vector(raw_next_state, env.size) # 预处理
            
            # 3. 存入经验 (注意存的是向量化的状态)
            remember!(agent, vec(state_vec), action, reward, vec(next_state_vec), done)
            
            # 4. 训练一步
            train_step!(agent)
            
            state_vec = next_state_vec
            total_reward += reward
            
            if done
                break
            end
        end
        
        if ep % 50 == 0
            println("Episode $ep: Total Reward = $total_reward, Epsilon = $(round(agent.ϵ, digits=3))")
        end
    end
end

# ╔═╡ 5b6d64d2-34d2-4cee-8cb0-19b86617d216
begin
	# 1. 环境准备
	env = SimpleGridWorld()
	
	# 2. Agent 准备
	# env.size 是 (4, 4)，n_actions 是 4
	agent = DQNAgent(env.size, 4)
	
	# 3. 训练
	println("开始 DQN 训练...")
	# 训练 500 轮，对于这个简单环境，DQN 可能比 Q-Learning 慢收敛，
	# 因为它需要先填满 buffer，还要从随机权重开始学
	train_dqn!(agent, env, 500) 
	println("DQN 训练完成！")
	
	# 4. 可视化策略
	# 我们稍微修改一下之前的 print_policy，因为它现在要调网络
	function print_dqn_policy(agent, env_size)
	    rows, cols = env_size
	    println("\nDQN 最终策略:")
	    
	    for r in 1:rows
	        for c in 1:cols
	            if (r, c) == (4, 4)
	                print(" [ G ] ")
	            elseif (r, c) == (2, 2)
	                print(" [ T ] ")
	            else
	                vec_s = state_to_vector((r,c), env_size)
	                q_vals = agent.q_network(vec_s)
	                best_a = argmax(vec(q_vals))
	                print("  $(ACTION_NAMES[best_a])  ")
	            end
	        end
	        println()
	    end
	end
	
	print_dqn_policy(agent, env.size)
end

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
DataStructures = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
Flux = "587475ba-b771-5e3f-ad9e-33799f191a9c"
Optimisers = "3bd65402-5787-11e9-1adc-39752487f4e2"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[compat]
DataStructures = "~0.19.3"
Flux = "~0.16.5"
Optimisers = "~0.4.6"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.10.10"
manifest_format = "2.0"
project_hash = "5bbf5469027af827ec4d3b01384aed19370bf282"

[[deps.AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "d92ad398961a3ed262d8bf04a1a2b8340f915fef"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.5.0"
weakdeps = ["ChainRulesCore", "Test"]

    [deps.AbstractFFTs.extensions]
    AbstractFFTsChainRulesCoreExt = "ChainRulesCore"
    AbstractFFTsTestExt = "Test"

[[deps.Accessors]]
deps = ["CompositionsBase", "ConstructionBase", "Dates", "InverseFunctions", "MacroTools"]
git-tree-sha1 = "856ecd7cebb68e5fc87abecd2326ad59f0f911f3"
uuid = "7d9f7c33-5ae7-4f3b-8dc6-eff91059b697"
version = "0.1.43"

    [deps.Accessors.extensions]
    AxisKeysExt = "AxisKeys"
    IntervalSetsExt = "IntervalSets"
    LinearAlgebraExt = "LinearAlgebra"
    StaticArraysExt = "StaticArrays"
    StructArraysExt = "StructArrays"
    TestExt = "Test"
    UnitfulExt = "Unitful"

    [deps.Accessors.weakdeps]
    AxisKeys = "94b1ba4f-4ee9-5380-92f1-94cde586c3c5"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.Adapt]]
deps = ["LinearAlgebra", "Requires"]
git-tree-sha1 = "7e35fca2bdfba44d797c53dfe63a51fabf39bfc0"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "4.4.0"
weakdeps = ["SparseArrays", "StaticArrays"]

    [deps.Adapt.extensions]
    AdaptSparseArraysExt = "SparseArrays"
    AdaptStaticArraysExt = "StaticArrays"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.ArgCheck]]
git-tree-sha1 = "f9e9a66c9b7be1ad7372bbd9b062d9230c30c5ce"
uuid = "dce04be8-c92d-5529-be00-80e4d2c0e197"
version = "2.5.0"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"

[[deps.Atomix]]
deps = ["UnsafeAtomics"]
git-tree-sha1 = "29bb0eb6f578a587a49da16564705968667f5fa8"
uuid = "a9b6321e-bd34-4604-b9c9-b65b8de01458"
version = "1.1.2"

    [deps.Atomix.extensions]
    AtomixCUDAExt = "CUDA"
    AtomixMetalExt = "Metal"
    AtomixOpenCLExt = "OpenCL"
    AtomixoneAPIExt = "oneAPI"

    [deps.Atomix.weakdeps]
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    OpenCL = "08131aa3-fb12-5dee-8b74-c09406e224a2"
    oneAPI = "8f75cd03-7ff8-4ecb-9b8f-daf728133b1b"

[[deps.BangBang]]
deps = ["Accessors", "ConstructionBase", "InitialValues", "LinearAlgebra"]
git-tree-sha1 = "a49f9342fc60c2a2aaa4e0934f06755464fcf438"
uuid = "198e06fe-97b7-11e9-32a5-e1d131e6ad66"
version = "0.4.6"

    [deps.BangBang.extensions]
    BangBangChainRulesCoreExt = "ChainRulesCore"
    BangBangDataFramesExt = "DataFrames"
    BangBangStaticArraysExt = "StaticArrays"
    BangBangStructArraysExt = "StructArrays"
    BangBangTablesExt = "Tables"
    BangBangTypedTablesExt = "TypedTables"

    [deps.BangBang.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
    TypedTables = "9d95f2ec-7b3d-5a63-8d20-e2491e220bb9"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"

[[deps.Baselet]]
git-tree-sha1 = "aebf55e6d7795e02ca500a689d326ac979aaf89e"
uuid = "9718e550-a3fa-408a-8086-8db961cd8217"
version = "0.1.1"

[[deps.ChainRules]]
deps = ["Adapt", "ChainRulesCore", "Compat", "Distributed", "GPUArraysCore", "IrrationalConstants", "LinearAlgebra", "Random", "RealDot", "SparseArrays", "SparseInverseSubset", "Statistics", "StructArrays", "SuiteSparse"]
git-tree-sha1 = "3b704353e517a957323bd3ac70fa7b669b5f48d4"
uuid = "082447d4-558c-5d27-93f4-14fc19e9eca2"
version = "1.72.6"

[[deps.ChainRulesCore]]
deps = ["Compat", "LinearAlgebra"]
git-tree-sha1 = "e4c6a16e77171a5f5e25e9646617ab1c276c5607"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.26.0"
weakdeps = ["SparseArrays"]

    [deps.ChainRulesCore.extensions]
    ChainRulesCoreSparseArraysExt = "SparseArrays"

[[deps.CommonSubexpressions]]
deps = ["MacroTools"]
git-tree-sha1 = "cda2cfaebb4be89c9084adaca7dd7333369715c5"
uuid = "bbf7d656-a473-5ed7-a52c-81e309532950"
version = "0.3.1"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.1.1+0"

[[deps.CompositionsBase]]
git-tree-sha1 = "802bb88cd69dfd1509f6670416bd4434015693ad"
uuid = "a33af91c-f02d-484b-be07-31d278c5ca2b"
version = "0.1.2"
weakdeps = ["InverseFunctions"]

    [deps.CompositionsBase.extensions]
    CompositionsBaseInverseFunctionsExt = "InverseFunctions"

[[deps.ConstructionBase]]
git-tree-sha1 = "b4b092499347b18a015186eae3042f72267106cb"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.0"

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

    [deps.ConstructionBase.weakdeps]
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.ContextVariablesX]]
deps = ["Compat", "Logging", "UUIDs"]
git-tree-sha1 = "25cc3803f1030ab855e383129dcd3dc294e322cc"
uuid = "6add18c4-b38d-439d-96f6-d6bc489c04c5"
version = "0.1.3"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "e357641bb3e0638d353c4b29ea0e40ea644066a6"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.3"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"

[[deps.DefineSingletons]]
git-tree-sha1 = "0fba8b706d0178b4dc7fd44a96a92382c9065c2c"
uuid = "244e2a9f-e319-4986-a169-4d1fe445cd52"
version = "0.1.2"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
git-tree-sha1 = "9e2f36d3c96a820c678f2f1f1782582fcf685bae"
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"
version = "1.9.1"

[[deps.DiffResults]]
deps = ["StaticArraysCore"]
git-tree-sha1 = "782dd5f4561f5d267313f23853baaaa4c52ea621"
uuid = "163ba53b-c6d8-5494-b064-1a9d43ac40c5"
version = "1.1.0"

[[deps.DiffRules]]
deps = ["IrrationalConstants", "LogExpFunctions", "NaNMath", "Random", "SpecialFunctions"]
git-tree-sha1 = "23163d55f885173722d1e4cf0f6110cdbaf7e272"
uuid = "b552c78f-8df3-52c6-915a-8e097449b14b"
version = "1.15.1"

[[deps.Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.EnzymeCore]]
git-tree-sha1 = "820f06722a87d9544f42679182eb0850690f9b45"
uuid = "f151be2c-9106-41f4-ab19-57ee4f262869"
version = "0.8.17"
weakdeps = ["Adapt"]

    [deps.EnzymeCore.extensions]
    AdaptExt = "Adapt"

[[deps.FLoops]]
deps = ["BangBang", "Compat", "FLoopsBase", "InitialValues", "JuliaVariables", "MLStyle", "Serialization", "Setfield", "Transducers"]
git-tree-sha1 = "0a2e5873e9a5f54abb06418d57a8df689336a660"
uuid = "cc61a311-1640-44b5-9fba-1b764f453329"
version = "0.2.2"

[[deps.FLoopsBase]]
deps = ["ContextVariablesX"]
git-tree-sha1 = "656f7a6859be8673bf1f35da5670246b923964f7"
uuid = "b9860ae5-e623-471e-878b-f6a53c775ea6"
version = "0.1.1"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "5bfcd42851cf2f1b303f51525a54dc5e98d408a3"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.15.0"

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStatisticsExt = "Statistics"

    [deps.FillArrays.weakdeps]
    PDMats = "90014a1f-27ba-587c-ab20-58faa44d9150"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.Flux]]
deps = ["Adapt", "ChainRulesCore", "Compat", "EnzymeCore", "Functors", "LinearAlgebra", "MLCore", "MLDataDevices", "MLUtils", "MacroTools", "NNlib", "OneHotArrays", "Optimisers", "Preferences", "ProgressLogging", "Random", "Reexport", "Setfield", "SparseArrays", "SpecialFunctions", "Statistics", "Zygote"]
git-tree-sha1 = "d0751ca4c9762d9033534057274235dfef86aaf9"
uuid = "587475ba-b771-5e3f-ad9e-33799f191a9c"
version = "0.16.5"

    [deps.Flux.extensions]
    FluxAMDGPUExt = "AMDGPU"
    FluxCUDAExt = "CUDA"
    FluxCUDAcuDNNExt = ["CUDA", "cuDNN"]
    FluxEnzymeExt = "Enzyme"
    FluxMPIExt = "MPI"
    FluxMPINCCLExt = ["CUDA", "MPI", "NCCL"]

    [deps.Flux.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"
    MPI = "da04e1cc-30fd-572f-bb4f-1f8673147195"
    NCCL = "3fe64909-d7a1-4096-9b7d-7a0f12cf0f6b"
    cuDNN = "02a925ec-e4fe-4b08-9a7e-0d78e3d38ccd"

[[deps.ForwardDiff]]
deps = ["CommonSubexpressions", "DiffResults", "DiffRules", "LinearAlgebra", "LogExpFunctions", "NaNMath", "Preferences", "Printf", "Random", "SpecialFunctions"]
git-tree-sha1 = "cd33c7538e68650bd0ddbb3f5bd50a4a0fa95b50"
uuid = "f6369f11-7733-5829-9624-2563aa707210"
version = "1.3.0"
weakdeps = ["StaticArrays"]

    [deps.ForwardDiff.extensions]
    ForwardDiffStaticArraysExt = "StaticArrays"

[[deps.Functors]]
deps = ["Compat", "ConstructionBase", "LinearAlgebra", "Random"]
git-tree-sha1 = "60a0339f28a233601cb74468032b5c302d5067de"
uuid = "d9f16b24-f501-4c13-a1f2-28368ffc5196"
version = "0.5.2"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"

[[deps.GPUArraysCore]]
deps = ["Adapt"]
git-tree-sha1 = "83cf05ab16a73219e5f6bd1bdfa9848fa24ac627"
uuid = "46192b85-c4d5-4398-a991-12ede77f4527"
version = "0.2.0"

[[deps.HashArrayMappedTries]]
git-tree-sha1 = "2eaa69a7cab70a52b9687c8bf950a5a93ec895ae"
uuid = "076d061b-32b6-4027-95e0-9a2c6f6d7e74"
version = "0.2.0"

[[deps.IRTools]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "57e9ce6cf68d0abf5cb6b3b4abf9bedf05c939c0"
uuid = "7869d1d1-7146-5819-86e3-90919afe41df"
version = "0.4.15"

[[deps.InitialValues]]
git-tree-sha1 = "4da0f88e9a39111c2fa3add390ab15f3a44f3ca3"
uuid = "22cec73e-a1b8-11e9-2c92-598750a2cf9c"
version = "0.3.1"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"

[[deps.InverseFunctions]]
git-tree-sha1 = "a779299d77cd080bf77b97535acecd73e1c5e5cb"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.17"
weakdeps = ["Dates", "Test"]

    [deps.InverseFunctions.extensions]
    InverseFunctionsDatesExt = "Dates"
    InverseFunctionsTestExt = "Test"

[[deps.IrrationalConstants]]
git-tree-sha1 = "b2d91fe939cae05960e760110b328288867b5758"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.6"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "0533e564aae234aff59ab625543145446d8b6ec2"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.7.1"

[[deps.JuliaVariables]]
deps = ["MLStyle", "NameResolution"]
git-tree-sha1 = "49fb3cb53362ddadb4415e9b73926d6b40709e70"
uuid = "b14d175d-62b4-44ba-8fb7-3064adc8c3ec"
version = "0.2.4"

[[deps.KernelAbstractions]]
deps = ["Adapt", "Atomix", "InteractiveUtils", "MacroTools", "PrecompileTools", "Requires", "StaticArrays", "UUIDs"]
git-tree-sha1 = "b5a371fcd1d989d844a4354127365611ae1e305f"
uuid = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
version = "0.9.39"
weakdeps = ["EnzymeCore", "LinearAlgebra", "SparseArrays"]

    [deps.KernelAbstractions.extensions]
    EnzymeExt = "EnzymeCore"
    LinearAlgebraExt = "LinearAlgebra"
    SparseArraysExt = "SparseArrays"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "13ca9e2586b89836fd20cccf56e57e2b9ae7f38f"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.3.29"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"

[[deps.MLCore]]
deps = ["DataAPI", "SimpleTraits", "Tables"]
git-tree-sha1 = "73907695f35bc7ffd9f11f6c4f2ee8c1302084be"
uuid = "c2834f40-e789-41da-a90e-33b280584a8c"
version = "1.0.0"

[[deps.MLDataDevices]]
deps = ["Adapt", "Functors", "Preferences", "Random", "SciMLPublic"]
git-tree-sha1 = "d080e82120cc82114b4437780e03773d86d01c45"
uuid = "7e8f7934-dd98-4c1a-8fe8-92b47a384d40"
version = "1.16.0"

    [deps.MLDataDevices.extensions]
    MLDataDevicesAMDGPUExt = "AMDGPU"
    MLDataDevicesCUDAExt = "CUDA"
    MLDataDevicesChainRulesCoreExt = "ChainRulesCore"
    MLDataDevicesChainRulesExt = "ChainRules"
    MLDataDevicesComponentArraysExt = "ComponentArrays"
    MLDataDevicesFillArraysExt = "FillArrays"
    MLDataDevicesGPUArraysExt = "GPUArrays"
    MLDataDevicesMLUtilsExt = "MLUtils"
    MLDataDevicesMetalExt = ["GPUArrays", "Metal"]
    MLDataDevicesOneHotArraysExt = "OneHotArrays"
    MLDataDevicesOpenCLExt = ["GPUArrays", "OpenCL"]
    MLDataDevicesReactantExt = "Reactant"
    MLDataDevicesRecursiveArrayToolsExt = "RecursiveArrayTools"
    MLDataDevicesReverseDiffExt = "ReverseDiff"
    MLDataDevicesSparseArraysExt = "SparseArrays"
    MLDataDevicesTrackerExt = "Tracker"
    MLDataDevicesZygoteExt = "Zygote"
    MLDataDevicescuDNNExt = ["CUDA", "cuDNN"]
    MLDataDevicesoneAPIExt = ["GPUArrays", "oneAPI"]

    [deps.MLDataDevices.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    ChainRules = "082447d4-558c-5d27-93f4-14fc19e9eca2"
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ComponentArrays = "b0b7db55-cfe3-40fc-9ded-d10e2dbeff66"
    FillArrays = "1a297f60-69ca-5386-bcde-b61e274b549b"
    GPUArrays = "0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"
    MLUtils = "f1d291b0-491e-4a28-83b9-f70985020b54"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    OneHotArrays = "0b1bfda6-eb8a-41d2-88d8-f5af5cad476f"
    OpenCL = "08131aa3-fb12-5dee-8b74-c09406e224a2"
    Reactant = "3c362404-f566-11ee-1572-e11a4b42c853"
    RecursiveArrayTools = "731186ca-8d62-57ce-b412-fbd966d074cd"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"
    Zygote = "e88e6eb3-aa80-5325-afca-941959d7151f"
    cuDNN = "02a925ec-e4fe-4b08-9a7e-0d78e3d38ccd"
    oneAPI = "8f75cd03-7ff8-4ecb-9b8f-daf728133b1b"

[[deps.MLStyle]]
git-tree-sha1 = "bc38dff0548128765760c79eb7388a4b37fae2c8"
uuid = "d8e11817-5142-5d16-987a-aa16d5891078"
version = "0.4.17"

[[deps.MLUtils]]
deps = ["ChainRulesCore", "Compat", "DataAPI", "DelimitedFiles", "FLoops", "MLCore", "NNlib", "Random", "ShowCases", "SimpleTraits", "Statistics", "StatsBase", "Tables", "Transducers"]
git-tree-sha1 = "a772d8d1987433538a5c226f79393324b55f7846"
uuid = "f1d291b0-491e-4a28-83b9-f70985020b54"
version = "0.4.8"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"

[[deps.MicroCollections]]
deps = ["Accessors", "BangBang", "InitialValues"]
git-tree-sha1 = "44d32db644e84c75dab479f1bc15ee76a1a3618f"
uuid = "128add7d-3638-4c79-886c-908ea0c25c34"
version = "0.2.0"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"

[[deps.NNlib]]
deps = ["Adapt", "Atomix", "ChainRulesCore", "GPUArraysCore", "KernelAbstractions", "LinearAlgebra", "Random", "ScopedValues", "Statistics"]
git-tree-sha1 = "09701dc1df4281fa9212b269a69210dfa81ee52a"
uuid = "872c559c-99b0-510c-b3b7-b6c96a88d5cd"
version = "0.9.32"

    [deps.NNlib.extensions]
    NNlibAMDGPUExt = "AMDGPU"
    NNlibCUDACUDNNExt = ["CUDA", "cuDNN"]
    NNlibCUDAExt = "CUDA"
    NNlibEnzymeCoreExt = "EnzymeCore"
    NNlibFFTWExt = "FFTW"
    NNlibForwardDiffExt = "ForwardDiff"
    NNlibMetalExt = "Metal"
    NNlibSpecialFunctionsExt = "SpecialFunctions"

    [deps.NNlib.weakdeps]
    AMDGPU = "21141c5a-9bdb-4563-92ae-f87d6854732e"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"
    FFTW = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    SpecialFunctions = "276daf66-3868-5448-9aa4-cd146d93841b"
    cuDNN = "02a925ec-e4fe-4b08-9a7e-0d78e3d38ccd"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "9b8215b1ee9e78a293f99797cd31375471b2bcae"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.3"

[[deps.NameResolution]]
deps = ["PrettyPrint"]
git-tree-sha1 = "1a0fa0e9613f46c9b8c11eee38ebb4f590013c5e"
uuid = "71a1bf82-56d0-4bbc-8a3c-48b961074391"
version = "0.1.5"

[[deps.OneHotArrays]]
deps = ["Adapt", "ChainRulesCore", "Compat", "GPUArraysCore", "LinearAlgebra", "NNlib"]
git-tree-sha1 = "bfe8e84c71972f77e775f75e6d8048ad3fdbe8bc"
uuid = "0b1bfda6-eb8a-41d2-88d8-f5af5cad476f"
version = "0.2.10"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.23+4"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.5+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Optimisers]]
deps = ["ChainRulesCore", "ConstructionBase", "Functors", "LinearAlgebra", "Random", "Statistics"]
git-tree-sha1 = "131dc319e7c58317e8c6d5170440f6bdaee0a959"
uuid = "3bd65402-5787-11e9-1adc-39752487f4e2"
version = "0.4.6"

    [deps.Optimisers.extensions]
    OptimisersAdaptExt = ["Adapt"]
    OptimisersEnzymeCoreExt = "EnzymeCore"
    OptimisersReactantExt = "Reactant"

    [deps.Optimisers.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"
    Reactant = "3c362404-f566-11ee-1572-e11a4b42c853"

[[deps.OrderedCollections]]
git-tree-sha1 = "05868e21324cede2207c6f0f466b4bfef6d5e7ee"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.1"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "5aa36f7049a63a1528fe8f7c3f2113413ffd4e1f"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.2.1"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "0f27480397253da18fe2c12a4ba4eb9eb208bf3d"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.0"

[[deps.PrettyPrint]]
git-tree-sha1 = "632eb4abab3449ab30c5e1afaa874f0b98b586e4"
uuid = "8162dcfd-2161-5ef2-ae6c-7681170c5f98"
version = "0.2.0"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.ProgressLogging]]
deps = ["Logging", "SHA", "UUIDs"]
git-tree-sha1 = "f0803bc1171e455a04124affa9c21bba5ac4db32"
uuid = "33c8b6b6-d38a-422a-b730-caa89a2f386c"
version = "0.1.6"

[[deps.PtrArrays]]
git-tree-sha1 = "1d36ef11a9aaf1e8b74dacc6a731dd1de8fd493d"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.3.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"

[[deps.RealDot]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "9f0a1b71baaf7650f4fa8a1d168c7fb6ee41f0c9"
uuid = "c1ae055f-0cd5-4b69-90a6-9a35b1a98df9"
version = "0.1.0"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.SciMLPublic]]
git-tree-sha1 = "ed647f161e8b3f2973f24979ec074e8d084f1bee"
uuid = "431bcebd-1456-4ced-9d72-93c2757fff0b"
version = "1.0.0"

[[deps.ScopedValues]]
deps = ["HashArrayMappedTries", "Logging"]
git-tree-sha1 = "c3b2323466378a2ba15bea4b2f73b081e022f473"
uuid = "7e506255-f358-4e82-b7e4-beb19740aa63"
version = "1.5.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"

[[deps.Setfield]]
deps = ["ConstructionBase", "Future", "MacroTools", "StaticArraysCore"]
git-tree-sha1 = "c5391c6ace3bc430ca630251d02ea9687169ca68"
uuid = "efcf1570-3423-57d1-acb7-fd33fddbac46"
version = "1.1.2"

[[deps.ShowCases]]
git-tree-sha1 = "7f534ad62ab2bd48591bdeac81994ea8c445e4a5"
uuid = "605ecd9f-84a6-4c9e-81e2-4798472b76a3"
version = "0.1.0"

[[deps.SimpleTraits]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "be8eeac05ec97d379347584fa9fe2f5f76795bcb"
uuid = "699a6c99-e7fa-54fc-8d76-47d257e15c1d"
version = "0.9.5"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "64d974c2e6fdf07f8155b5b2ca2ffa9069b608d9"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.2"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.10.0"

[[deps.SparseInverseSubset]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "52962839426b75b3021296f7df242e40ecfc0852"
uuid = "dc90abb0-5640-4711-901d-7e5b23a2fada"
version = "0.1.2"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "f2685b435df2613e25fc10ad8c26dddb8640f547"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.6.1"
weakdeps = ["ChainRulesCore"]

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

[[deps.SplittablesBase]]
deps = ["Setfield", "Test"]
git-tree-sha1 = "e08a62abc517eb79667d0a29dc08a3b589516bb5"
uuid = "171d559e-b47b-412a-8079-5efa626c420e"
version = "0.1.15"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "b8693004b385c842357406e3af647701fe783f98"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.15"
weakdeps = ["ChainRulesCore", "Statistics"]

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

[[deps.StaticArraysCore]]
git-tree-sha1 = "6ab403037779dae8c514bad259f32a447262455a"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.4"

[[deps.Statistics]]
deps = ["LinearAlgebra", "SparseArrays"]
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.10.0"

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "178ed29fd5b2a2cfc3bd31c13375ae925623ff36"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.8.0"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "be5733d4a2b03341bdcab91cea6caa7e31ced14b"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.9"

[[deps.StructArrays]]
deps = ["ConstructionBase", "DataAPI", "Tables"]
git-tree-sha1 = "a2c37d815bf00575332b7bd0389f771cb7987214"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.7.2"
weakdeps = ["Adapt", "GPUArraysCore", "KernelAbstractions", "LinearAlgebra", "SparseArrays", "StaticArrays"]

    [deps.StructArrays.extensions]
    StructArraysAdaptExt = "Adapt"
    StructArraysGPUArraysCoreExt = ["GPUArraysCore", "KernelAbstractions"]
    StructArraysLinearAlgebraExt = "LinearAlgebra"
    StructArraysSparseArraysExt = "SparseArrays"
    StructArraysStaticArraysExt = "StaticArrays"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.2.1+1"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "OrderedCollections", "TableTraits"]
git-tree-sha1 = "f2c1efbc8f3a609aadf318094f8fc5204bdaf344"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.12.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.Transducers]]
deps = ["Accessors", "ArgCheck", "BangBang", "Baselet", "CompositionsBase", "ConstructionBase", "DefineSingletons", "Distributed", "InitialValues", "Logging", "Markdown", "MicroCollections", "SplittablesBase", "Tables"]
git-tree-sha1 = "4aa1fdf6c1da74661f6f5d3edfd96648321dade9"
uuid = "28d57a85-8fef-5791-bfe6-a80928e7c999"
version = "0.4.85"

    [deps.Transducers.extensions]
    TransducersAdaptExt = "Adapt"
    TransducersBlockArraysExt = "BlockArrays"
    TransducersDataFramesExt = "DataFrames"
    TransducersLazyArraysExt = "LazyArrays"
    TransducersOnlineStatsBaseExt = "OnlineStatsBase"
    TransducersReferenceablesExt = "Referenceables"

    [deps.Transducers.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    BlockArrays = "8e7c35d0-a365-5155-bbbb-fb81a777f24e"
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    LazyArrays = "5078a376-72f3-5289-bfd5-ec5146d43c02"
    OnlineStatsBase = "925886fa-5bf2-5e8e-b522-a9147a512338"
    Referenceables = "42d2dcc6-99eb-4e98-b66c-637b7d73030e"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"

[[deps.UnsafeAtomics]]
git-tree-sha1 = "b13c4edda90890e5b04ba24e20a310fbe6f249ff"
uuid = "013be700-e6cd-48c3-b4a1-df204f14c38f"
version = "0.3.0"

    [deps.UnsafeAtomics.extensions]
    UnsafeAtomicsLLVM = ["LLVM"]

    [deps.UnsafeAtomics.weakdeps]
    LLVM = "929cbde3-209d-540e-8aea-75f648917ca0"

[[deps.Zygote]]
deps = ["AbstractFFTs", "ChainRules", "ChainRulesCore", "DiffRules", "Distributed", "FillArrays", "ForwardDiff", "GPUArraysCore", "IRTools", "InteractiveUtils", "LinearAlgebra", "LogExpFunctions", "MacroTools", "NaNMath", "PrecompileTools", "Random", "SparseArrays", "SpecialFunctions", "Statistics", "ZygoteRules"]
git-tree-sha1 = "a29cbf3968d36022198bcc6f23fdfd70f7caf737"
uuid = "e88e6eb3-aa80-5325-afca-941959d7151f"
version = "0.7.10"

    [deps.Zygote.extensions]
    ZygoteAtomExt = "Atom"
    ZygoteColorsExt = "Colors"
    ZygoteDistancesExt = "Distances"
    ZygoteTrackerExt = "Tracker"

    [deps.Zygote.weakdeps]
    Atom = "c52e3926-4ff0-5f6e-af25-54175e0327b1"
    Colors = "5ae59095-9a9b-59fe-a467-6f913c188581"
    Distances = "b4f34e82-e78d-54a5-968a-f98e89d6e8f7"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"

[[deps.ZygoteRules]]
deps = ["ChainRulesCore", "MacroTools"]
git-tree-sha1 = "434b3de333c75fc446aa0d19fc394edafd07ab08"
uuid = "700de1a5-db45-46bc-99cf-38207098b444"
version = "0.2.7"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.11.0+0"
"""

# ╔═╡ Cell order:
# ╠═1968ebba-d69b-11f0-954d-bf1e169ec4bc
# ╠═7b9771f1-f691-4a21-94c1-8ea99b6362f7
# ╠═6d4faac8-08da-4518-bbb5-c065ce4e1f44
# ╠═cef0bab2-0270-4ffc-8bcf-50000cd0fc02
# ╠═0cd057ec-bc88-4795-a931-c0901f2db3b5
# ╠═d572c446-d17a-47f0-abf5-4a5557f26027
# ╠═d63557de-2b18-4ff7-a8d3-fad22f055512
# ╠═328093f0-94e1-4602-9d66-e97f4e36622f
# ╠═d449f7b5-ee35-4e54-a949-a0e18f2b83be
# ╠═cd8c7c6e-2835-42a8-b4e5-a48fdad85365
# ╠═61b6066b-996a-4658-91bf-89b9ffb89786
# ╠═5b6d64d2-34d2-4cee-8cb0-19b86617d216
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
