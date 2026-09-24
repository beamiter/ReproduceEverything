### A Pluto.jl notebook ###
# v1.0.1

using Markdown
using InteractiveUtils

# ╔═╡ 673ee1d2-f8dc-4343-a0c3-01c66b0dc570
# imports
begin
    using Lux
    using Optimisers
    using Random
    using Statistics
    using NNlib
    using Printf
    using OneHotArrays
    using Functors: fmap
	using LuxCUDA
    using Reactant
    using ReinforcementLearning
    using MLUtils
    using Plots
end

# ╔═╡ b12ae447-0f14-40e7-99fc-049496a82416
begin
	using InteractiveUtils
	InteractiveUtils.versioninfo()
	
	if @isdefined(MLDataDevices)
	    if @isdefined(CUDA) && MLDataDevices.functional(CUDADevice)
	        println()
	        CUDA.versioninfo()
	    end
	
	    if @isdefined(AMDGPU) && MLDataDevices.functional(AMDGPUDevice)
	        println()
	        AMDGPU.versioninfo()
	    end
	end
end

# ╔═╡ d0e41e82-930d-4b6d-9511-1a4482dfaff0
# env_setup
begin
    # 默认关闭 XLA HLO dump。训练循环中若发生重复编译，HTML dump 会快速吃掉 CPU 内存。
    # 需要调试编译图时，在启动 Julia 前设置：RAINBOW_ENABLE_XLA_DUMP=1
    if get(ENV, "RAINBOW_ENABLE_XLA_DUMP", "0") == "1"
        dump_dir = joinpath(@__DIR__, "reactant_dump")
        mkpath(dump_dir)
        ENV["XLA_FLAGS"] = "--xla_dump_to=$dump_dir --xla_dump_hlo_as_html"
        println("XLA Dump Directory set to: ", dump_dir)
    else
        ENV["XLA_FLAGS"] = join(
            filter(
                flag -> !startswith(flag, "--xla_dump_to=") && flag != "--xla_dump_hlo_as_html",
                split(get(ENV, "XLA_FLAGS", "")),
            ),
            " ",
        )
        println("XLA HLO dump disabled. Set RAINBOW_ENABLE_XLA_DUMP=1 to enable it.")
    end
end

# ╔═╡ f4c3fe00-5095-450b-96af-3c91c5efe3db
Reactant.set_default_backend("gpu")

# ╔═╡ d06cf8e2-0087-4907-a907-4240279bd16e
cpu_device()

# ╔═╡ a5739c5d-ba03-41da-a950-fc2773abaa71
gpu_device()

# ╔═╡ d5c85ce3-81d4-4aca-8a7c-9fc510c89758
begin
    # ==========================================
    # 1. 数据结构：SumTree 与 PER + N-step Buffer
    # ==========================================
    
    # 1.1 高效线段树 (用于 $O(\log N)$ 的优先级采样)
    mutable struct SumTree
        capacity::Int
        tree::Vector{Float32}
        data_pointer::Int
        size::Int
    end
    
    function SumTree(capacity::Int)
        # 容量最好是 2 的幂
        @assert ispow2(capacity) "Capacity must be a power of 2 for SumTree"
        tree = zeros(Float32, 2 * capacity - 1)
        return SumTree(capacity, tree, 1, 0)
    end
    
    function add!(st::SumTree, priority::Float32)
        tree_idx = st.data_pointer + st.capacity - 1
        update!(st, tree_idx, priority)
        
        st.data_pointer += 1
        if st.data_pointer > st.capacity
            st.data_pointer = 1 # 循环覆盖
        end
        st.size = min(st.size + 1, st.capacity)
    end
    
    function update!(st::SumTree, tree_idx::Int, priority::Float32)
        change = priority - st.tree[tree_idx]
        st.tree[tree_idx] = priority
        # 向上更新父节点
        while tree_idx > 1
            tree_idx = tree_idx ÷ 2
            st.tree[tree_idx] += change
        end
    end
    
    function sample_tree(st::SumTree, value::Float32)
        parent_idx = 1
        while true
            left_child_idx = 2 * parent_idx
            right_child_idx = left_child_idx + 1
            
            # 如果到达叶子节点
            if left_child_idx > length(st.tree)
                break
            end
            
            # 向下搜索
            if value <= st.tree[left_child_idx]
                parent_idx = left_child_idx
            else
                value -= st.tree[left_child_idx]
                parent_idx = right_child_idx
            end
        end
        
        leaf_idx = parent_idx 
        data_idx = leaf_idx - st.capacity + 1
    
        if data_idx > st.size
            # 如果越界，强制将其重定向到最新的一个有效数据位置
            data_idx = max(1, st.size)
            leaf_idx = data_idx + st.capacity - 1
        end
        
        return leaf_idx, data_idx, st.tree[leaf_idx]
    end
    
    total_priority(st::SumTree) = st.tree[1]
end

# ╔═╡ 5ea56e9b-d0c5-480c-b147-1fa13911e528
begin
    # 1.2 Prioritized Experience Replay 伴随 N-step 逻辑
    struct OneStepTransition
        state::Vector{Float32}
        action::Int
        reward::Float32
        next_state::Vector{Float32}
        terminated::Bool
    end

    mutable struct PrioritizedReplayBuffer
        capacity::Int
        tree::SumTree
        alpha::Float32
        beta::Float32
        beta_increment::Float32
        max_priority::Float32
        
        # N-step 参数
        n_step::Int
        gamma::Float32
        n_step_buffer::Vector{OneStepTransition} # 暂存最近的 n 步
        
        # 存储的数据
        states::Matrix{Float32}
        actions::Vector{Int}
        rewards::Vector{Float32}
        next_states::Matrix{Float32}
        dones::Vector{Bool}
        n_steps_used::Vector{Int}
    end
    
    function PrioritizedReplayBuffer(state_dim::Int, capacity::Int; alpha=0.6f0, beta=0.4f0, beta_inc=1f-5, n_step=3, gamma=0.99f0)
        tree = SumTree(capacity)
        return PrioritizedReplayBuffer(
            capacity, tree, alpha, beta, beta_inc, 1.0f0,
            n_step, gamma, OneStepTransition[],
            zeros(Float32, state_dim, capacity), zeros(Int, capacity), zeros(Float32, capacity), zeros(Float32, state_dim, capacity), zeros(Bool, capacity), zeros(Int, capacity)
        )
    end
    
    function _store_transition!(per::PrioritizedReplayBuffer, s, a, r, s_next, d, steps_used)
        idx = per.tree.data_pointer
        per.states[:, idx] .= s
        per.actions[idx] = a
        per.rewards[idx] = r
        per.next_states[:, idx] .= s_next
        per.dones[idx] = d
        per.n_steps_used[idx] = steps_used
        
        # 赋予最大优先级以保证至少被采样一次
        priority = (per.max_priority) ^ per.alpha
        add!(per.tree, priority)
    end
    
    function Base.push!(per::PrioritizedReplayBuffer, s, a, r, s_next, d; truncated=false)
        push!(
            per.n_step_buffer,
            OneStepTransition(copy(s), Int(a), Float32(r), copy(s_next), Bool(d)),
        )
        
        if length(per.n_step_buffer) >= per.n_step
            _push_n_step_transition!(per)
        end
        
        # 如果回合结束，清空队列中剩余的 transition
        if d || truncated
            while length(per.n_step_buffer) > 0
                _push_n_step_transition!(per)
            end
        end
    end
    
    function _push_n_step_transition!(per::PrioritizedReplayBuffer)
        first_transition = first(per.n_step_buffer)
        last_transition = first_transition
        steps_used = 0

        # 只取前 n 步，并在 termination 处截断，避免把后续 episode 的奖励拼进来。
        R = 0.0f0
        for transition in Iterators.take(per.n_step_buffer, per.n_step)
            R += transition.reward * (per.gamma ^ steps_used)
            steps_used += 1
            last_transition = transition
            transition.terminated && break
        end
        
        _store_transition!(
            per,
            first_transition.state,
            first_transition.action,
            R,
            last_transition.next_state,
            last_transition.terminated,
            steps_used,
        )
        popfirst!(per.n_step_buffer)
    end
    
    function sample(per::PrioritizedReplayBuffer, batch_size::Int)
        per.beta = min(1.0f0, per.beta + per.beta_increment)
        
        segment = total_priority(per.tree) / batch_size
        
        tree_indices = zeros(Int, batch_size)
        data_indices = zeros(Int, batch_size)
        weights = zeros(Float32, batch_size)
        
        min_prob = minimum(per.tree.tree[per.tree.capacity : per.tree.capacity + per.tree.size - 1]) / total_priority(per.tree)
        min_prob = min_prob > 0 ? min_prob : 1f-5 
        max_weight = (per.tree.size * min_prob) ^ (-per.beta)
        
        for i in 1:batch_size
            a = segment * (i - 1)
            b = segment * i
            value = rand(Float32) * (b - a) + a
            # 扣除微小的容差，绝对防止 value 溢出最大优先级总和
            value = min(value, total_priority(per.tree) - 1.0f-5)
            
            tree_idx, data_idx, priority = sample_tree(per.tree, value)
            
            tree_indices[i] = tree_idx
            data_indices[i] = data_idx
            
            prob = priority / total_priority(per.tree)
            weight = (per.tree.size * prob) ^ (-per.beta)
            weights[i] = weight / max_weight
        end
        
        return (
            per.states[:, data_indices], 
            per.actions[data_indices], 
            per.rewards[data_indices], 
            per.next_states[:, data_indices], 
            per.dones[data_indices],
            per.n_steps_used[data_indices]
        ), tree_indices, weights
    end
    
    function update_priorities!(per::PrioritizedReplayBuffer, tree_indices::Vector{Int}, td_errors::Vector{Float32})
        raw_priorities = abs.(td_errors) .+ 1f-5
        priorities = raw_priorities .^ per.alpha
        for (i, tree_idx) in enumerate(tree_indices)
            update!(per.tree, tree_idx, priorities[i])
            per.max_priority = max(per.max_priority, raw_priorities[i])
        end
    end
end

# ╔═╡ f63a3b41-d97e-4334-bb2d-f628d1020a4a
begin
    struct NoisyDense <: Lux.AbstractLuxLayer
        in_dims::Int
        out_dims::Int
        init_sigma::Float32
    end
    NoisyDense(in, out; sigma=0.5f0) = NoisyDense(in, out, Float32(sigma))
    
    function Lux.initialparameters(rng::AbstractRNG, l::NoisyDense)
        in_d_f32 = Float32(l.in_dims)
        mu_init = 1.0f0 / sqrt(in_d_f32)
        init_s = l.init_sigma / sqrt(in_d_f32)
        
        return (
            mu_w = rand(rng, Float32, l.out_dims, l.in_dims) .* (2.0f0 * mu_init) .- mu_init,
            sigma_w = fill(init_s, l.out_dims, l.in_dims),
            mu_b = rand(rng, Float32, l.out_dims) .* (2.0f0 * mu_init) .- mu_init,
            sigma_b = fill(init_s, l.out_dims)
        )
    end
    
    # 核心修改 1：将 RNG 初始化并存入网络状态中
    function Lux.initialstates(rng::AbstractRNG, l::NoisyDense)
        # advance rng slightly (最佳实践)
        rand(rng, 1)
        # Lux.testmode 会把 training 设为 Val(false)，评估时改用均值权重。
        return (; rng = Lux.replicate(rng), training = Val(true))
    end
    
    # 核心修改 2：依赖输入张量 ref_array 的设备属性，使用 randn_like 原生生成设备张量
    function factorized_noise(rng::AbstractRNG, ref_array::AbstractArray, dim::Int)
        # randn_like 会自动在 ref_array 所在的设备（如 XLA GPU）上生成张量
        x = randn_like(rng, ref_array, (dim,))
        return sign.(x) .* sqrt.(abs.(x))
    end
    
    # 核心修改 3：在前向传播中克隆 RNG，并返回更新后的状态
    function (l::NoisyDense)(x::AbstractArray, ps, st::NamedTuple)
        if st.training isa Val{false}
            return ps.mu_w * x .+ ps.mu_b, st
        end

        # 克隆 RNG 副本以保证函数式更新，防止 AD 追踪报错
        rng = Lux.replicate(st.rng)
        
        # 传入输入张量 x 作为设备参考
        eps_i = factorized_noise(rng, x, l.in_dims)
        eps_j = factorized_noise(rng, x, l.out_dims)
        
        # 根据 NoisyNet 公式计算权重和偏置
        W = ps.mu_w .+ ps.sigma_w .* (eps_j * eps_i')
        b = ps.mu_b .+ ps.sigma_b .* eps_j
        
        out = W * x .+ b
        
        # 返回计算结果以及更新了 RNG 的新状态，并保留 training 标记。
        return out, (; rng = rng, training = st.training)
    end
    
    # RainbowNet 的容器定义保持不变，它会自动传播子层（NoisyDense）的状态更新
    struct RainbowNet <: Lux.AbstractLuxContainerLayer{(:features, :value_stream, :adv_stream)}
        features
        value_stream
        adv_stream
        num_actions::Int
        num_atoms::Int
    end
    
    function RainbowNet(state_dim::Int, num_actions::Int; num_atoms::Int=51)
        features = Chain(Dense(state_dim, 128, relu))
        value_stream = Chain(NoisyDense(128, 128), Base.Fix1(broadcast, relu), NoisyDense(128, num_atoms))
        adv_stream = Chain(NoisyDense(128, 128), Base.Fix1(broadcast, relu), NoisyDense(128, num_actions * num_atoms))
        return RainbowNet(features, value_stream, adv_stream, num_actions, num_atoms)
    end
    
    function (l::RainbowNet)(x::AbstractArray, ps, st::NamedTuple)
        batch_size = size(x, 2)
        
        # Lux.Chain 和手动前向传播都能完美捕获并返回包含 rng 更新后的状态
        feat, st_feat = l.features(x, ps.features, st.features)
        
        V, st_val = l.value_stream(feat, ps.value_stream, st.value_stream)
        A, st_adv = l.adv_stream(feat, ps.adv_stream, st.adv_stream)
        
        st_new = (features=st_feat, value_stream=st_val, adv_stream=st_adv)
        
        V = reshape(V, l.num_atoms, 1, batch_size)
        A = reshape(A, l.num_atoms, l.num_actions, batch_size)
        
        A_mean = mean(A, dims=2)
        Q_logits = V .+ A .- A_mean
        Q_probs = softmax(Q_logits, dims=1) # [atoms, actions, batch]
        
        return Q_probs, st_new
    end
end

# ╔═╡ 5a03870f-9a7f-4cba-ab62-f9d3b3cc6238
# algorithm_core
begin
    function project_distribution(next_dist, rewards, dones, n_steps_used, support, gamma::Float32, v_min::Float32, v_max::Float32, num_atoms::Int)
        batch_size = length(rewards)
        delta_z = (v_max - v_min) / (num_atoms - 1)
        proj_dist = zeros(Float32, num_atoms, batch_size)

        for b in 1:batch_size
            if dones[b]
                # Terminal 状态：投射 Dirac delta 到 rewards[b]
                Tz = clamp(rewards[b], v_min, v_max)
                b_idx = (Tz - v_min) / delta_z
                l, u = floor(Int, b_idx), ceil(Int, b_idx)
                if u == l
                    proj_dist[l + 1, b] += 1.0f0
                else
                    proj_dist[l + 1, b] += Float32(u - b_idx)
                    proj_dist[u + 1, b] += Float32(b_idx - l)
                end
            else
                for i in 1:num_atoms
                    Tz = rewards[b] + gamma ^ n_steps_used[b] * support[i]
                    Tz = clamp(Tz, v_min, v_max)
                    b_idx = (Tz - v_min) / delta_z
                    l, u = floor(Int, b_idx), ceil(Int, b_idx)
                    prob = next_dist[i, b]
                    if u == l
                        proj_dist[l + 1, b] += prob
                    else
                        proj_dist[l + 1, b] += prob * (u - b_idx)
                        proj_dist[u + 1, b] += prob * (b_idx - l)
                    end
                end
            end
        end
        return proj_dist
    end

    function rl_loss_fn(model, ps, st, data)
        # 接收从 CPU 传来的张量数据
        states, actions_onehot, projected_target, is_weights = data
        
        # 前向传播: [atoms, actions, batch]
        curr_probs, st = model(states, ps, st)
        
        # XLA 友好的动作选择
        # actions_onehot: [actions, batch] -> [1, actions, batch]
        mask = reshape(actions_onehot, 1, size(actions_onehot, 1), size(actions_onehot, 2))
        
        # 提取当前采取动作的概率分布: [atoms, batch]
        action_probs = dropdims(sum(curr_probs .* mask, dims=2), dims=2)
        
        # 使用纯矩阵运算替代 for 循环，大幅优化 XLA 图编译
        # sum(..., dims=1) 后形状为 [1, batch], vec 后形状为 [batch]
        elementwise_loss = vec(sum(-projected_target .* log.(action_probs .+ 1f-8), dims=1))
        
        # is_weights 形状为 [batch], elementwise_loss 形状为 [batch]
        # 按权重和归一化，权重大致相同时损失尺度与普通均值一致。
        loss = sum(is_weights .* elementwise_loss) / (sum(is_weights) + 1f-8)
        
        # 将 TD Error 放入 stats 返回
        stats = (td_errors = abs.(elementwise_loss), )
        
        return loss, st, stats
    end
end

# ╔═╡ 79c2260a-0146-4be9-aaff-febcdba68b18
soft_update(target, online, tau) = fmap((t, o) -> tau .* o .+ (1 - tau) .* t, target, online)

# ╔═╡ 557ff3f8-351e-4948-9a85-82c121633ad9
# ╠═╡ disabled = true
#=╠═╡
# train_loop
begin
    function train_rainbow_model(;
        state_dim = 4, num_actions = 2, num_atoms = 51,
        v_min = -10.0f0, v_max = 10.0f0, gamma = 0.99f0,
        n_step = 3, batch_size = 32, tau = 0.005f0, steps = 2000,
    )
        cdev = cpu_device()
        exec_dev = reactant_device(; force=true)
        rng = Random.default_rng()
        support = collect(range(v_min, v_max, length=num_atoms))
        
        # 1. 初始化模型
        model = RainbowNet(state_dim, num_actions; num_atoms=num_atoms)
        
        ps, st = Lux.setup(rng, model)
        ps = ps |> exec_dev
        st = st |> exec_dev
        
        # 目标网络基于已在设备上的参数进行深拷贝
        target_ps = deepcopy(ps)
        target_st = deepcopy(st)
        
        opt = Optimisers.Adam(1e-4)

        # 此时 TrainState 会自动在设备上原生初始化 Adam 的动量等状态
        train_state = Lux.Training.TrainState(model, ps, st, opt)
        
        # 分别编译 Batch=1 和 Batch=32 的前向传播
        compiled_act, compiled_batch_forward = begin
            # 1. 动作选择专用 (Batch Size = 1)
            dummy_state_single = rand(Float32, state_dim, 1) |> exec_dev
            c_act = @compile model(dummy_state_single, train_state.parameters, Lux.testmode(train_state.states))

            # 2. 训练阶段目标计算专用 (Batch Size = batch_size)
            dummy_state_batch = rand(Float32, state_dim, batch_size) |> exec_dev
            c_batch = @compile model(dummy_state_batch, train_state.parameters, Lux.testmode(train_state.states))
            
            c_act, c_batch
        end

        compiled_soft_update = @compile soft_update(target_ps, train_state.parameters, tau)
        
        buffer = PrioritizedReplayBuffer(state_dim, 1024; n_step=n_step, gamma=gamma)
        state = rand(Float32, state_dim)
        loss = 0.0f0 # 提前初始化 loss 变量以避免打印时报错
        
        @printf "[Info] Starting Training Loop...\n"
        for step in 1:steps
            # --- 动作选择 (XLA 加速) ---
            state_tensor = reshape(state, state_dim, 1)
            state_tensor = state_tensor |> exec_dev

            probs, _ = compiled_act(state_tensor, train_state.parameters, train_state.states)
            
            probs_cpu = probs |> cdev
            expected_q = vec(sum(probs_cpu[:, :, 1] .* support, dims=1))
            action = argmax(expected_q)
            
            # --- 模拟环境交互 ---
            next_state = rand(Float32, state_dim)
            reward = rand(Float32)
            done = rand(Bool)
            
            push!(buffer, state, action, reward, next_state, done)
            state = done ? rand(Float32, state_dim) : next_state
            
            # --- 训练更新阶段 ---
            if buffer.tree.size > batch_size
                # 1. 采样 (CPU)
                batch, tree_indices, is_weights = sample(buffer, batch_size)
                states_cpu, actions_cpu, rewards_cpu, next_states_cpu, dones_cpu, n_steps_used = batch
                
                # 2. Target 计算 (分离策略)
                next_states_exec = next_states_cpu |> exec_dev

                next_probs_online, _ = compiled_batch_forward(next_states_exec, train_state.parameters, train_state.states)
                next_probs_online_cpu = next_probs_online |> cdev
                expected_q_online = dropdims(sum(next_probs_online_cpu .* reshape(support, :, 1, 1), dims=1), dims=1)
                best_next_actions = [argmax(expected_q_online[:, b]) for b in 1:batch_size]
                
                next_probs_target, _ = compiled_batch_forward(next_states_exec, target_ps, target_st)
                next_probs_target_cpu = next_probs_target |> cdev
                
                best_next_probs_cpu = zeros(Float32, num_atoms, batch_size)
                for b in 1:batch_size
                    best_next_probs_cpu[:, b] .= next_probs_target_cpu[:, best_next_actions[b], b]
                end
                
                # CPU 执行不可微分的 C51 投影
                projected_target_cpu = project_distribution(best_next_probs_cpu, rewards_cpu, dones_cpu, n_steps_used, support, gamma, v_min, v_max, num_atoms)
                
                # 3. 数据打包并进行单步更新
                actions_onehot_cpu = Float32.(onehotbatch(actions_cpu, 1:num_actions))
                
                train_data = (states_cpu, actions_onehot_cpu, projected_target_cpu, is_weights)
                train_data = train_data |> exec_dev
                
                # 使用 Enzyme 自动求导并更新 TrainState
                (_, loss_tensor, stats, train_state) = Lux.Training.single_train_step!(
                    AutoEnzyme(), rl_loss_fn, train_data, train_state; return_gradients=Val(false)
                )
                
                loss = Float32((loss_tensor |> cdev)[])

                # 4. 取回 TD Error 并更新 PER (CPU)
                td_errors_cpu = vec(stats.td_errors |> cdev)
                update_priorities!(buffer, tree_indices, td_errors_cpu)

                # 5. 软更新 Target 网络（参数和状态）
                target_ps = compiled_soft_update(target_ps, train_state.parameters, tau)
                target_st = Lux.testmode(train_state.states)
            end

            if step % 500 == 0
                @printf "Step: %4d | Buffer Size: %4d | loss: %.4f\n" step buffer.tree.size loss
            end
        end
        return train_state
    end
end
  ╠═╡ =#

# ╔═╡ df7bb386-f3eb-42ec-b7d7-74a579ca9a18
# ╠═╡ disabled = true
#=╠═╡
# run_main
train_rainbow_model()
  ╠═╡ =#

# ╔═╡ 2e7647de-9e24-4f01-84be-df6386e29438
# run_cartpole_rljl
begin
    function train_cartpole_rljl(;
        state_dim = 4, num_actions = 2, num_atoms = 51,
        v_min = 0.0f0, v_max = 200.0f0, gamma = 0.99f0,
        n_step = 3, batch_size = 32, tau = 0.005f0, steps = 15000,
        max_episode_steps = 200
    )
        cdev = cpu_device()
        exec_dev = reactant_device(; force=true)
        rng = Random.default_rng()
        support = collect(range(v_min, v_max, length=num_atoms))
        
        # 1. 初始化模型与优化器
        model = RainbowNet(state_dim, num_actions; num_atoms=num_atoms)
        ps, st = Lux.setup(rng, model)
        ps = ps |> exec_dev
        st = st |> exec_dev
        
        target_ps = deepcopy(ps)
        target_st = deepcopy(st)
        opt = Optimisers.Adam(1e-4)
        train_state = Lux.Training.TrainState(model, ps, st, opt)
        
        # 2. XLA 编译前向传播
        compiled_act, compiled_batch_forward = begin
            dummy_state_single = rand(Float32, state_dim, 1) |> exec_dev
            c_act = @compile model(dummy_state_single, train_state.parameters, Lux.testmode(train_state.states))
            dummy_state_batch = rand(Float32, state_dim, batch_size) |> exec_dev
            c_batch = @compile model(dummy_state_batch, train_state.parameters, Lux.testmode(train_state.states))
            c_act, c_batch
        end

        compiled_soft_update = @compile soft_update(target_ps, train_state.parameters, tau)
        
        # 3. 初始化 PER Buffer 和 内置环境
        buffer = PrioritizedReplayBuffer(state_dim, 1024*8; n_step=n_step, gamma=gamma)
        
        env = CartPoleEnv() # 实例化内置环境
        reset!(env)
        # 获取初始状态并确保转换为 Float32 匹配模型要求
        current_state = Float32.(state(env)) 
        
        loss = 0.0f0
        episode_reward = 0.0f0
        episode_count = 0
        episode_steps = 0
        recent_rewards = Float32[]

        # 训练日志
        loss_history = Float32[]
        reward_history = Float32[]
        avg_reward_history = Float32[]
        episode_length_history = Int[]
        td_error_history = Float32[]
        train_step_count = 0

        @printf "[Info] Starting CartPole Training via ReinforcementLearning.jl...\n"
        @printf "[Info] Hyperparams: lr=1e-4, batch=%d, n_step=%d, gamma=%.2f, tau=%.3f, atoms=%d\n" batch_size n_step gamma tau num_atoms
        @printf "[Info] Buffer capacity: %d, training starts after: %d samples\n" 1024*8 max(batch_size, 500)
        
        for step in 1:steps
            # --- 动作选择 (使用 XLA 加速) ---
            state_tensor = reshape(current_state, state_dim, 1) |> exec_dev
            probs, _ = compiled_act(state_tensor, train_state.parameters, train_state.states)
            probs_cpu = probs |> cdev
            expected_q = vec(sum(probs_cpu[:, :, 1] .* support, dims=1))
            
            # Lux/Reactant 网络输出的最大索引为 1 或 2，刚好对应 RL.jl 的默认动作空间
            action = argmax(expected_q) 
            
            # --- 与环境交互 (RL.jl API) ---
            act!(env, action) # 执行动作更新环境状态
            
            next_state = Float32.(state(env))
            r = Float32(reward(env))
            done = is_terminated(env)
            
            episode_reward += r
            episode_steps += 1
            
            # 手动截断：防止策略过好导致无限推车，最多 max_episode_steps (通常为 200)
            truncate = episode_steps >= max_episode_steps
            done_or_trunc = done || truncate
            
            # 存入经验回放池：只传真正的 termination，truncation 仍需 bootstrap
            push!(buffer, current_state, action, r, next_state, done; truncated=truncate)
            
            if done_or_trunc
                episode_count += 1
                push!(recent_rewards, episode_reward)
                push!(reward_history, episode_reward)
                push!(episode_length_history, episode_steps)
                if length(recent_rewards) > 10
                    popfirst!(recent_rewards)
                end
                avg_rew = mean(recent_rewards)
                push!(avg_reward_history, avg_rew)

                if episode_count % 10 == 0
                    @printf "Step: %5d | Episode: %4d | EpLen: %3d | Reward: %5.1f | Avg(10): %5.1f | Loss: %.4f | Buffer: %d\n" step episode_count episode_steps episode_reward avg_rew loss buffer.tree.size
                end

                reset!(env)
                current_state = Float32.(state(env))
                episode_reward = 0.0f0
                episode_steps = 0
            else
                current_state = next_state
            end
            
            # --- 训练更新阶段 ---
            # 等待 Buffer 填入至少 500 条数据后开始训练
            if buffer.tree.size > max(batch_size, 500)
                batch, tree_indices, is_weights = sample(buffer, batch_size)
                states_cpu, actions_cpu, rewards_cpu, next_states_cpu, dones_cpu, n_steps_used = batch
                
                next_states_exec = next_states_cpu |> exec_dev

                next_probs_online, _ = compiled_batch_forward(next_states_exec, train_state.parameters, train_state.states)
                next_probs_online_cpu = next_probs_online |> cdev
                expected_q_online = dropdims(sum(next_probs_online_cpu .* reshape(support, :, 1, 1), dims=1), dims=1)
                best_next_actions = [argmax(expected_q_online[:, b]) for b in 1:batch_size]
                
                next_probs_target, _ = compiled_batch_forward(next_states_exec, target_ps, target_st)
                next_probs_target_cpu = next_probs_target |> cdev
                
                best_next_probs_cpu = zeros(Float32, num_atoms, batch_size)
                for b in 1:batch_size
                    best_next_probs_cpu[:, b] .= next_probs_target_cpu[:, best_next_actions[b], b]
                end
                
                projected_target_cpu = project_distribution(best_next_probs_cpu, rewards_cpu, dones_cpu, n_steps_used, support, gamma, v_min, v_max, num_atoms)

                actions_onehot_cpu = Float32.(onehotbatch(actions_cpu, 1:num_actions))
                
                # 确保所有送入的数据都是 Float32
                train_data = (states_cpu, actions_onehot_cpu, projected_target_cpu, is_weights) |> exec_dev
                
                (_, loss_tensor, stats, train_state) = Lux.Training.single_train_step!(
                    AutoEnzyme(), rl_loss_fn, train_data, train_state; return_gradients=Val(false)
                )
                
                loss = Float32((loss_tensor |> cdev)[])
                td_errors_cpu = vec(stats.td_errors |> cdev)
                update_priorities!(buffer, tree_indices, td_errors_cpu)
                target_ps = compiled_soft_update(target_ps, train_state.parameters, tau)
                target_st = Lux.testmode(train_state.states)

                train_step_count += 1
                push!(loss_history, loss)
                push!(td_error_history, mean(td_errors_cpu))
            end
            if step % 50 == 0
                # 1. 检查 CPU 内存 (获取系统空闲内存，单位 MB)
                free_mem_mb = Sys.free_memory() / (1024^2)
                
                # 2. 检查 GPU 显存 (如果你有 NVIDIA GPU)
                if CUDA.functional()
                    mem_info = CUDA.memory_info()
                    free_vram_mb = mem_info[1] / (1024^2)
                    total_vram_mb = mem_info[2] / (1024^2)
                    used_vram_mb = total_vram_mb - free_vram_mb
                    
                    @printf "[MemLog] Step %d | CPU Free: %.1f MB | GPU Used: %.1f / %.1f MB\n" step free_mem_mb used_vram_mb total_vram_mb
                else
                    @printf "[MemLog] Step %d | CPU Free: %.1f MB\n" step free_mem_mb
                end
            end
        end

        @printf "\n[Info] Training Finished!\n"
        @printf "[Info] Total episodes: %d, Total train steps: %d\n" episode_count train_step_count
        if !isempty(recent_rewards)
            @printf "[Info] Final Avg Reward (last 10): %.1f\n" mean(recent_rewards)
            @printf "[Info] Best Episode Reward: %.1f\n" maximum(reward_history)
        end

        history = (
            loss = loss_history,
            reward = reward_history,
            avg_reward = avg_reward_history,
            episode_length = episode_length_history,
            td_error = td_error_history,
        )
        return train_state, history
    end
end

# ╔═╡ 03256e80-d7e8-4941-8d55-1d6b95d1ebdd
final_state, train_history = abspath(PROGRAM_FILE) == @__FILE__ ?
    train_cartpole_rljl(steps=2000) : (nothing, nothing)

# ╔═╡ a1b2c3d4-e5f6-7890-abcd-ef1234567890
# plot_training_curves
begin
    if train_history !== nothing
        p1 = plot(train_history.loss, title="Training Loss", xlabel="Train Step", ylabel="Loss",
        legend=false, lw=1, alpha=0.3, color=:blue, label="raw")
    if length(train_history.loss) > 50
        window = min(50, length(train_history.loss) ÷ 5)
        smoothed_loss = [mean(train_history.loss[max(1,i-window):i]) for i in 1:length(train_history.loss)]
        plot!(p1, smoothed_loss, lw=2, color=:red, label="smoothed")
    end

    p2 = plot(train_history.reward, title="Episode Reward", xlabel="Episode", ylabel="Reward",
        legend=:bottomright, lw=1, alpha=0.3, color=:green, label="per episode")
    plot!(p2, train_history.avg_reward, lw=2, color=:darkgreen, label="avg (last 10)")
    hline!(p2, [200.0], ls=:dash, color=:gray, label="max (200)")

    p3 = plot(train_history.episode_length, title="Episode Length", xlabel="Episode", ylabel="Steps",
        legend=false, lw=1, alpha=0.5, color=:purple)

    p4 = plot(train_history.td_error, title="Mean TD Error", xlabel="Train Step", ylabel="TD Error",
        legend=false, lw=1, alpha=0.3, color=:orange)
    if length(train_history.td_error) > 50
        window = min(50, length(train_history.td_error) ÷ 5)
        smoothed_td = [mean(train_history.td_error[max(1,i-window):i]) for i in 1:length(train_history.td_error)]
        plot!(p4, smoothed_td, lw=2, color=:red)
    end

        plot(p1, p2, p3, p4, layout=(2, 2), size=(900, 600), margin=5Plots.mm)
    end
end

# ╔═╡ cfd397db-1cde-4040-91b3-b516a9748219
# 评估 CartPole Rainbow 模型
begin
    function evaluate_cartpole_rainbow(train_state; 
        state_dim = 4, 
        num_actions = 2, 
        num_atoms = 51,
        v_min = 0.0f0, 
        v_max = 200.0f0, 
        test_episodes = 10,
        max_test_steps = 500
    )
        @printf "[Info] Starting Evaluation for %d episodes...\n" test_episodes
        
        cdev = cpu_device()
        exec_dev = reactant_device(; force=true)
        support = collect(range(v_min, v_max, length=num_atoms))
        
        # 1. 编译专用于测试的前向传播 (使用 Lux.testmode)
        compiled_test_act = begin
            dummy_state = rand(Float32, state_dim, 1) |> exec_dev
            # 注意：Lux.testmode 会尝试关闭 Dropout 等训练特定的行为
            @compile train_state.model(dummy_state, train_state.parameters, Lux.testmode(train_state.states))
        end
        
        env = CartPoleEnv()
        episode_rewards = Float32[]
        
        for ep in 1:test_episodes
            reset!(env)
            current_state = Float32.(state(env))
            ep_reward = 0.0f0
            
            for step in 1:max_test_steps
                # --- 动作选择 (贪婪策略) ---
                state_tensor = reshape(current_state, state_dim, 1) |> exec_dev
                probs, _ = compiled_test_act(state_tensor, train_state.parameters, Lux.testmode(train_state.states))
                probs_cpu = probs |> cdev
                
                # 计算期望 Q 值
                expected_q = vec(sum(probs_cpu[:, :, 1] .* support, dims=1))
                action = argmax(expected_q)
                
                # --- 环境步进 ---
                act!(env, action)
                ep_reward += Float32(reward(env))
                
                if is_terminated(env)
                    break
                end
                current_state = Float32.(state(env))
            end
            
            push!(episode_rewards, ep_reward)
            @printf "Test Episode: %2d | Reward: %5.1f\n" ep ep_reward
        end
        
        # 2. 打印统计信息
        avg_reward = mean(episode_rewards)
        std_reward = std(episode_rewards; corrected=false)
        max_reward = maximum(episode_rewards)
        min_reward = minimum(episode_rewards)
        
        @printf "\n================ Evaluation Stats ================\n"
        @printf "Average Reward : %8.2f ± %.2f\n" avg_reward std_reward
        @printf "Max Reward     : %8.2f\n" max_reward
        @printf "Min Reward     : %8.2f\n" min_reward
        @printf "==================================================\n"
        
        return episode_rewards
    end

    # 运行评估，传入之前训练得到的 final_state
    # 注意：CartPole-v0 满分通常是 200，CartPole-v1 是 500
    test_rewards = final_state === nothing ? nothing :
        evaluate_cartpole_rainbow(final_state; test_episodes=10, max_test_steps=500)
end

# ╔═╡ fb2a8269-9c0a-4264-b9a0-2b5dadf5b6c4
#=╠═╡
begin
    import Pkg
    Pkg.activate() # 括号内留空，默认就是激活当前的 Julia 主环境
end
  ╠═╡ =#

# ╔═╡ 8e2ff079-8a9e-450e-bdf2-feed061c9790
# ╠═╡ disabled = true
#=╠═╡
begin
    import Pkg

    Pkg.add("Lux")

    Pkg.add(Pkg.PackageSpec(
        url = "https://github.com/LuxDL/Lux.jl.git",
        subdir = "lib/WeightInitializers",
        rev = "5a3b485e4acfa21c654f6965678a951a0d1e56b7",
    ))
end
  ╠═╡ =#

# ╔═╡ 44baf853-13b4-43c6-bfee-da961394780a
# ╠═╡ disabled = true
#=╠═╡
begin
    import Pkg

    Pkg.add("Lux")

    Pkg.add(Pkg.PackageSpec(
        url = "https://github.com/LuxDL/Lux.jl.git",
        subdir = "lib/WeightInitializers",
        rev = "main",
    ))
end
  ╠═╡ =#

# ╔═╡ Cell order:
# ╠═d0e41e82-930d-4b6d-9511-1a4482dfaff0
# ╠═fb2a8269-9c0a-4264-b9a0-2b5dadf5b6c4
# ╠═44baf853-13b4-43c6-bfee-da961394780a
# ╠═8e2ff079-8a9e-450e-bdf2-feed061c9790
# ╠═673ee1d2-f8dc-4343-a0c3-01c66b0dc570
# ╠═b12ae447-0f14-40e7-99fc-049496a82416
# ╠═f4c3fe00-5095-450b-96af-3c91c5efe3db
# ╠═d06cf8e2-0087-4907-a907-4240279bd16e
# ╠═a5739c5d-ba03-41da-a950-fc2773abaa71
# ╠═d5c85ce3-81d4-4aca-8a7c-9fc510c89758
# ╠═5ea56e9b-d0c5-480c-b147-1fa13911e528
# ╠═f63a3b41-d97e-4334-bb2d-f628d1020a4a
# ╠═5a03870f-9a7f-4cba-ab62-f9d3b3cc6238
# ╠═79c2260a-0146-4be9-aaff-febcdba68b18
# ╠═557ff3f8-351e-4948-9a85-82c121633ad9
# ╠═df7bb386-f3eb-42ec-b7d7-74a579ca9a18
# ╠═2e7647de-9e24-4f01-84be-df6386e29438
# ╠═03256e80-d7e8-4941-8d55-1d6b95d1ebdd
# ╠═a1b2c3d4-e5f6-7890-abcd-ef1234567890
# ╠═cfd397db-1cde-4040-91b3-b516a9748219
