### A Pluto.jl notebook ###
# v0.20.26

using Markdown
using InteractiveUtils

# ╔═╡ fb2a8269-9c0a-4264-b9a0-2b5dadf5b6c4
begin
    import Pkg
    Pkg.activate() # 括号内留空，默认就是激活当前的 Julia 主环境
end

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
    # 设置 XLA 参数，开启 cuBLASLt 和编译图导出
    XLA_FLAGS = get(ENV, "XLA_FLAGS", "")
    dump_dir = joinpath(@__DIR__, "reactant_dump")
    mkpath(dump_dir)
    # ENV["XLA_FLAGS"] = "$(XLA_FLAGS) --xla_gpu_enable_cublaslt=true --xla_dump_to=$dump_dir --xla_dump_hlo_as_html"
    # ENV["XLA_FLAGS"] = "$(XLA_FLAGS) --xla_dump_to=$dump_dir --xla_dump_hlo_as_html"
	ENV["XLA_FLAGS"] = "$(XLA_FLAGS) --xla_gpu_enable_cublaslt=false --xla_gpu_autotune_level=0 --xla_dump_to=$dump_dir --xla_dump_hlo_as_html"
end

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

# ╔═╡ f4c3fe00-5095-450b-96af-3c91c5efe3db
Reactant.set_default_backend("cpu")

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
            break # 直接跳出循环，无需在这里定义新变量
        end
        
        # 向下搜索
        if value <= st.tree[left_child_idx]
            parent_idx = left_child_idx
        else
            value -= st.tree[left_child_idx]
            parent_idx = right_child_idx
        end
    end
    
    # 跳出循环后，此时的 parent_idx 即为到达的叶子节点索引
    leaf_idx = parent_idx 
    data_idx = leaf_idx - st.capacity + 1
    return leaf_idx, data_idx, st.tree[leaf_idx]
end

total_priority(st::SumTree) = st.tree[1]
end

# ╔═╡ 5ea56e9b-d0c5-480c-b147-1fa13911e528
begin

# 1.2 Prioritized Experience Replay 伴随 N-step 逻辑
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
    n_step_buffer::Vector{Any} # 暂存最近的 n 步
    
    # 存储的数据
    states::Matrix{Float32}
    actions::Vector{Int}
    rewards::Vector{Float32}
    next_states::Matrix{Float32}
    dones::Vector{Bool}
end

function PrioritizedReplayBuffer(state_dim::Int, capacity::Int; alpha=0.6f0, beta=0.4f0, beta_inc=1f-5, n_step=3, gamma=0.99f0)
    tree = SumTree(capacity)
    return PrioritizedReplayBuffer(
        capacity, tree, alpha, beta, beta_inc, 1.0f0,
        n_step, gamma, [],
        zeros(Float32, state_dim, capacity), zeros(Int, capacity), zeros(Float32, capacity), zeros(Float32, state_dim, capacity), zeros(Bool, capacity)
    )
end

function _store_transition!(per::PrioritizedReplayBuffer, s, a, r, s_next, d)
    idx = per.tree.data_pointer
    per.states[:, idx] .= s
    per.actions[idx] = a
    per.rewards[idx] = r
    per.next_states[:, idx] .= s_next
    per.dones[idx] = d
    
    # 赋予最大优先级以保证至少被采样一次
    priority = (per.max_priority) ^ per.alpha
    add!(per.tree, priority)
end

function Base.push!(per::PrioritizedReplayBuffer, s, a, r, s_next, d)
    push!(per.n_step_buffer, (s, a, r, s_next, d))
    
    if length(per.n_step_buffer) >= per.n_step
        _push_n_step_transition!(per)
    end
    
    # 如果回合结束，清空队列中剩余的 transition
    if d
        while length(per.n_step_buffer) > 0
            _push_n_step_transition!(per)
        end
    end
end

function _push_n_step_transition!(per::PrioritizedReplayBuffer)
    s_0, a_0, _, _, _ = per.n_step_buffer[1]
    _, _, _, s_n, d_n = per.n_step_buffer[end]
    
    # 计算 n-step discounted reward
    R = 0.0f0
    for (i, transition) in enumerate(per.n_step_buffer)
        _, _, r_i, _, _ = transition
        R += r_i * (per.gamma ^ (i - 1))
    end
    
    _store_transition!(per, s_0, a_0, R, s_n, d_n)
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
        per.dones[data_indices]
    ), tree_indices, weights
end

function update_priorities!(per::PrioritizedReplayBuffer, tree_indices::Vector{Int}, td_errors::Vector{Float32})
    priorities = (abs.(td_errors) .+ 1f-5) .^ per.alpha
    for (i, tree_idx) in enumerate(tree_indices)
        update!(per.tree, tree_idx, priorities[i])
        per.max_priority = max(per.max_priority, priorities[i])
    end
end
end

# ╔═╡ f63a3b41-d97e-4334-bb2d-f628d1020a4a
# network_definition
begin
    struct NoisyDense <: Lux.AbstractLuxLayer
        in_dims::Int
        out_dims::Int
        init_sigma::Float32
    end
    NoisyDense(in, out; sigma=0.5f0) = NoisyDense(in, out, Float32(sigma))
    
	function Lux.initialparameters(rng::AbstractRNG, l::NoisyDense)
	    # 将维度转换为 Float32，防止 sqrt 产生 Float64
	    in_d_f32 = Float32(l.in_dims)
	    mu_init = 1.0f0 / sqrt(in_d_f32)
	    init_s = l.init_sigma / sqrt(in_d_f32)
	    
	    return (
	        # 强制所有生成的张量都是 Float32
	        mu_w = rand(rng, Float32, l.out_dims, l.in_dims) .* (2.0f0 * mu_init) .- mu_init,
	        sigma_w = fill(init_s, l.out_dims, l.in_dims),
	        mu_b = rand(rng, Float32, l.out_dims) .* (2.0f0 * mu_init) .- mu_init,
	        sigma_b = fill(init_s, l.out_dims)
	    )
	end
    
    Lux.initialstates(rng::AbstractRNG, l::NoisyDense) = NamedTuple()
    
    # 纯函数式的分解噪声
    function factorized_noise(dim::Int)
        # Reactant 可以正确编译并处理这种基于类型的 randn
        x = randn(Float32, dim)
        return sign.(x) .* sqrt.(abs.(x))
    end
    
    function (l::NoisyDense)(x::AbstractArray, ps, st::NamedTuple)
        eps_i = factorized_noise(l.in_dims)
        eps_j = factorized_noise(l.out_dims)
        W = ps.mu_w .+ ps.sigma_w .* (eps_j * eps_i')
        b = ps.mu_b .+ ps.sigma_b .* eps_j
        return W * x .+ b, st
    end
    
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
    # [直接复用你原来的 project_distribution 函数，保持在 CPU 运行]
    function project_distribution(next_dist, rewards, dones, support, gamma::Float32, n_step::Int, v_min::Float32, v_max::Float32, num_atoms::Int)
        batch_size = length(rewards)
        delta_z = (v_max - v_min) / (num_atoms - 1)
        proj_dist = zeros(Float32, num_atoms, batch_size)
        gamma_n = gamma ^ n_step
        
        for b in 1:batch_size
            for i in 1:num_atoms
                Tz = dones[b] ? rewards[b] : rewards[b] + gamma_n * support[i]
                Tz = clamp(Tz, v_min, v_max)
                b_idx = (Tz - v_min) / delta_z
                l, u = floor(Int, b_idx), ceil(Int, b_idx)
                prob = dones[b] ? (i == 1 ? 1.0f0 : 0.0f0) : next_dist[i, b]
                if u == l
                    proj_dist[l + 1, b] += prob
                else
                    proj_dist[l + 1, b] += prob * (u - b_idx)
                    proj_dist[u + 1, b] += prob * (b_idx - l)
                end
            end
        end
        return proj_dist
    end
    
    # 【修改后】适配 Reactant 和 Enzyme 的全向量化纯数学 Loss
    function rl_loss_fn(model, ps, st, data)
        # 接收从 CPU 传来的张量数据
        states, actions_onehot, projected_target, is_weights = data
        
        # 前向传播: [atoms, actions, batch]
        curr_probs, st = model(states, ps, st)
        
        # XLA 友好的动作选择（避免使用 size(x)... 以防止元组解包时的类型丢失）
        # actions_onehot: [actions, batch] -> [1, actions, batch]
        mask = reshape(actions_onehot, 1, size(actions_onehot, 1), size(actions_onehot, 2))
        
        # 提取当前采取动作的概率分布: [atoms, batch]
        action_probs = dropdims(sum(curr_probs .* mask, dims=2), dims=2)
        
        # 【关键修改】：使用纯矩阵运算替代 for 循环，大幅优化 XLA 图编译
        # sum(..., dims=1) 后形状为 [1, batch], vec 后形状为 [batch]
        elementwise_loss = vec(sum(-projected_target .* log.(action_probs .+ 1f-8), dims=1))
        
        # is_weights 形状为 [batch], elementwise_loss 形状为 [batch]
        loss = mean(is_weights .* elementwise_loss)
        
        # 将 TD Error 放入 stats 返回
        stats = (td_errors = abs.(elementwise_loss), )
        
        return loss, st, stats
    end
end

# ╔═╡ 557ff3f8-351e-4948-9a85-82c121633ad9
# train_loop
begin
    soft_update!(target, online, tau) = fmap((t, o) -> tau * o + (1 - tau) * t, target, online)

    function reactant_gpu_available()
        probe_code = """
        using LuxCUDA
        using Reactant
        rand(Float32, 1, 1) |> reactant_device(; force=true)
        """

        cmd = `$(Base.julia_cmd()) --startup-file=no --history-file=no -e $probe_code`
        proc = run(pipeline(ignorestatus(cmd), stdout=devnull, stderr=devnull))
        return true
        return proc.exitcode == 0
    end

    function select_training_backend(backend::Symbol)
        if backend == :auto
            if reactant_gpu_available()
                return :reactant
            end

            @warn "Reactant GPU array transfer crashes on this host; falling back to CPU"
            return :cpu
        end

        backend in (:reactant, :cpu) && return backend
        throw(ArgumentError("Unsupported backend: $backend"))
    end
    
    function train_rainbow_model(;
        state_dim = 4, num_actions = 2, num_atoms = 51,
        v_min = -10.0f0, v_max = 10.0f0, gamma = 0.99f0,
        n_step = 3, batch_size = 32, tau = 0.005f0, steps = 2000,
        backend::Symbol = :auto
    )
        backend = select_training_backend(backend)
        cdev = cpu_device()
        exec_dev = backend === :reactant ? reactant_device(; force=true) : cdev
        rng = Random.default_rng()
        support = collect(range(v_min, v_max, length=num_atoms))
        
        # 1. 初始化模型
        model = RainbowNet(state_dim, num_actions; num_atoms=num_atoms)
        
        ps, st = Lux.setup(rng, model)
        if backend === :reactant
            ps = ps |> exec_dev
            st = st |> exec_dev
        end
        
        # 目标网络基于已在设备上的参数进行深拷贝
        target_ps = deepcopy(ps)
        target_st = deepcopy(st)
        
        opt = Optimisers.Adam(1e-4)
        
        # 【修复重点】：使用已经是设备张量的 ps 和 st 构建 TrainState
        # 此时 TrainState 会自动在设备上原生初始化 Adam 的动量等状态
        train_state = Lux.Training.TrainState(model, ps, st, opt)
        
        # 【修改点 1】：分别编译 Batch=1 和 Batch=32 的前向传播
        compiled_act, compiled_batch_forward = if backend === :reactant
            @printf "[Info] Compiling Forward Passes...\n"
            
            # 1. 动作选择专用 (Batch Size = 1)
            dummy_state_single = rand(Float32, state_dim, 1) |> exec_dev
            c_act = @compile model(dummy_state_single, train_state.parameters, Lux.testmode(train_state.states))
            
            # 2. 训练阶段目标计算专用 (Batch Size = batch_size)
            dummy_state_batch = rand(Float32, state_dim, batch_size) |> exec_dev
            c_batch = @compile model(dummy_state_batch, train_state.parameters, Lux.testmode(train_state.states))
            
            c_act, c_batch
        else
            ((x, p, s) -> model(x, p, s), (x, p, s) -> model(x, p, s))
        end
        
        buffer = PrioritizedReplayBuffer(state_dim, 1024; n_step=n_step, gamma=gamma)
        state = rand(Float32, state_dim)
        loss = 0.0f0 # 提前初始化 loss 变量以避免打印时报错
        
        @printf "[Info] Starting Training Loop...\n"
        for step in 1:steps
            # --- 动作选择 (XLA 加速) ---
            state_tensor = reshape(state, state_dim, 1)
            if backend === :reactant
                state_tensor = state_tensor |> exec_dev
            end
            
            # 【修改点 2】：这里使用 compiled_act
            probs, _ = compiled_act(state_tensor, train_state.parameters, train_state.states)
            
            probs_cpu = backend === :reactant ? (probs |> cdev) : probs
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
                states_cpu, actions_cpu, rewards_cpu, next_states_cpu, dones_cpu = batch
                
                # 2. Target 计算 (分离策略)
                next_states_exec = backend === :reactant ? (next_states_cpu |> exec_dev) : next_states_cpu
                
                # 【修改点 3】：这里使用 compiled_batch_forward
                next_probs_online, _ = compiled_batch_forward(next_states_exec, train_state.parameters, train_state.states)
                next_probs_online_cpu = backend === :reactant ? (next_probs_online |> cdev) : next_probs_online
                expected_q_online = dropdims(sum(next_probs_online_cpu .* reshape(support, :, 1, 1), dims=1), dims=1)
                best_next_actions = [argmax(expected_q_online[:, b]) for b in 1:batch_size]
                
                # 【修改点 4】：这里使用 compiled_batch_forward
                next_probs_target, _ = compiled_batch_forward(next_states_exec, target_ps, target_st)
                next_probs_target_cpu = backend === :reactant ? (next_probs_target |> cdev) : next_probs_target
                
                best_next_probs_cpu = zeros(Float32, num_atoms, batch_size)
                for b in 1:batch_size
                    best_next_probs_cpu[:, b] .= next_probs_target_cpu[:, best_next_actions[b], b]
                end
                
                # CPU 执行不可微分的 C51 投影
                projected_target_cpu = project_distribution(best_next_probs_cpu, rewards_cpu, dones_cpu, support, gamma, n_step, v_min, v_max, num_atoms)
                
                # 3. 数据打包并进行单步更新
                   # 3. 数据打包并进行单步更新
                # 【关键修改】：强制转换为 Float32，消除 Reactant 内部 Bool*Float32 的广播 Bug
                actions_onehot_cpu = Float32.(onehotbatch(actions_cpu, 1:num_actions))
                
                train_data = (states_cpu, actions_onehot_cpu, projected_target_cpu, is_weights)
                if backend === :reactant
                    train_data = train_data |> exec_dev
                end
                
                # 使用 Enzyme 自动求导并更新 TrainState
                (_, loss_tensor, stats, train_state) = Lux.Training.single_train_step!(
                    AutoEnzyme(), rl_loss_fn, train_data, train_state; return_gradients=Val(false)
                )
                
                loss = backend === :reactant ? (loss_tensor |> cdev) : loss_tensor
                
                # 4. 取回 TD Error 并更新 PER (CPU)
                td_errors_cpu = backend === :reactant ? (stats.td_errors |> cdev) : stats.td_errors
                update_priorities!(buffer, tree_indices, td_errors_cpu)
                
                # 5. 软更新 Target 网络
                target_ps = soft_update!(target_ps, train_state.parameters, tau)
            end
            
            if step % 500 == 0
                @printf "Step: %4d | Buffer Size: %4d | loss: %.4f\n" step buffer.tree.size loss
            end
        end
        return train_state
    end
end

# ╔═╡ df7bb386-f3eb-42ec-b7d7-74a579ca9a18
# run_main
train_rainbow_model()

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
# ╠═557ff3f8-351e-4948-9a85-82c121633ad9
# ╠═df7bb386-f3eb-42ec-b7d7-74a579ca9a18
