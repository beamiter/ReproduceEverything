# 强化学习面试题库（基于代码仓库）

> 说明：文中独立算法文件名是已删除的旧 Pluto notebook 名称，仅用于保留讲解上下文；所有可运行实现现位于 `rl_final.jl`。

---

## 一、基础概念与表格方法（q_learning.jl, sarsa.jl）

### 1. Q-Learning vs SARSA 的核心区别
**Q:** Q-Learning 和 SARSA 的更新公式有什么区别？为什么说一个是 on-policy，一个是 off-policy？

**A:** 代码中（`q_learning.jl`）仅有一行之差：
- **Q-Learning（off-policy）**: `Q(s,a) += α * (r + γ * max_a' Q(s',a') - Q(s,a))` — 用 `maximum(next_q_vals)` 即贪心策略估计未来价值
- **SARSA（on-policy）**: `Q(s,a) += α * (r + γ * Q(s',a') - Q(s,a))` — 用实际采取的下一步动作 `a'` 估计未来价值

Q-Learning 的更新目标与行为策略无关（总取 max），所以是 off-policy；SARSA 使用行为策略实际选取的动作，更新目标依赖行为策略，所以是 on-policy。

### 2. ε-greedy 策略
**Q:** ε-greedy 策略如何平衡探索与利用？ε 应该如何变化？

**A:** 以概率 ε 随机选动作（探索），以 1-ε 选 Q 值最大的动作（利用）。仓库中 `dqn.jl` 的 ε 从 1.0 以 0.995 的乘法衰减降至 0.1，初期大量探索，后期主要利用。

### 3. 表格方法的局限
**Q:** 表格型 Q-Learning 存在什么问题？什么情况下必须使用函数逼近？

**A:** 状态空间大或连续时表格不可行（如 CartPole 的 4 维连续状态）。代码中 `q_learning.jl` 用 4×4 格子世界（16 个状态），而 `dqn.jl` 必须用神经网络处理 CartPole 的连续状态空间。

---

## 二、DQN 系列（dqn.jl → per_dueling_double_dqn.jl）

### 4. Experience Replay 的作用
**Q:** 为什么 DQN 需要 Experience Replay？它解决了什么问题？

**A:** 解决两个问题：
1. **打破时序相关性**：相邻 transition 高度相关，直接训练会导致过拟合局部经验
2. **提高数据利用率**：一个 transition 可被多次采样学习

代码中用 `CircularBuffer(1000)` 实现，容量满时自动淘汰最旧的数据。

### 5. Target Network 的必要性
**Q:** 为什么 DQN 需要 Target Network？不用会怎样？如何同步？

**A:** 若用同一个网络同时计算预测值和目标值，目标会随每次梯度更新而移动（"追赶移动的目标"），导致训练不稳定。代码中 `dqn.jl` 每 100 步通过 `Flux.loadmodel!` 做**硬更新**；`ddpg.jl` 用 `τ=0.005` 做**软更新**: `θ_target = τθ + (1-τ)θ_target`。

### 6. Double DQN 解决了什么？
**Q:** 标准 DQN 存在什么过估计问题？Double DQN 如何解决？

**A:** 标准 DQN 用 `max_a' Q_target(s', a')` 同时选择和评估动作，max 操作在有噪声的 Q 值上会系统性地过估计。代码 `double_dqn.jl` 的解决方式：
1. **在线网络选动作**: `best_actions = argmax(Q_online(s'))`
2. **目标网络评估**: `target = r + γ * Q_target(s')[best_actions]`

选择和评估解耦，降低过估计偏差。

### 7. Dueling DQN 的网络架构
**Q:** Dueling DQN 的网络结构是什么？为什么要分 V 和 A 两个流？为什么需要减去 A 的均值？

**A:** `dueling_dqn.jl` 中的 `DuelingNetwork`：
- **共享特征层**: 128 → 128 (relu)
- **Value 流**: 128 → 64 → 1（状态价值 V(s)）
- **Advantage 流**: 128 → 64 → 4（各动作优势 A(s,a)）
- **合并**: `Q(s,a) = V(s) + A(s,a) - mean(A)`

减均值是为了**可辨识性**（identifiability）：否则 V 和 A 可以互相补偿出相同的 Q，无法唯一分解。这种架构使网络能在不需要对每个动作都有经验的情况下，更好地学习状态价值。

### 8. NoisyNet
**Q:** NoisyNet 如何实现探索？相比 ε-greedy 有什么优势？

**A:** `noisy_dqn.jl` 中的 `NoisyDense` 层：权重 = `μ + σ * ε`，其中 μ 和 σ 是可学习参数，ε 是采样的随机噪声。使用**分解高斯噪声**（Factorized Gaussian）: `f(x) = sign(x) * √|x|`。

优势：
- 探索程度是**自适应的**（σ 会被学习）
- **状态依赖**的探索（不同状态不同程度的随机性）
- 不需要手动调 ε 的衰减策略

### 9. N-step DQN
**Q:** N-step 回报与 1-step 有什么区别？如何处理 episode 边界？

**A:** `nstep_dqn.jl` 使用 n=3 步回报：`G = r_t + γr_{t+1} + γ²r_{t+2} + γ³ * max Q_target(s_{t+3})`。用 `NStepBufferWrapper` 包装，内部用 deque 累积 n 步 transition，episode 结束时用实际步数 `γ^steps` 做折扣。N-step 回报在**偏差-方差权衡**中介于 MC（无偏高方差）和 1-step TD（有偏低方差）之间。

### 10. C51 分布式 DQN
**Q:** C51 为什么建模价值的分布而不是期望？投影算法是什么？

**A:** `distributional_dqn.jl` 用 51 个原子（atoms）在 [-10, 10] 上均匀分布，输出每个动作的**价值分布**而非标量 Q。

- 使用 **交叉熵损失**（而非 MSE）
- **投影算法**：Bellman 更新后的原子 `r + γ*z_j` 可能不落在固定支撑上，需要将概率质量按距离线性分配到最近的两个固定原子上
- 优势：捕获多模态回报分布，知道价值的不确定性，有更丰富的梯度信号

### 11. Prioritized Experience Replay（PER）
**Q:** PER 如何采样？为什么需要重要性采样（IS）权重？SumTree 的作用？

**A:** `per_dueling_double_dqn.jl`：
- **优先级** = `(|TD_error| + ε)^α`，α=0.6
- **SumTree**: 完全二叉树，叶子存优先级，内部节点存子树总和，实现 O(log n) 的优先级采样
- **分层采样**: 将总优先级分成 batch_size 段，每段内均匀采样，减少方差
- **IS 权重** = `(N * P(i))^(-β)`，β 从 0.4 退火到 1.0，校正非均匀采样的偏差
- 关键技巧：`Zygote.ignore()` 阻止梯度流过优先级计算

### 12. Warm-start 与初始化
**Q:** orthogonal 初始化和 warm-start 有什么作用？

**A:** `warm_start_dqn.jl`：
- **正交初始化**：保持梯度范数，防止梯度消失/爆炸。输出层缩放 0.01 使初始 Q 值接近零
- **Warm-start**: 先用随机策略填满 replay buffer（1000 条），再开始训练，确保首次梯度更新基于多样化的经验

---

## 三、策略梯度方法（reinforce.jl, policy_gradient.jl）

### 13. 策略梯度定理
**Q:** 策略梯度的核心公式是什么？为什么可以用 log 概率乘以回报来估计梯度？

**A:** 策略梯度定理：`∇J(θ) = E[∇log π(a|s) * G_t]`。`policy_gradient.jl` 直接实现为 `loss = -log(p[a]) * G`。它利用了 `∇π/π = ∇log π` 的恒等式，将期望回报的梯度转化为可采样估计的形式。

### 14. Baseline 与方差缩减
**Q:** REINFORCE 中的 baseline 是如何降低方差的？代码中用了什么 baseline？

**A:** `reinforce.jl` 用**回报归一化**（减均值除标准差）作为 baseline。这不引入偏差（因为 `E[∇log π * b] = 0` 当 b 与动作无关时），但能大幅降低方差。这是最简单的 baseline——比学习一个 value function 更简单，但效果有限。

### 15. Monte Carlo vs TD
**Q:** REINFORCE 用 MC 回报，A2C 用 TD/n-step，各有什么优劣？

**A:**
- **REINFORCE（MC）**: 无偏但高方差，需要完整 episode，适合短 episode
- **A2C（n-step TD）**: 有偏但低方差，不需要完整 episode，可以在线学习
- 代码中 `reinforce.jl` 等到 episode 结束才更新，`a2c.jl` 每 20 步就更新一次

---

## 四、Actor-Critic 方法（a2c.jl, ppo.jl, trpo.jl）

### 16. A2C 的架构设计
**Q:** A2C 的 Actor 和 Critic 为什么共享特征层？有什么优缺点？

**A:** `a2c.jl` 的 `ACNetwork` 用共享的 common trunk（4→128→64），然后分别接 actor head 和 critic head。
- **优点**: 共享特征学习，参数更少，训练更快
- **缺点**: 梯度冲突——actor 和 critic 的目标不同可能导致共享层的梯度方向矛盾
- 注意：`ppo.jl` 使用**独立的**actor 和 critic 网络，避免了这个问题

### 17. Advantage 的计算与梯度阻断
**Q:** A2C 中为什么要用 `Zygote.dropgrad(advantages)`？不用会怎样？

**A:** `a2c.jl` 中 actor loss = `-mean(log_probs .* Zygote.dropgrad(advantages))`。Advantage = return - V(s)，其中 V(s) 来自 critic。如果不阻断梯度，actor 的损失函数会通过 advantage 中的 V(s) 反向传播到 critic，导致 critic 被 actor 的目标影响，破坏训练稳定性。

### 18. 熵正则化
**Q:** A2C/PPO 中的熵 bonus 有什么作用？系数如何设置？

**A:** 熵 = `-Σ p(a) * log p(a)`，加入损失后鼓励策略保持随机性，防止过早收敛到次优确定性策略。`a2c.jl` 中总损失 = actor_loss + value_coef × critic_loss - entropy_coef × entropy。系数太大会阻碍收敛，太小则可能过早收敛。

### 19. GAE（广义优势估计）
**Q:** PPO 中的 GAE 是什么？λ 参数的作用？

**A:** `ppo.jl` 中的 `compute_gae` 函数实现 GAE(γ, λ)：
```
δ_t = r_t + γV(s_{t+1}) - V(s_t)      # TD error
A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
```
- λ=0 → 纯 TD（低方差高偏差）
- λ=1 → MC 回报（无偏高方差）
- λ=0.95（代码中的值）→ 平衡偏差与方差

### 20. PPO 的 Clipped Objective
**Q:** PPO 的截断替代目标函数是什么？ε=0.2 意味着什么？

**A:** `ppo.jl` 中的损失：`min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)`

- `ratio = π_new(a|s) / π_old(a|s)` 是新旧策略的概率比
- 当 A>0（好动作）时，ratio 最多到 1+ε=1.2（限制增大幅度）
- 当 A<0（坏动作）时，ratio 最多到 1-ε=0.8（限制减小幅度）
- 防止单次更新过大导致策略崩溃
- 多轮 mini-batch 更新（4 epochs, batch_size=64）利用同一批数据

### 21. PPO 的工程细节
**Q:** PPO 的 "implementation matters" 有哪些关键实践？

**A:** `ppo.jl` 包含多个工程最佳实践：
1. **正交初始化**: 隐藏层 std=√2，输出层 std=0.01
2. **tanh 激活**（非 relu）
3. **GAE** (λ=0.95)
4. **梯度范数裁剪**: `ClipNorm(0.5)`
5. **值函数裁剪**: 防止 critic 更新过大
6. **独立 actor/critic**: 避免梯度冲突

### 22. TRPO 的信赖域方法
**Q:** TRPO 如何保证策略更新在信赖域内？涉及哪些数学工具？

**A:** `trpo.jl` 是整个仓库最数学化的实现：
1. **目标**: 最大化替代优势 `mean(ratio * advantages)` 约束 `KL(π_old || π_new) ≤ δ` (δ=0.01)
2. **共轭梯度法**（10 次迭代）：求解 `F⁻¹g` 而不显式构建 Fisher 矩阵
3. **Fisher 向量积**（FVP）：用有限差分近似 `(∇KL(θ+εv) - ∇KL(θ))/ε + damping*v`
4. **回溯线搜索**（10 步，系数 0.8）：找到满足 KL 约束且改善目标的最大步长
5. **`Flux.destructure`**: 将模型参数展平为一维向量进行直接操作

### 23. PPO vs TRPO
**Q:** PPO 和 TRPO 的关系是什么？PPO 为什么更流行？

**A:** 两者都限制策略更新幅度，但方式不同：
- **TRPO**: 精确的 KL 约束，需要共轭梯度 + Fisher 矩阵 + 线搜索，实现复杂
- **PPO**: 用简单的 clip 近似信赖域，只需一阶优化器（Adam），实现简单且效果相当
- 代码量对比：`trpo.jl` 需要 conjugate_gradient、FVP、line search 等复杂组件；`ppo.jl` 只需 clip 操作

---

## 五、连续动作空间（ddpg.jl）

### 24. DDPG 的架构
**Q:** DDPG 如何处理连续动作空间？Actor 和 Critic 的输入输出分别是什么？

**A:** `ddpg.jl`（唯一处理连续动作的文件）：
- **Actor**: 状态 → `tanh` 输出 × max_action(=2.0)，直接输出确定性动作
- **Critic**: 接受 `[state; action]` 的拼接作为输入 → 输出标量 Q 值
- 不能用 argmax（动作空间连续），所以 actor 直接输出动作

### 25. OU 噪声 vs 高斯噪声
**Q:** DDPG 为什么用 Ornstein-Uhlenbeck 噪声而非简单高斯噪声？

**A:** `ddpg.jl` 中 `OUNoise`(θ=0.15, σ=0.2)：OU 噪声有**时间相关性**（均值回归过程），产生平滑的探索轨迹，更适合物理系统（如 Pendulum）。高斯白噪声每步独立，在连续控制中会导致抖动。

### 26. DDPG 的 Actor 更新
**Q:** DDPG 的 actor 是如何更新的？梯度如何流动？

**A:** Actor loss = `-mean(Q(s, Actor(s)))`。梯度链：
1. 对 actor 参数求导 → actor 输出变化 → Q 值变化
2. 需要 critic 作为可微的"评估器"，梯度穿过 critic 到达 actor
3. Critic 在此过程中**不被更新**（参数被冻结）

---

## 六、Off-Policy 修正（acer.jl, retrace.jl）

### 27. Retrace(λ) 算法
**Q:** Retrace 如何安全地使用 off-policy 数据？

**A:** `retrace.jl` 的递推公式：`Q_ret = r + γ * (c * Q_ret_next + (1-c) * V_next)`，其中 `c = min(1, ρ)`，ρ = π(a|s)/μ(a|s) 是重要性比率。`min(1, ρ)` 截断保证有界方差，不管行为策略 μ 与目标策略 π 差多远都安全收敛。

### 28. ACER 的复杂性
**Q:** ACER 相比 Retrace 增加了哪些组件？

**A:** `acer.jl` 在 Retrace 基础上增加：
1. **截断重要性采样**（c=1.0）+ **偏差修正项** `max(0, 1-c/ρ)`
2. **KL 信赖域惩罚**：约束策略不偏离 avg_actor 太远
3. **Polyak 平均策略**（avg_actor）：作为稳定的参考策略
4. **Episode 级别 replay**: 存储完整轨迹（非单步 transition），因为需要沿轨迹计算重要性比率
5. **replay_ratio=4**: 每个 on-policy 更新后做 4 次 off-policy 重放

---

## 七、RLHF 相关算法（grpo.jl, dpo.jl）

### 29. GRPO 的无 Critic 设计
**Q:** GRPO 如何在没有 Critic 的情况下估计优势？

**A:** `grpo.jl` 的核心创新：
- 对同一状态执行 `group_size=8` 次独立 rollout
- 每个 rollout 的总回报在组内归一化：`advantage = (reward - group_mean) / group_std`
- 组均值自然充当 baseline，无需学习价值函数
- 代价：需要 8× 的环境交互量
- 意义：这是 DeepSeek 等 LLM 训练中使用的方法，适合"评估容易、价值建模难"的场景

### 30. DPO 的偏好学习
**Q:** DPO 如何从偏好数据中直接优化策略？为什么需要参考策略？

**A:** `dpo.jl` 的损失函数：
```
loss = -mean(logsigmoid(β * (log π/ref_w - log π/ref_l)))
```
其中 w=chosen, l=rejected, β=0.1。

- **参考策略**（`ref_actor`）：`deepcopy` 初始策略并冻结，防止策略偏离太远（类似 KL 约束）
- **偏好对生成**：从同一状态执行两个动作，回报高的为 chosen，低的为 rejected
- **迭代同步**：每 5 轮 `sync_ref_actor!` 更新参考策略，防止参考过时
- 意义：DPO 原本为 LLM 的 RLHF 设计，此代码将其适配到简单 RL 环境，展示核心思想

---

## 八、横切面问题（跨算法共性）

### 31. 梯度阻断的三种方式
**Q:** 代码中出现了哪几种阻止梯度流动的方法？各在什么场景使用？

**A:**
1. **`Zygote.dropgrad(x)`**（`a2c.jl`）：将 x 视为常数，阻断流过 x 的梯度。用于 advantage 不影响 critic。
2. **`Zygote.ignore() do ... end`**（`per_dueling_double_dqn.jl`, `ddpg.jl`）：块内代码不参与梯度计算。用于提取 TD error 更新优先级。
3. **在梯度上下文外计算目标**：先算好 target 值，再传入梯度计算。最简单但需要仔细管理代码结构。

### 32. `Flux.@layer` 自定义层
**Q:** 如何在 Flux 中定义自定义层？`trainable` 参数的作用？

**A:** `Flux.@layer MyStruct` 让 Flux 能自动追踪结构体中的参数。`noisy_dqn.jl` 中 `@layer NoisyDense trainable=(W_mu, W_sigma, b_mu, b_sigma)` 只让 μ 和 σ 参与训练，噪声缓冲区 `eps_W, eps_b` 不被优化。

### 33. 探索策略的谱系
**Q:** 总结这些算法中使用的所有探索策略。

**A:**

| 方法 | 算法 | 特点 |
|------|------|------|
| ε-greedy + 衰减 | DQN 系列 | 简单、与状态无关 |
| 学习噪声 (NoisyNet) | noisy_dqn | 自适应、状态相关 |
| OU 过程 | DDPG | 时间相关、适合物理控制 |
| 熵正则化 | A2C/PPO | 软性鼓励随机 |
| 组采样 | GRPO | 通过多次采样实现探索 |

### 34. 价值函数的四种形式
**Q:** 仓库中出现了哪些不同类型的价值函数？

**A:**
1. **Q(s,a) 标量**（DQN 系列）：网络输出所有动作的 Q 值
2. **V(s) 状态价值**（A2C/PPO 的 critic）：网络输出一个标量
3. **每动作 Q(s,·) 向量**（Retrace/ACER）：类似 DQN 但用于 off-policy actor-critic
4. **无价值函数**（GRPO/DPO）：用组相对或偏好方式替代

### 35. 硬更新 vs 软更新
**Q:** Target network 的硬更新和软更新各有什么优缺点？

**A:**
- **硬更新**（`dqn.jl`, 每 100 步 `Flux.loadmodel!`）：简单直接，但目标值会突变
- **软更新**（`ddpg.jl`, `θ_target = τθ + (1-τ)θ_target`, τ=0.005）：目标值平滑变化，训练更稳定，但收敛可能更慢

---

## 九、高级综合题

### 36. 从 DQN 到 Rainbow 的改进组合
**Q:** 如果要实现 Rainbow DQN，这个仓库中已经有哪些组件？如何组合？

**A:** Rainbow 的 6 项改进在仓库中都有对应实现：
1. Double DQN ✅ (`double_dqn.jl`)
2. Dueling Network ✅ (`dueling_dqn.jl`)
3. PER ✅ (`per_dueling_double_dqn.jl`)
4. N-step 回报 ✅ (`nstep_dqn.jl`)
5. 分布式 DQN (C51) ✅ (`distributional_dqn.jl`)
6. NoisyNet ✅ (`noisy_dqn.jl`)

### 37. On/Off-Policy 的全谱
**Q:** 从纯 on-policy 到纯 off-policy，给这些算法排序并解释。

**A:**
```
纯 On-policy ←————————————————————→ 纯 Off-policy
SARSA → REINFORCE → A2C → PPO → TRPO → Retrace → ACER → DQN → DDPG
```
- SARSA/REINFORCE：严格使用当前策略的数据
- A2C/PPO/TRPO：收集一批数据后做有限次更新（近 on-policy）
- Retrace/ACER：有显式 off-policy 修正（重要性采样）
- DQN/DDPG：完全从 replay buffer 采样，使用 target network

### 38. GRPO vs PPO vs DPO 的对比
**Q:** 这三种都用于 LLM 对齐，它们的核心区别？

**A:**

| | PPO | GRPO | DPO |
|---|---|---|---|
| 需要 Critic | 是 | **否** | **否** |
| 需要奖励模型 | 是 | 是 | **否**（直接从偏好学） |
| 优势估计 | GAE | 组内归一化 | 隐式（偏好对） |
| 数据需求 | 在线采样 | 在线多次采样 | 偏好对数据 |
| 计算开销 | 中 | 高（group_size倍） | 低 |
