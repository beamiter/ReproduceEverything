# 从离线记录评估和改进策略

离线实验最容易混淆两个问题。**日志里的高分是否可信**，取决于动作如何采样、每个动作被试过几次，以及价值函数从哪里来。**策略执行时能否做到同样好**，还要拿独立的评价标准来检验。下面五个实验都给出可核对的答案。接口统一从 [JuliaFunRL](../rl/rl_final.jl) 导出。

| 实验 | 方法 | 检查方式 |
| --- | --- | --- |
| [提前兑现还是继续](off_policy_evaluation.jl) | IS、WIS、PDIS、WPDIS、DR、WDR | 枚举全部 64 份三回合日志，核对估计均值和误差 |
| [只抽过一次的大奖](batch_control.jl) | FQE、FQI、SPIBB、KL 正则化策略改进 | 比较同一份日志上的估值和真实环境回报 |
| [两个强度的控制信号](continuous_bcq.jl) | 连续动作 BCQ | 在同一批候选动作上分开测量择优和扰动的效果 |
| [从示范复制信号](continuous_imitation.jl) | 连续动作 SQIL、GAIL | 学习时不提供环境奖励，执行时测量与专家的动作误差 |
| [从真实状态开始模拟](mbpo.jl) | MBPO | 在留出数据上验证动力学，用真实环境检验控制代价 |

前三项只需要固定日志。第四项的 GAIL 需要从当前策略重新收集回合。第五项从固定真实回放启动模拟，策略每轮都会生成新的模拟经验。这些都是小型 CPU 实验，用于核对算法和接口，不能代表复杂环境中的性能。

## 运行方法

在仓库根目录执行以下命令。示例在本地构造数据，包含数值断言。首次安装需下载依赖。[运行记录](../evidence/rl-batch/results.txt)使用 Julia 1.12.6 和 Flux 0.16.10，浮点计算的末位可能随环境变化。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/off_policy_evaluation.jl
julia -O0 --startup-file=no --project=rl examples/batch_control.jl
julia -O0 --startup-file=no --project=rl examples/continuous_bcq.jl
julia -O0 --startup-file=no --project=rl examples/continuous_imitation.jl
julia -O0 --startup-file=no --project=rl examples/mbpo.jl
julia -O0 --startup-file=no --project=rl scripts/test_entry.jl rl/rl_final_test.jl
```

## 提前结束的回合怎么计权

[两阶段实验](off_policy_evaluation.jl)中，可以拿 2 分直接离开，或者先拿 1 分，下一步再从 4 分和 0 分两个动作中选一个。行为策略在每一步均匀随机选择。目标策略有 75% 的概率继续，继续后有 75% 的概率拿 4 分。折扣 γ 为 0.9。目标策略的期望回报可以直接算出。

```text
0.25 × 2 + 0.75 × (1 + 0.9 × 0.75 × 4) = 3.275
```

[off_policy_estimate](../rl/off_policy_evaluation.jl) 的前三个参数分别为即时奖励、目标策略给记录动作的概率、行为策略采样时给该动作的概率。矩阵按时间 × 回合排列。每列代表一个完整回合，`lengths` 指定有效步数，填充位可放 NaN。单回合也可以传入向量。使用前需确认行为策略可能采到目标策略的所有动作，只看已记录的动作无法验证这项条件。

在仓库根目录运行 `julia --project=rl`。下面有两个回合，第一列提前兑现，第二列继续后拿到 4 分。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL
r = [2 1; NaN 4]
target = [0.25 0.75; NaN 0.75]
behavior = [0.5 0.5; NaN 0.5]
opts = (;lengths=[1,2],discount=0.9)
weighted = off_policy_estimate(r,target,behavior;method=:wpdis,opts...)
@assert weighted.estimate ≈ 1.25 + 0.9*4*2.25/2.75
@assert weighted.ess[2] ≈ 2.75^2 / (0.5^2 + 2.25^2)
dr = off_policy_estimate(r,target,behavior;method=:dr,opts...,
                         q=[2 3.7; NaN 4],values=[3.275 3.275; NaN 3])
@assert dr.estimate ≈ 3.275
```

每一步的概率比等于目标概率除以行为概率。记 ρₜ 为截至第 t 步的概率比乘积。两条轨迹的第一步权重为 0.5 和 1.5，第二步变成 0.5 和 2.25。第一条轨迹已经结束，后续奖励为零，归一化分母仍保留它的 0.5。若直接从第二步分母中删除它，就相当于只在继续行动的轨迹上评价第二步。

| 参数 | 估计方式 |
| --- | --- |
| `:is` | 用整条轨迹的最终概率比乘以折扣回报，再对回合取平均 |
| `:wis` | 按最终概率比归一化后加权平均整条轨迹的回报 |
| `:pdis` | 每项奖励只乘上截至当前动作的概率比，再对回合取平均 |
| `:wpdis` | 分时间步归一化各回合的前缀概率比 |
| `:dr` | 用动作价值和状态价值作控制变量，权重取前缀概率比除以回合数 |
| `:wdr` | 对 DR 的前缀概率比分时间步归一化 |

双重稳健估计（DR）每步累加 `γ^(t−1) × [wₜ(rₜ−Qₜ) + wₜ₋₁ Vₜ]`，初始权重为回合数的倒数。`q` 提供所选动作的估值，`values` 提供行动前按目标策略求得的状态估值。两者应独立于被评价的日志拟合。函数在对数域累计概率比，对轨迹 IS 先合并权重与折扣的对数，避免折扣先下溢为零。`ess` 返回每步的有效样本量 `(Σρₜ)² / Σρₜ²`。权重全部为零时有效样本量为零。需要归一化的估计器在分母为零时抛出错误。

**估计误差从哪里来**。把提前兑现拆成两个等概率编号，加上两种继续结果，一共有四个等概率编号。每份日志包含三个独立回合，共有 4³ = 64 份等概率日志。为检验模型偏差，独立训练记录把 4 分记成 3 分，FQE 单独给出的起点估值为 2.76875。评估日志仍用真实奖励。

| 估计器 | 64 份日志的估计均值 | 相对真值 3.275 的均方根误差 |
| --- | ---: | ---: |
| IS | 3.275000 | 2.359069 |
| WIS | 2.856563 | 1.198230 |
| PDIS | 3.275000 | 2.111625 |
| WPDIS | 2.835701 | 1.273200 |
| DR | 3.275000 | 0.506250 |
| WDR | 3.145532 | 0.355083 |

在这批小样本中，归一化降低了均方根误差，也引入了偏差。DR 在有偏价值模型下仍得到正确的总体均值。把独立训练记录改回 4 分后，环境的每次转移和奖励都由所选动作确定，DR 和 WDR 对每份日志均得到 3.275。随机奖励或随机后继状态下，准确的平均价值也不能消除全部采样误差。

## 只抽过一次的大奖应该相信多少

[固定日志实验](batch_control.jl)包含 40 个回合、60 条转移。第一步有 20 次直接兑现 1 分，20 次以零奖励进入第二个状态。第二步的三个动作分别得到 2 分、1 分和一次偶然的 8 分，次数为 10、9、1。环境中第三个动作以 10% 的概率得 8 分，另有 90% 的概率得 −2 分，期望为 −1。训练时只看日志，真实概率只用于评分。

[表格数据接口](../rl/batch_control.jl) `TabularDataset(n_states,n_actions,transitions;discount=0.99)` 接收从 1 开始的整数状态和动作编号以及一步 `Transition`。每个状态至少要有一条记录。每个状态动作对按记录次数平均即时奖励和延续概率，终止样本也计入分母。终止后的状态编号可以用 0。未观测动作的 Q 记为 −∞，策略评估拒绝给它们分配正概率。各方法返回 `q`、`values`、`policy`、`iterations`、`residual` 和 `converged`。表格的行是动作，列是状态。

- `fitted_q_evaluation`（FQE）固定目标策略，用其后继动作概率加权 Q 值。这里的表格回归等同于对每组记录的 Bellman 目标取平均。
- `fitted_q_iteration`（FQI）用后继状态已观测动作的最大 Q 值更新，最终取贪心策略。
- `spibb`（Π_b-SPIBB）保持低计数动作的基线概率不变，把其余概率分配给高计数动作中价值最高者。设 `min_count=2` 时只观测过一次的大奖动作仍以 5% 的概率执行。若所有动作都低于阈值，该状态完全沿用基线。
- `kl_regularized_iteration` 在每个状态扣除策略相对参考分布的 KL 散度乘以温度 T。新策略概率正比于 `π_ref(a|s) × exp(Q(s,a)/T)`，参考概率为零的动作保持为零。温度越小越偏向高估值动作。用 FQE 重新评价返回策略，得到只计环境奖励的回报。

接着前面的 Julia 代码，在一个状态上就可以检查计数约束。

```julia
logdata = [Transition(1,1,2,0,true),Transition(1,1,2,0,true),
           Transition(1,2,1,0,true),Transition(1,2,1,0,true),
           Transition(1,3,8,0,true)]
batch = TabularDataset(1,3,logdata)
base = batch.counts ./ sum(batch.counts;dims=1)
@assert fitted_q_iteration(batch).policy[:,1] == [0,0,1]
constrained = spibb(batch,base;min_count=2)
@assert constrained.converged && constrained.policy[:,1] ≈ [0.8,0,0.2]
@assert only(fitted_q_evaluation(batch,constrained.policy).values) ≈ 3.2
```

完整两阶段实验取折扣 0.9，以每个状态的动作频率为基线和 KL 参考分布。第三列表示已到达第二个状态时抽取大奖的条件概率。

| 策略 | 继续概率 | 抽奖概率 | 同一日志上的 FQE | 真实起点回报 |
| --- | ---: | ---: | ---: | ---: |
| 日志基线 | 0.500000 | 0.050000 | 1.332500 | 1.130000 |
| FQI | 1.000000 | 1.000000 | 7.200000 | −0.900000 |
| SPIBB | 1.000000 | 0.050000 | 2.070000 | 1.665000 |
| KL，T = 0.25 | 1.000000 | 1.000000 | 7.200000 | −0.900000 |
| KL，T = 4 | 0.565793 | 0.208539 | 1.923701 | 0.967983 |

真实最优回报为 1.8。仅从一次大奖学习的策略在同一份数据上得分最高，执行时却亏损。SPIBB 的约束在这里限制了这种误差的影响。固定计数阈值本身不提供对任意环境的安全保证。

## 连续 BCQ 如何从候选动作中择优

[连续 BCQ](../rl/continuous_bcq.jl) 先学习给定状态下日志动作的分布，再允许策略小幅调整生成的候选动作。先准备五个独立网络，再交给 `ContinuousBCQAgent(encoder, decoder, actor, critic1, critic2; latent_dim=1)` 创建智能体。状态和动作矩阵每列一个样本，动作须先逐维缩放到 [−1,1]。编码器、扰动策略和两个 critic 读取状态与动作的纵向拼接，解码器读取状态与潜变量的拼接。

`continuous_bcq_update!` 用同一组更新前参数计算三类梯度，最后对扰动策略和两个 critic 的目标网络做软更新。

- 条件变分自编码器（VAE）的编码器先输出均值，再输出对数标准差。训练时通过重参数化采样，最小化动作重建均方误差与加权 KL 散度之和。KL 散度按样本和潜变量维度取平均，参照标准正态分布。
- 生成候选时将标准正态样本裁剪到 [−0.5,0.5]，由当前解码器生成动作。扰动量为 `φ tanh(actor(s,a))`，相加后裁剪到动作范围。策略通过最大化在线 Q₁ 训练，梯度不更新解码器。
- 非终止样本用目标策略扰动后继候选。每个候选先计算 `λ min(Q₁,Q₂) + (1−λ) max(Q₁,Q₂)`，再取候选间的最大值自举。默认 λ = 0.75。执行时 `continuous_bcq_action` 只按在线 Q₁ 择优。

[单步实验](continuous_bcq.jl) 的状态 s 为 ±1，奖励为 s·a。日志中 0.25s 和 0.65s 各占一半。用种子 4191 对 64 条记录做 400 次全批 Adam 更新，潜变量为一维，KL 权重为 0.005，φ = 0.07。学习率初始为 0.02，第 301 步将 VAE 学习率降到 0.003。

用种子 4192 对两个状态各采样 256 组，每组用 `continuous_bcq_candidates` 生成 16 个候选。原始候选按组内真实奖励最大值作对照，扰动后由在线 Q₁ 择优，再用真实奖励评分。脚本核对后者的平均奖励是否达到组内最优奖励的均值。

| 选法 | 原始候选 | 扰动后 |
| --- | ---: | ---: |
| 取第一个 | 0.256611 | 0.326341 |
| 取最优者 | 0.495120 | 0.565008 |

最大扰动为 0.069886，日志动作的最大 Q 误差为 1.79 × 10⁻⁷。择优和扰动都提高了回报，仍低于日志中较强动作的 0.65。扰动范围只约束生成动作的改变量，不能保证解码器覆盖全部日志动作。实验只有终止转移，未使用后继自举。

## 连续动作怎样从示范中学习

[单步实验](continuous_imitation.jl)中，信号 s 等概率取 −1 或 1，智能体输出 [−1,1] 内的一个连续动作，随后回合结束。专家总选 a = s。学习者从专家示范和自身经验中学习，不读取环境奖励。两种方法都用 tanh 变换的高斯策略，均值和对数标准差从 0 和 −1 开始。

[连续 SQIL](../rl/continuous_imitation.jl) 用 SAC 学习。`continuous_sqil_batch` 接收两组等量的单步记录，各含 `states`、`actions`、`next_states` 和 `terminated`。前三项为每列一个样本的矩阵。专家样本奖励设为 1，学习者回放样本奖励设为 0，即使两条记录相同也保留两种标记。`continuous_sqil_update!` 在合并批次上更新 SAC，终止样本跳过后继计算。

实验中回放来自始终选 a = −s 的固定策略。两个 Q 网络均用 s·a 为特征做线性回归，因此正反两组记录唯一确定 `Q(s,a) = (1+s·a)/2`。固定熵系数为 0.03，策略和 Q 网络的 Adam 学习率分别为 0.02、0.03，随机种子为 6621。

连续 GAIL 用 `continuous_gail_update!` 交替训练判别器和高斯 PPO。专家提供状态和动作，学习者每轮按时间顺序提供当前策略的完整回合，字段为 `states`、`pre_tanh`、`terminated`。`pre_tanh` 来自 `continuous_ppo_sample`，用于保留动作压缩前的采样值。判别器对专家和学习者赋予相同类别权重。更新后用专家概率 D 计算奖励 `−log(1−D)`，分回合求折扣回报，减去更新前的状态价值作为优势。判别器同样使用 s·a 特征，梯度下降学习率为 0.15。每轮做两次全批 PPO 更新，Adam 学习率为 0.02，随机种子为 6622。

两种方法各训练 300 轮，每轮各用 128 条专家和学习者记录。下表的动作取高斯均值经过 tanh 的结果，平均绝对误差则用种子 6623 生成的 8,192 个随机动作计算。

| 策略 | s = −1 时的动作 | s = 1 时的动作 | 采样动作与专家动作的平均绝对误差 |
| --- | ---: | ---: | ---: |
| 初始策略 | 0 | 0 | 1.001597 |
| 连续 SQIL | −0.959030 | 0.962975 | 0.065056 |
| 连续 GAIL | −0.993579 | 0.993659 | 0.006602 |

固定 s = 1，在 [−1,1] 上等距取 17 个动作检查两个 SQIL 估值网络，最大绝对误差为 0.00000012。GAIL 判别器给匹配与反向动作的奖励分别为 0.696021 和 0.256410。两种方法的学习者数据来源不同，任务也只含一步，结果仅用于检查训练流程和动作方向。

## MBPO 如何用学到的动力学训练 SAC

[一维控制实验](mbpo.jl)要求把位置 x 移到原点附近。动作 u 在 [−1,1] 内，真实后继位置为 y = 0.65x + 0.75u。每步代价为 y² + 0.1u²，奖励取代价的相反数。当 `abs(y) < 0.08` 时回合结束。训练使用 320 条真实转移，另外 128 条只用于检查动力学预测。

[MBPOEnsemble](../rl/mbpo.jl) 接收独立网络组成的元组。输入为按行拼接的状态与动作。每个网络先输出状态增量和奖励的均值，再输出各自的对数标准差。`mbpo_fit!` 为每个成员有放回地抽取一份与真实数据等长的样本，固定这份样本训练多个轮次。`mbpo_nll` 计算对角高斯负对数似然，各维求和后对样本取平均。终止转移也需要记录重置前的真实后继状态。

- `mbpo_rollout` 从真实回放中有放回地抽取起点。每步按当前 SAC 策略采样动作，为每条仍在运行的轨迹独立均匀抽取一个模型，再从预测分布中采样状态增量和奖励。已知终止规则判定结束时，保留这条转移并停止该分支。仅达到模拟步数上限时，SAC 仍可从后继状态估值。
- `mbpo_update!` 从真实回放和当前模拟回放各抽取 32 条转移，合并后执行一次 SAC 更新。回放字段为 `states`、`actions`、`rewards`、`next_states` 和 `terminated`，矩阵每列一个样本。

示例用三个模型，各训练 240 轮，Adam 学习率为 0.03，对数标准差下限为 −3。每轮从 64 个起点模拟至多 3 步，用这批模拟数据混合训练 10 次，再按更新后的策略重新模拟。共进行 20 轮，SAC 折扣为 0.8，熵系数为 0.02。评估时在真实动力学上从 100 个起点执行确定性策略，每个起点最多走 6 步。

| 评估项 | 训练前 | 训练后 |
| --- | ---: | ---: |
| 留出集上集成均值对状态增量与奖励的合并 RMSE | 0.523398 | 0.001001 |
| 真实环境平均折扣代价 | 0.236841 | 0.024390 |

1,280 条分支生成 2,697 条转移，其中 872 条触发终止。这里固定真实回放，只拟合一次集成，所有成员都参与推演。二次特征能表示真实动力学和奖励。为区分策略本身的学习和模拟回放的作用，可以固定真实数据、初始网络、每批样本数和更新次数，让 SAC 只从真实回放中有放回地抽取 64 条转移。

```julia
using Flux: Dense
using Random
include(joinpath(pwd(),"examples","mbpo.jl"))
let task = ModelBranches
    data = task.replay(801,320)
    actor = Dense(zeros(Float32,2,1),Float32[0,-0.6])
    agent = task.JuliaFunRL.SACAgent(actor,task.network(1),task.network(1);
        discount=task.GAMMA,alpha=0.02,tau=0.05,actor_lr=0.01,critic_lr=0.02)
    sampler,learner = MersenneTwister(805),MersenneTwister(806)
    before = task.evaluate(agent)
    for _ in 1:200
        ids = rand(sampler,1:length(data.rewards),64)
        task.JuliaFunRL.sac_update!(agent,data.states[:,ids],data.actions[:,ids],
            data.rewards[ids],data.next_states[:,ids],data.terminated[ids];rng=learner)
    end
    after = task.evaluate(agent)
    @show before after
    @assert isfinite(after) && after < before/2
end
```

对照中 SAC 的平均折扣代价从 0.236841 降至 0.024995，与使用模拟回放时的 0.024390 接近。对照使用独立的抽样和训练随机数流，MBPO 的混合抽样和 SAC 更新共用一个随机数流。单次实验不能说明哪种方法的样本效率更高。

## 延伸阅读

- Jiang 与 Li，[Doubly Robust Off-policy Value Evaluation for Reinforcement Learning](https://proceedings.mlr.press/v48/jiang16.html)。
- Thomas 与 Brunskill，[Data-Efficient Off-Policy Policy Evaluation for Reinforcement Learning](https://proceedings.mlr.press/v48/thomasa16.html)。
- Laroche 等，[Safe Policy Improvement with Baseline Bootstrapping](https://proceedings.mlr.press/v97/laroche19a.html)。
- Fujimoto 等，[Off-Policy Deep Reinforcement Learning without Exploration](https://proceedings.mlr.press/v97/fujimoto19a.html)。
- Reddy 等，[SQIL](https://arxiv.org/abs/1905.11108)。
- Ho 与 Ermon，[Generative Adversarial Imitation Learning](https://arxiv.org/abs/1606.03476)。
- Janner 等，[When to Trust Your Model](https://arxiv.org/abs/1906.08253)。
