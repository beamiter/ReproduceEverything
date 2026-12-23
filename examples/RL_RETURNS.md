# 回报估计与多智能体策略

六个小实验覆盖 11 种算法或更新方式，均从 [JuliaFunRL](../rl/rl_final.jl) 调用。每个脚本自行生成数据，训练后用解析解、穷举或可手算的样本检查结果。数字用于复核实现，适用范围限于这里的任务和训练设置。

| 实验 | 方法 | 可以独立核对的问题 |
| --- | --- | --- |
| [学习分位点](fqf.jl) | FQF | 两个不同的回报分布各应在哪里分段？ |
| [团队决策](multiagent_policy.jl) | MAPPO、COMA | 团队没得分时，谁单独换动作能改变结果？ |
| [连续动作的离线训练](continuous_offline.jl) | IQL、AWAC | 日志里多数动作的回报为负时，优势加权如何改变策略？ |
| [复用旧策略轨迹](vtrace.jl) | V-trace | 采集策略与训练策略不同时，如何修正多步目标？ |
| [何时结束一项技能](options.jl) | SMDP Q-Learning、选项内 Q 学习 | 只走一步和直达终点的第一步相同，价值为何不同？ |
| [完整回合估值](monte_carlo.jl) | 首次访问、每次访问、加权重要性采样蒙特卡洛控制 | 哪些回报进入平均值？每条记录占多大权重？ |

## 运行与核对

从仓库根目录运行。实测使用 Julia 1.12.6 和 Flux 0.16.10，无需额外数据集。首次安装需要下载依赖。六个脚本各自包含验收断言，编译选项和平台可能影响浮点末位。[查看本次运行输出](../evidence/rl-returns/results.txt)。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/fqf.jl
julia -O0 --startup-file=no --project=rl examples/multiagent_policy.jl
julia -O0 --startup-file=no --project=rl examples/continuous_offline.jl
julia -O0 --startup-file=no --project=rl examples/vtrace.jl
julia -O0 --startup-file=no --project=rl examples/options.jl
julia -O0 --startup-file=no --project=rl examples/monte_carlo.jl
julia -O0 --startup-file=no --project=rl scripts/test_entry.jl rl/rl_final_test.jl
```

## FQF 如何为不同状态选择分位点

[FQF](../rl/fqf.jl) 同时学习概率区间的边界和每段中点对应的回报。提议网络根据状态预测各段宽度。同一状态的所有动作共享一组边界，不同状态可以采用不同分段。输入 B 列状态，设有 N 段、A 个动作。`fqf_fractions` 返回 (N+1) × B 的边界矩阵，以及两个 N × B 矩阵，分别表示中点和区间宽度。`FQFNetwork` 默认用 IQN 输出 N × A × B 的分位值。`fqf_values` 按区间宽度加权求和，得到 A × B 的动作价值。

`fqf_update!` 更新值网络时固定中点，按目标分布各段的概率加权计算分位 Huber 损失。更新边界时固定分位值，根据边界处的回报与左右两段代表值的距离差调整边界。两条梯度路径彼此隔离。含非终止样本时，在线网络按期望值选择后继动作，目标网络提供分位值和对应的区间宽度。调用方定期用 `hard_update!(target,online)` 或 `polyak_update!(target,online,tau)` 同步两个分支。

[实验](fqf.jl) 只有一个动作，执行后立即终止。令 U 在 [0,1] 上均匀分布，两个状态的回报分别为 U² 和 1−(1−U)²。每个状态取 128 个等宽区间的中点生成奖励。从均分两段开始，对全部 256 条记录做 400 次 Adam 更新，Huber 阈值为 0.01，第 1、201、301 步的学习率分别为 0.01、0.002、0.0005。

一阶 Wasserstein 距离 W₁ 等于两条分位函数之差的绝对值在 [0,1] 上的积分。每段用真实中位数作代表值时，第一种回报在最优边界 t 处到左右代表值的距离相等，即 `t²−(t/2)² = ((1+t)/2)²−t²`。解得 t = (1+√7)/6，第二种由对称性得到 1−t。学得的边界分别为 **0.6076252** 和 **0.3923748**，均与解析解吻合到小数点后七位。

为单独检验边界，实验把已知曲线作为特征，值网络仅拟合共享斜率和截距，初值分别为 0.5 和 0。按每段真实中位数计算，两种回报的 W₁ 均从均分时的 0.1250000 降到 0.1179618。这项指标只衡量分段质量。值网络在四个中点上的最大绝对误差另计，为 0.0024003。

### 用标准 IQN 价值网络训练两步任务

下面的补充实验直接用 `FQFNetwork` 构造默认的 IQN 分位值网络。在仓库根目录新开一个 `julia -O0 --startup-file=no --project=rl` 会话，整段运行。起点选动作 1 立即得 0.5，选 2 进入第二个状态。第二个状态选 1 得 0，选 2 得 1。折扣为 0.9，所以两个状态的最优动作都是 2。每 10 步同步一次目标网络。500 步后，两列的贪心动作均正确，四项 Q 值相对解析解的最大绝对误差为 1.935 × 10⁻⁵ 以内。

```julia
using Flux, Random
include(joinpath(pwd(),"rl","rl_final.jl"))
using .JuliaFunRL

function check_fqf()
    x,y = Float32[1,0],Float32[0,1]
    z = fill(NaN32,2)
    data = [Transition(x,1,0.5,z,true),Transition(x,2,0,y,false),
            Transition(y,1,0,z,true),Transition(y,2,1,z,true)]
    model = FQFNetwork(2,2;n_quantiles=4,hidden_dim=32,n_cos=8,rng=MersenneTwister(622))
    target = deepcopy(model)
    opt = Flux.setup(Adam(0.005f0),model)
    for i in 1:500
        i==301 && Flux.adjust!(opt,0.001f0)
        stats = fqf_update!(model,target,opt,data;discount=0.9,entropy_coefficient=0.05)
        @assert isfinite(stats.loss)
        i%10==0 && hard_update!(target,model)
    end
    q = fqf_values(model,hcat(x,y))
    expected = [0.5 0.; 0.9 1.]
    println("FQF with IQN, updates=500, Q=",q," max_error=",maximum(abs,q .- expected))
    @assert map(argmax,eachcol(q)) == [2,2]
    @assert maximum(abs,q .- expected) < 0.05
end
check_fqf()
```

## MAPPO 与 COMA 如何分配团队奖励

[双人报告实验](multiagent_policy.jl)中，两名智能体各自看到一个二值信号，同时报告自己看到的值。只有两人都答对才得 1 分，其他情况均为 0 分。每局只有一步，团队回报就是当局奖励。两人共享同一个局部策略，独立抽取动作。训练时，集中式价值网络能看到两人的信号。执行时，每人只用自己的观测。

[两个更新函数](../rl/multiagent_policy.jl)都接收 `model=(actor=..., critic=...)` 和 `Flux.setup` 创建的优化器状态。局部观测形状为特征数 × 智能体数 × 批大小，`agent_values(model.actor, observations)` 返回动作数 × 智能体数 × 批大小的策略分数。动作编号从 1 开始，形状为智能体数 × 批大小。全局状态每列对应一个团队样本，回报每列一个标量。

- `mappo_update!` 用全局状态估计 V。旧动作对数概率与动作同形，旧价值、回报和优势每个团队各一份。每人共享团队优势，分别裁剪自己的策略概率比。实验用奖励减去旧价值作为优势，每轮固定这些采样数据更新 3 次，策略和价值裁剪幅度均为 0.2，熵系数为 0。
- `coma_update!` 每轮用新样本更新 1 次。集中式 Q 网络的输入是全局状态拼接每人的独热动作。训练时只对实际联合动作拟合回报。`coma_action_values` 固定队友动作，逐一替换本人的动作。`coma_advantages` 从实际 Q 中减去这些备选 Q 按本人策略概率加权的均值，策略更新时固定这份优势。

两种方法各用种子 451 训练 120 轮，每轮四组信号各出现 16 次。共享策略有 2 × 2 个参数，V 表有 4 项，Q 表有 16 项，均从零开始，Adam 学习率为 0.06。把两人各自答对的概率相乘，再对四组信号取平均，得到下表中的联合成功概率。初始值为 0.25。

| 方法 | 联合成功概率 | 贪心执行两人均答对 |
| --- | ---: | ---: |
| MAPPO | 0.99837899 | 4/4 |
| COMA | 0.99516964 | 4/4 |

逐项对照真实奖励，COMA 的 16 项 Q 最大绝对误差为 0.00120521。信号为 (1,1)、报告为 (1,2) 时，第一人即使改答也无法得分，优势为 0。第二人改答 1 就能让团队得分，实际选错的优势为 −0.99827974。

## 日志中四分之三的动作方向都错了，还能学对吗

[连续动作实验](continuous_offline.jl) 只有两个状态 s = ±1，执行一次动作 a 就结束，奖励为 s·a。每个状态记录四次动作，幅度均为 0.5，三次与状态反向，一次同向。两个 critic 以状态和动作的乘积为特征，各自学习一个系数。直接模仿会偏向低回报的方向。IQL 和 AWAC 给高回报动作更大的训练权重，两者都学会了朝正确方向行动。

[两个更新接口](../rl/continuous_offline.jl) 都依次接收 `models, target, opt, states, actions, rewards, next_states, terminated`。状态和动作矩阵每列一个样本，奖励和终止标志每列各一个标量。调用前需将动作逐维缩放到 [−1,1]。`models` 包含 `q1`、`q2`、`actor`，IQL 还需 `value`。两个 critic 读取 `vcat(states, actions)`，初始目标网络为两者的独立副本。动作维度为 d 时，策略网络输出的前 d 行为高斯均值，后 d 行为对数标准差。`continuous_offline_logprobs` 计入 tanh 的雅可比修正，仅在反算潜变量时将动作绝对值限制到 `prevfloat(1f0)`。

- `continuous_iql_update!` 用非对称平方误差拟合两个目标 critic 中较小的 Q，得到价值函数 V。非终止样本用后继 V 自举。策略权重为 `exp(β(Q−V))`，β = 0 时策略只做行为克隆。
- `continuous_awac_update!` 从当前策略采样，每次先取两个 Q 的较小值，再求平均。在线 critic 估计当前状态基线 V，目标 critic 估计后继价值。策略权重为 `exp((Q−V)/λ)`。两种方法均将权重上限设为 100，权重不参与反向传播。

实验对 8 条记录做 300 次全批更新。Adam 学习率初始为 0.04，第 201 步降至 0.003，目标网络混合系数为 0.25。IQL 取 `expectile=0.9`、β = 2，此时价值函数的解析解为 V = 0.25。AWAC 取 λ = 0.5。

| 方法 | 确定性平均回报 | 解析回报 | 潜变量标准差均值 |
| --- | ---: | ---: | ---: |
| 行为克隆 | −0.267949 | −0.267949 | 0.475713 |
| IQL | 0.227986 | 0.227987 | 0.497879 |
| AWAC | 0.227171 | 0.227987 | 0.498081 |

同一状态共用精确基线且权重未触顶时，基线因子抵消。同向动作比反向动作多得 1 分，相对权重放大到 exp(2) 倍，权重占比 p 从 1/4 升至 `1/(1+3exp(−2))`。令 u = atanh(0.5)，加权高斯拟合给出潜变量标准差 `2u√(p(1−p))`。`continuous_offline_action` 默认取均值的 tanh，故解析回报为 `tanh((2p−1)u)`。AWAC 使用种子 7301，每条记录独立抽取 32 个动作估计基线，训练结果会有采样误差。评估时两个状态各算一次，无需采样。

## V-trace 怎样用旧策略的轨迹更新当前策略

[V-trace](../rl/vtrace.jl) 提供 IMPALA 的离散动作学习端。调用方负责采集轨迹，并记录当时所选动作的对数概率。模型对当前状态输出 `(logits=..., values=...)`。先在当前参数下算出目标和优势，反向传播时固定这两项。`vtrace_update!` 使用这批数据做一次 Flux 更新。示例在一个进程内完成，无需分布式采样服务。

`vtrace_targets` 接收时间向量或时间 × 批大小的矩阵。每列按时间排列，可以包含多个连续回合。令 w 为当前策略与行为策略对实际动作的概率比。价值更新系数 ρ、传播系数 c 和策略更新系数 ρᵖ 分别取 `min(w,rho_clip)`、`λ min(w,c_clip)` 和 `min(w,pg_rho_clip)`。所有上限默认为 1。先在对数空间裁剪再取指数，避免极小的行为概率导致溢出。

```math
\begin{aligned}
v_t &= V_t + \rho_t(r_t + \gamma V_{t+1} - V_t)
       + \gamma c_t(v_{t+1}-V_{t+1}) \\
A_t &= \rho_t^p (r_t+\gamma v_{t+1}-V_t)
\end{aligned}
```

从仓库根目录启动 `julia --project=rl`，依次运行这里和后两节的三个 Julia 片段。第一段保持价值预测、奖励和采样概率不变，只改变第一步是否截断。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL

rewards = [2.,4.]
values = [1.,2.]
logp = log.([0.25,0.5])
behavior = log.([0.5,0.25])
args = (rewards,values,[8.,NaN],[false,true],logp,behavior)
path = vtrace_targets(args...; discount=0.5,lambda=0.5)
split = vtrace_targets(args...; discount=0.5,lambda=0.5,truncated=[true,false])
@assert path.targets ≈ [2.25,4.]
@assert split.targets ≈ [3.5,4.]
```

真正终止时两个后继价值均取零。如果轨迹因时间限制或批次边界而中断，环境仍可继续，就用重置前的后继观测估值，作为两个后继项。其余位置直接读取下一步。上面代码中的第一步若连续，第二步目标为 4，估计值为 2，传播系数为 0.25，故第一步目标为 `1+0.5×(2+0.5×2−1)+0.5×0.25×(4−2)=2.25`。若截断则用 8 自举，结果为 3.5。

[两步任务](vtrace.jl)中，第一步选 1 会锁定末步奖励 0.55。选 2 则只有第二步也选 2 才能得 1 分。行为策略在每一步选 2 的概率都是 1/4。用 16 条等权轨迹按真实频数表示四种动作序列，固定这批数据训练 200 次。策略和价值都用单热特征与零初始线性层。折扣和 λ 均为 1，价值与策略的比率上限均为 4，c 的上限为 1。Adam 学习率为 0.05，熵正则系数为 0。

行为策略的期望回报为 `0.75×0.55+0.25²=0.475`，初始均匀策略为 0.525，训练后为 **0.994570**，理论最优为 1。评估直接用动作概率求期望。这里的日志覆盖所有动作序列，不能据此推断缺失动作时的表现。

## 只走一站，还是坐到终点

[选项](../rl/options.jl)用一条高层指令表示一段原始动作序列。这里沿用 `TabularAgent`，每个动作编号代表一个选项，任何非终止状态都可以启动全部选项。调用方给定内部策略和终止规则，在决策点用 `select_action` 选下一项。

- `smdp_q_update!` 接收一个选项执行期间的完整奖励向量。若共执行 k 步，目标为逐步折扣后的奖励之和，加上 `γᵏ max Q(s′,·)`。只有环境终止才去掉末项。
- `intra_option_update!` 接收单步原始转移、各确定性选项在当前状态的动作，以及它们在后继状态的终止概率 β。凡是会选中实际动作的选项 o 都能更新。后继价值用 `(1−β) Q(s′,o) + β max Q(s′,·)`，每个选项都读更新前的同一张表。环境终止时无需提供 β。

接续前面的 Julia 会话。对于下面的两个选项，第一步都选择原始动作 4。到达状态 2 后，第一个选项结束，可重新选到价值 8 的选项。第二个选项继续执行，自身价值只有 4。

```julia
options = TabularAgent(Int;n_actions=2,discount=0.5,learning_rate=1)
options.q[2] = Float32[8,4]
intra_option_update!(options,1,4,1,2,false,[4,4],[1,0])
@assert options.q[1] == [5,3]
smdp_q_update!(options,3,1,[1,2],2,false)
@assert options.q[3][1] == 1+0.5*2+0.5^2*8
```

[五站路线](options.jl)中，前四站都可以选择只走一站、直达第五站或立即领取本站奖励。五站的奖励依次为 0.1、0.4、0.95、0.65、1。抵达第五站的当步就领取最后一笔奖励。其余移动奖励为零。以折扣 0.9、学习率 1 从第四站逆序更新到第一站，逐站枚举所有可达的领奖点来校验两张表。

| 第一站选择 | 最优后续行为 | 折扣回报 |
| --- | --- | ---: |
| 只走一站 | 在第二站再走一站，到第三站领奖 | 0.9² × 0.95 = 0.7695 |
| 直达第五站 | 必须连续移动四次 | 0.9³ × 1 = 0.7290 |
| 立即领奖 | 当场结束 | 0.1000 |

完整模拟每个选项一次，共执行 18 个原始步骤。复用相同首步的选项内更新只读取 8 条单步转移。这个差异依赖确定性动力学、重叠动作和逆序遍历。

## 蒙特卡洛控制中，哪些回报进入平均值

[蒙特卡洛控制](../rl/monte_carlo.jl)接收按时间排列的完整回合。每条 `Transition` 只包含一步，前一步的后继必须等于下一步的起点，只有最后一步终止。首次访问按正向时间判定。两种同策略方法可用 `select_action` 生成 ε 贪心动作，传入 `explore=false` 时取贪心动作，并列时选编号最小者。

```julia
episode = [Transition(1,1,0,1,false), Transition(1,1,0,1,false),
           Transition(1,1,1,2,true)]
once = MonteCarloControl(Int;n_actions=1,discount=0.5,method=:first_visit)
every = MonteCarloControl(Int;n_actions=1,discount=0.5,method=:every_visit)
@assert mc_update!(once,episode) == 1
@assert mc_update!(every,episode) == 3
@assert once.q[1][1] == 0.25
@assert every.q[1][1] ≈ (0.25+0.5+1)/3
```

[示例](monte_carlo.jl)在这条轨迹之后还观测到一个一步终止、奖励为 1 的回合。首次访问的均值为 `(0.25+1)/2=0.625`，每次访问为 `(0.25+0.5+1+1)/4=0.6875`。两者对较长回合赋予的权重不同。

### 为什么加权后会换一个动作

设 `method=:weighted`，调用 `weighted_mc_update!(control,episode,behavior)`。最后一个参数是采集时每个实际动作的概率。函数从后向前更新当前状态动作对，再检查这一步的动作是否仍为贪心动作。遇到不一致即停止，因此一个动作价值的权重只用它之后的概率计算。累计权重保存在对数空间，可处理直接相乘会溢出的长轨迹。

实验在第一步选择立即领取 0.6 或继续。继续后的 8 条记录中，只有 4 条第二步动作符合贪心策略。对应回报为 `[1,1,0,0]`，行为概率为 `[1/4,3/4,3/4,3/4]`。对保留的回报直接取均值得到 0.5，低于 0.6。按概率倒数加权后得到 `(4+4/3)/(4+4/3+4/3+4/3)=2/3`，此时贪心策略选择继续。该对照展示有限日志上的计算差异。

## 进一步阅读

| 方向 | 资料 |
| --- | --- |
| 回报分布建模 | [FQF](https://arxiv.org/abs/1911.02140) |
| 多智能体协作 | [MAPPO](https://arxiv.org/abs/2103.01955)、[COMA](https://arxiv.org/abs/1705.08926) |
| 连续离线控制 | [IQL](https://arxiv.org/abs/2110.06169)、[AWAC](https://arxiv.org/abs/2006.09359) |
| 离策略轨迹 | [IMPALA 与 V-trace](https://arxiv.org/abs/1802.01561) |
| 时间抽象 | Sutton、Precup 和 Singh 的 [Between MDPs and semi-MDPs](https://doi.org/10.1016/S0004-3702(99)00052-1) |
| 蒙特卡洛控制 | Sutton 和 Barto [《强化学习导论》](http://incompleteideas.net/book/the-book-2nd.html) 第二版第 5 章 |
