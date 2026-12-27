# RL算法实现总结

本文档总结了此代码库中已实现的强化学习算法，以及常见但尚未实现的算法。

从 [JuliaFunRL](rl_final.jl) 加载全部接口。带链接的文件是当前实现，括号中未链接的文件名仅记录旧 Pluto notebook 的来源。部分旧方法只提供损失或求解器，可用接口见[模块报告](OPTIMIZATION_REPORT.md)。

- [连续控制、离线决策与规划](../examples/RL_CONTROL.md)用五个 CPU 示例复现 SAC、TD3、CQL、IQL、QR-DQN、Rainbow、Expected SARSA 和 Dyna-Q。
- [策略优化、风险与探索](../examples/RL_EXPLORATION.md)用六个 CPU 示例检验连续 PPO、IQN、离散 BCQ、行为克隆、两种资格迹更新、三种多臂老虎机策略和 RND。
- [多智能体协作与模仿学习](../examples/RL_TEAMS.md)用六个 CPU 示例核对 VDN、QMIX、SQIL、GAIL、Soft Q、离散 SAC、离散 AWAC、TD3+BC、ICM、双表 Q 学习和优先扫描。
- [回报估计与多智能体策略](../examples/RL_RETURNS.md)用六个 CPU 示例检验 FQF、MAPPO、COMA、连续动作 IQL 和 AWAC、V-trace、两种选项更新和三种蒙特卡洛控制方法。
- [模型规划、自我对弈与连续控制](../examples/RL_PLANNING.md)用七个 CPU 示例检验动态规划、CEM、MPPI、UCT、PUCT、AlphaZero、连续动作 CQL、MADDPG 和 Option-Critic。
- [离线评估与策略改进](../examples/RL_BATCH.md)用五个 CPU 示例核对重要性采样与双重稳健估计、表格批量学习、连续动作 BCQ、SQIL、GAIL 与 MBPO。
- [策略搜索、任务适应与序列决策](../examples/RL_ADAPTATION.md)用六个 CPU 示例检验上下文老虎机、表格策略搜索、表格元学习、RL²、循环 Double DQN 和离散 Decision Transformer。

## 风险、探索和线性价值学习

[五步延迟奖励实验](../examples/RL_DELAYED_CHOICE.md)将在线采集的记录同时交给离线策略迭代和风险敏感控制。各组独立测试均从 `rl_final_test.jl` 运行。

| 算法 | 接口 | 核对方式 |
| --- | --- | --- |
| [True Online TD(λ)、SARSA(λ)](TRUE_ONLINE.md) | `TrueOnlineTrace`、`true_online_td!`、`true_online_sarsa!` | 每个轨迹前缀重算在线 λ 回报 |
| [Expectile TD、SARSA、Q-learning](EXPECTILE_CONTROL.md) | `expectile_td_update!`、`expectile_sarsa_update!`、`expectile_q_update!` | 两点分布解析解与多步嵌套风险 |
| [R-MAX、MBIE-EB](OPTIMISTIC_MODEL.md) | `OptimisticModel`、`optimistic_update!`、`optimistic_plan!`、`train_optimistic!` | 阈值冻结、探索奖励、含终止概率的值迭代 |
| [LSTDQ、LSPI](LEAST_SQUARES.md) | `lstdq`、`lspi` | 逐条构造线性系统并检查离线策略改进 |

## 已实现的算法

### 一、基于价值的方法 (Value-Based Methods)

#### 1. 表格型方法
- **Q-Learning** (`q_learning.jl`)
  - Off-policy时序差分学习
  - 使用表格存储Q值
  - 适用于离散、小规模状态空间

- **SARSA** (`sarsa.jl`)
  - On-policy时序差分学习
  - 与Q-Learning的唯一区别：使用实际执行的动作更新Q值

- **Expected SARSA** 和 **Dyna-Q**（[表格更新与规划](planning.jl)）
  - `expected_sarsa_update!` 对 ε-greedy 策略求期望，无须抽取下一动作。
  - `DynaQModel` 保存每个状态动作对最近一次观测，`dyna_q_update!` 结合真实转移和模型规划。

- **SARSA(λ)** 和 **Watkins Q(λ)**（[累积资格迹](traces.jl)）
  - `TraceControl` 为一条轨迹保存状态动作对的权重。Watkins Q(λ) 会在后继行为偏离贪心策略时清空资格迹。
  - 两种更新均在时间截断后清空资格迹，同时保留最后一个有效状态的自举值。

- [**Double Q-Learning**](double_q.jl) 用两张 Q 表分开选择和评估后继动作，行为策略读取两表均值。
- [**Prioritized Sweeping**](sweeping.jl) 按绝对 Bellman 残差安排确定性模型的更新，每次更新后重算已知前驱的优先级。
- [**蒙特卡洛控制**](monte_carlo.jl) 用完整回合更新首次访问或每次访问的样本均值。离策略版本用加权重要性采样更新贪心目标策略，按对数累计权重。

#### 2. 深度Q网络系列 (DQN Family)
- **DQN** (`dqn.jl`)
  - 基础深度Q网络
  - Experience Replay + Target Network
  - ε-greedy探索策略

- **Double DQN** (`double_dqn.jl`)
  - 解决Q值过估计问题
  - 动作选择与评估解耦

- **Dueling DQN** (`dueling_dqn.jl`)
  - V(s) + A(s,a)双流架构
  - 更好的状态价值学习

- **Dueling Double DQN** (`dueling_double_dqn.jl`)
  - 结合Dueling和Double DQN的优点

- **Noisy DQN** (`noisy_dqn.jl`)
  - NoisyNet层实现参数空间探索
  - 自适应的、状态依赖的探索

- **N-step DQN** (`nstep_dqn.jl`)
  - 使用N步回报 (n=3)
  - 平衡偏差与方差

- **Distributional DQN (C51)** (`distributional_dqn.jl`)
  - 建模价值分布而非期望
  - 51个原子，交叉熵损失
  - 投影算法处理Bellman更新

- **PER + Dueling Double DQN** (`per_dueling_double_dqn.jl`)
  - Prioritized Experience Replay
  - SumTree数据结构实现O(log n)采样
  - 重要性采样权重修正偏差

- **Warm-start DQN** (`warm_start_dqn.jl`)
  - 正交初始化
  - 预填充replay buffer

- **QR-DQN**（[分位数回归](quantile_dqn.jl)）
  - `quantile_dqn_update!` 支持 Double 动作选择、多步目标和带权分位数 Huber 损失。

- **IQN**（[隐式分位数网络](iqn.jl)）
  - `IQNNetwork` 用余弦特征表示分位点。`iqn_update!` 为动作选择、目标估计和当前预测分别抽样，`iqn_values` 对调用者传入的分位点取均值。

- [**FQF**](fqf.jl) 学习状态相关的分位边界与分位值。按分段概率计算动作价值和目标分布的回归损失。

- **Rainbow DQN**（[网络](rainbow_network.jl) · [训练](rainbow.jl)）
  - `RainbowNetwork` 在每个原子上分离价值和优势，使用因子化噪声层。
  - `rainbow_replay_update!` 串联优先回放、Double 动作选择、C51 多步投影和 KL 优先级回写。

- [**Ape-X DQN**](../examples/RL_APEX.md) 用多个 Julia 工作进程采集多步转移，优先回放池可放在学习进程或独立工作进程。
  - [单回合采集](apex_actor.jl)用在线和目标网络快照计算每条转移的初始 TD 误差。
  - [异步交付与训练](apex.jl)用 `start_apex_stream` 和 `next_apex_batch!` 接收各进程的批次。`apex_replay_update!` 按重要性权重训练，按未加权的更新后误差刷新优先级。
  - [独立回放服务](apex_replay.jl)用 `start_apex_replay` 在指定工作进程创建索引树和采样器。按写入编号检查槽位，防止迟到的误差改写新经验的优先级。[本地与独立回放对照](../examples/RL_APEX.md#让独立进程维护回放池)逐次核对抽样和学习结果。
  - [回放断点](apex_restore.jl)用 `save_apex_replay` 和 `load_apex_replay` 在更新之间更换回放进程。[同机演练](../examples/RL_APEX.md#从断点更换回放进程)核对恢复后的 128 次更新。
  - [完整训练断点](../examples/RL_APEX.md#恢复整个训练会话)用 `save_apex_training` 和 `load_apex_training` 一起保存和恢复学习器、采集流与独立回放池。只需保留采集流时可用 `snapshot_apex_stream` 和 `resume_apex_stream`。
  - [自动续训](../examples/RL_APEX.md#学习进程退出后自动续训)在学习进程收到 `SIGKILL` 或按演练参数退出后，从最近发布的断点重新启动。重算部分按更新编号核对摘要。

- [**R2D2 多进程采集与训练**](../examples/RL_R2D2.md) 用 [collect_recurrent_round!](recurrent_workers.jl) 按轮分发网络，按进程列表顺序写入优先回放。[单回合采集器](recurrent_actor.jl)保存片段起点的隐藏状态。学习端可用 `rescale_epsilon=0.001` 启用非线性价值变换。
  - [提前采集下一批](../examples/RL_R2D2.md#采集下一轮时训练当前批次)用 `start_recurrent_round` 分发网络，主进程训练后调用 `finish_recurrent_round!` 统一写入回放并核对策略版本。
  - [独立采集与顺序重放](../examples/RL_R2D2_STREAM.md)用 `start_recurrent_stream` 和 `next_recurrent_batch!` 按单个进程交付序列，支持 `max_lag` 和 `arrival_order`。
  - [备用进程接管](../examples/RL_R2D2_STREAM.md#采集进程退出后如何接管)用 `spare_pids` 指定替补。工作进程退出后，备用进程按原策略和随机种子重采中断批次。
  - [采集进程停滞检测](../examples/RL_R2D2_STREAM.md#采集进程停滞后如何接管)用 `actor_timeout` 限制单批结果的等待时间。备用进程接管后忽略迟到结果，可用 `recurrent_timeouts(stream)` 查询采集器、工作进程和批号。
  - [学习进程断点续训](../examples/RL_R2D2_STREAM.md#学习进程退出后如何续训)通过 `snapshot_recurrent_stream` 暂存待交付批次，用 `resume_recurrent_stream` 在新的工作进程上继续采集。
  - [学习进程自动重启](../examples/RL_R2D2_STREAM.md#学习进程异常退出后自动重启)按间隔写入断点，在学习进程被强制终止后限次重启，并检查恢复前后的批次和策略版本。
  - [训练停滞检测](../examples/RL_R2D2_STREAM.md#检测训练停滞)分别限制首批和后续批次的等待时间。进度按完成更新的批号记录，长时间没有进展时可从断点重启。
  - [监督进程中断恢复](../examples/RL_R2D2_STREAM.md#监督进程退出后如何恢复)用 `--resume` 读取私有目录中的运行记录，核验断点覆盖的日志，保留历史尝试并继续训练。
  - [离线迁移](../examples/RL_R2D2_STREAM.md#离线迁移未完成的训练)导出完整断点和已提交的日志，在匹配的源码与平台上导入到新目录，沿用原尝试编号。
  - [双端验证](../examples/RL_R2D2_STREAM.md#验证两端的训练结果)核对迁移包、20 批训练记录和最终动作价值。已在两个独立 GitHub 托管运行器上[完成迁移与续训](../evidence/rl-r2d2/handoff.txt)，最终 24 行日志与归档逐字节一致。

- [**循环 Double DQN**](recurrent_dqn.jl) 采用 R2D2 的序列回放方法。`RecurrentQNetwork` 默认使用 GRU。在线网络和目标网络分别用前缀预热，学习区间使用多步目标。
  - `recurrent_dqn_replay_update!` 按整段抽样，按段加权训练，用绝对 TD 误差的最大值和均值更新优先级。同批片段须等长，每段限于一个回合。调用者负责同步目标网络。

### 二、策略梯度方法 (Policy Gradient Methods)

- **REINFORCE** (`reinforce.jl`)
  - 最基础的策略梯度算法
  - 蒙特卡洛回报
  - 回报归一化作为baseline

- [**表格策略梯度、自然策略梯度与 TRPO**](policy_search.jl) 在已知的有限 MDP 上优化期望折扣回报。每个状态都有一组独立的动作 logits。
  - `policy_gradient` 根据初始状态分布求精确期望回报、折扣访问次数和梯度。`policy_hessian_vector` 计算回报的 Hessian 与给定方向的乘积。
  - `natural_policy_step` 解析求解自然梯度方向。`tabular_trpo` 沿该方向回溯，检查代理目标的改善和从旧策略到新策略的平均 KL 散度。KL 按旧策略的折扣访问次数加权，默认上限为 0.01。

### 三、Actor-Critic方法

- **A2C** (`a2c.jl`)
  - Advantage Actor-Critic
  - Actor和Critic共享特征层
  - 使用n-step回报 (n=20)
  - 熵正则化

- **PPO** (`ppo.jl`)
  - Proximal Policy Optimization
  - Clipped surrogate objective (ε=0.2)
  - GAE(λ=0.95)优势估计
  - 独立的Actor和Critic网络
  - 多轮mini-batch更新 (4 epochs)
  - 梯度裁剪、值函数裁剪等工程优化

### 四、Off-Policy Actor-Critic

- [**V-trace**](vtrace.jl) 实现 IMPALA 的离散策略学习端。支持按时间和批次排列的多条轨迹，分别设置价值、轨迹和策略梯度的权重上限。

- [**离散 SAC 与 AWAC**](discrete_actor_critic.jl) 用双 Q 对分类策略精确求期望。SAC 使用固定温度的熵正则，AWAC 用截断的指数优势权重拟合日志动作。

- **ACER** (`acer.jl`)
  - Actor-Critic with Experience Replay
  - 截断重要性采样 + 偏差修正
  - KL信赖域惩罚
  - Polyak平均策略
  - Episode级别replay
  - replay_ratio=4

- **Retrace(λ)** (`retrace.jl`)
  - 安全的off-policy修正算法
  - 截断重要性比率: `c = min(1, ρ)`
  - 保证有界方差

### 五、连续动作空间

- **连续 PPO**（[tanh 高斯策略](continuous_ppo.jl)）
  - `continuous_ppo_sample` 保存压缩前动作和旧策略密度。`continuous_ppo_update!` 支持带填充的轨迹、多轮小批更新、价值裁剪和 KL 提前停止。

- **DDPG** (`ddpg.jl`)
  - Deep Deterministic Policy Gradient
  - 确定性策略
  - Actor输出连续动作
  - Critic评估[state; action]
  - Ornstein-Uhlenbeck噪声探索
  - 软更新target network (τ=0.005)

- **SAC**（[最大熵控制](sac.jl)）
  - tanh 高斯重参数化、双 Q、目标网络、固定或自动调节的温度。

- **TD3**（[双评论家与延迟策略](td3.jl)）
  - 目标动作平滑、双 Q 取小、延迟更新策略和三个目标网络。

- [**TD3+BC**](td3.jl) 复用 `TD3Agent`，在延迟的策略更新中加入连续动作克隆误差和按 Q 幅值调整的价值项。

### 六、离线强化学习与模仿学习

- [**离散 Decision Transformer**](decision_transformer.jl) 用一层因果注意力按剩余回报、状态、动作的顺序读取离线轨迹。在状态位置预测动作，只能看到当前目标和状态以及先前的历史。
  - `decision_transformer_update!` 仅对有效步计算动作负对数似然。`decision_transformer_action` 接收前 t 步的状态与目标，以及前 t−1 个已执行动作。

- [**离线策略评估**](off_policy_evaluation.jl) 支持轨迹和逐决策重要性采样（IS、PDIS）、对应的自归一化估计（WIS、WPDIS）、双重稳健估计（DR、WDR）和逐步有效样本量。

- [**表格批量学习**](batch_control.jl) 从一步转移构建经验 MDP。FQE 评估给定策略，FQI 在有记录的动作中择优，SPIBB 保留低计数动作的概率，KL 正则化限制策略向参考分布之外偏移。

- [**连续动作 BCQ**](continuous_bcq.jl) 训练条件变分自编码器、扰动策略和双 Q 网络，在生成的候选中选择动作。

- [**连续 SQIL 和 GAIL**](continuous_imitation.jl) 分别在重新标记奖励的平衡批次上训练 SAC、从判别器奖励和完整在线回合训练连续 PPO。

- [**连续动作 CQL**](continuous_cql.jl) 在 SAC 的每个 critic 中加入保守惩罚，用均匀分布与 tanh 高斯策略的等权混合密度修正积分估计。

- [**连续动作 IQL 与 AWAC**](continuous_offline.jl) 通过优势加权的最大似然训练 tanh 高斯策略。IQL 学习单独的 V 函数，AWAC 用当前策略采样估计基线。

- [**Soft Q-Learning、SQIL 与 GAIL**](imitation.jl) 支持离散软价值自举、专家和学习者样本的均衡重标，以及判别器和 REINFORCE 策略的交替更新。

- **行为克隆 BC** 和 **离散 BCQ**（[行为模型与受限动作选择](bcq.jl)）
  - `bc_update!` 用状态和动作做监督学习。`bcq_update!` 联合训练行为网络和 Q 网络，按相对行为概率筛选自举动作。

- **离散 CQL** 和 **离散 IQL**（[训练接口](offline_rl.jl)）
  - `cql_update!` 在 DQN 目标上增加对未记录动作高估的惩罚。
  - `iql_update!` 同时拟合双 Q、非对称平方损失下的 V 和优势加权的行为克隆策略。

### 七、RLHF/LLM对齐算法

- **GRPO** (`grpo.jl`)
  - Group Relative Policy Optimization
  - 无需Critic网络
  - 组内采样 (group_size=8)
  - 组均值作为baseline
  - 适用于"评估容易、价值建模难"的场景

- **DPO** (`dpo.jl`)
  - Direct Preference Optimization
  - 直接从偏好对学习
  - 无需显式奖励模型
  - 参考策略防止过度偏离
  - β=0.1控制KL惩罚强度

### 八、探索与内在奖励

- [UCB1、Bernoulli Thompson Sampling 和 EXP3](bandits.jl) 共用 `select_action` 和 `bandit_update!`，支持逐步反馈。
- [LinUCB 和线性 Thompson 采样](contextual_bandits.jl) 让不同候选动作共享线性奖励模型。`contextual_scores` 按列读取上下文与动作的联合特征。LinUCB 按奖励的置信上界打分，`LinearThompson` 每轮抽取一组参数给所有合法动作打分。
- [随机网络蒸馏 RND](rnd.jl) 用固定随机特征的预测误差生成内在奖励，`rnd_update!` 仅更新预测器。
- [内在好奇心模块 ICM](icm.jl) 以逆动力学学习动作相关特征，用前向模型的预测误差产生奖励。

### 九、多智能体协作

- [VDN 和 QMIX](value_decomposition.jl) 共用前馈局部网络和联合 TD 更新。VDN 直接相加，QMIX 通过全局状态产生非负混合权重。执行时每名智能体只使用本地观测。
- [MAPPO 和 COMA](multiagent_policy.jl) 共享局部分类策略。MAPPO 使用团队价值和逐智能体裁剪，COMA 用集中式联合动作价值计算每名智能体的反事实优势。
- [MADDPG](maddpg.jl) 为每名智能体维护独立的确定性策略和集中式 critic，支持不同维数的局部观测与连续动作。

### 十、分层强化学习

- [SMDP Q-Learning 与选项内 Q 学习](options.jl) 采用给定的选项策略。前者在选项结束时更新，后者用每次原始转移同时更新所有会选中该动作的确定性选项。
- [Option-Critic](option_critic.jl) 用表格参数联合学习选项价值、内部动作策略和到达后继状态时的终止概率。

### 十一、模型规划与自我对弈

- [MBPO](mbpo.jl) 从真实转移训练高斯动力学集成，从回放中的状态模拟短轨迹，混合真实和模拟样本更新 SAC。

- [有限状态动态规划](finite_mdp.jl) 支持策略评估、价值迭代、策略迭代、软价值迭代和有限时域逆向递推。转移概率缺少的部分代表回合终止。
- [CEM 与 MPPI](shooting.jl) 通过轨迹代价函数优化连续动作序列，支持动作上下界和滚动规划。
- [UCT 与 PUCT](tree_search.jl) 用于确定性、严格轮流行动的双人零和任务。UCT 做随机模拟，PUCT 使用策略先验与局面估值。
- [AlphaZero](alphazero.jl) 用 PUCT 自我对弈生成策略和价值目标，按当前行动方的视角训练 Flux 模型。

### 十二、元强化学习

- [**表格 MAML、FOMAML 与 Reptile**](meta_policy.jl) 在一组已知的有限 MDP 上学习共享策略初值。`adapt_policy` 在单个任务内做梯度上升，`meta_policy_update!` 汇总各任务的更新方向。
  - MAML 对每一步适应求导。FOMAML 直接使用适应后的评估梯度。Reptile 用适应前后的参数差更新初值。
- [**离散 RL²**](rl2.jl) 用循环策略在同一任务的多个回合间保留记忆。`rl2_step` 读取观测和上一步的动作、奖励、回合结束标志，新任务开始时清空记忆和反馈。`rl2_update!` 在完整、无填充的任务历史上用 REINFORCE 沿时间反向传播。

---

## 尚未实现的算法与扩展

### 一、分布式训练

- **Ape-X DQN** 的跨主机采集、学习进程停滞检测和监督进程重启后的自动续训。当前[监督脚本](../scripts/apex_supervisor.py)需在本机持续运行。
- **R2D2** 的跨主机自动故障切换和主机掉电恢复。当前可在单机上接管退出或停滞的采集进程，自动重启学习进程，并在独立运行器间离线迁移。
- **IMPALA** 的分布式采集与通信。学习端已有 [V-trace](vtrace.jl)。
- **A3C** 的异步训练。

### 二、基于模型的方法

- **Dreamer / DreamerV2 / DreamerV3**
  - 世界模型
  - 隐空间规划

- **MuZero**
  - AlphaZero的model-based扩展
  - 学习价值、策略和动态模型

- **AlphaGo Zero** 的围棋专用训练流程

### 三、分层强化学习

- **Feudal Networks**
  - 分层策略

- **HAC** (Hierarchical Actor-Critic)

### 四、探索策略

- **NGU** (Never Give Up)

### 五、其他扩展

- **MuZero Unplugged**
- **Agent57**
  - 结合多种探索策略
- 基于采样轨迹的神经网络 TRPO 与 MAML。现有表格实现需要已知转移模型和奖励。
- 连续动作 Decision Transformer 和大规模轨迹预训练。

---

## 按任务查找训练入口

| 任务 | 入口 |
| --- | --- |
| 表格方法和模型规划 | [Q-Learning、Expected SARSA、Dyna-Q](../examples/gridworld_planning.jl) |
| 根据候选特征选择动作 | [LinUCB 与线性 Thompson 采样](../examples/contextual_bandits.jl) |
| 已知模型下的策略搜索 | [表格策略梯度、自然梯度与 TRPO](../examples/policy_search.jl) |
| 适应不同任务 | [表格 MAML、FOMAML 与 Reptile](../examples/meta_policy.jl)、[跨回合记忆 RL²](../examples/rl2.jl) |
| 根据历史线索选择动作 | [循环 Double DQN 与序列优先回放](../examples/recurrent_dqn.jl)、[多进程 R2D2](../examples/r2d2.jl) |
| 多个探索策略共用优先回放 | [Ape-X DQN 三步选择实验](../examples/apex_dqn.jl) |
| 按目标回报选择动作 | [离散 Decision Transformer](../examples/decision_transformer.jl) |
| 双表更新与优先规划 | [Double Q-Learning 和优先扫描](../examples/gridworld_sweeping.jl) |
| 从行为日志估计回报 | [IS、WIS、PDIS、WPDIS、DR 与 WDR](../examples/off_policy_evaluation.jl) |
| 批量学习与基线约束 | [FQE、FQI、SPIBB 与 KL 正则化](../examples/batch_control.jl) |
| 学习动力学模型 | [MBPO](../examples/mbpo.jl) |
| 完整回合与离策略轨迹 | [蒙特卡洛控制](../examples/monte_carlo.jl)、[V-trace](../examples/vtrace.jl) |
| 分层决策 | [SMDP 与选项内 Q 学习](../examples/options.jl)、[Option-Critic](../examples/option_critic.jl) |
| 多智能体协作 | [VDN 与 QMIX](../examples/cooperative_control.jl)、[MAPPO 与 COMA](../examples/multiagent_policy.jl)、[MADDPG](../examples/maddpg.jl) |
| 已知模型规划 | [有限 MDP](../examples/finite_mdp.jl)、[CEM 与 MPPI](../examples/shooting.jl) |
| 双人对弈 | [UCT 与 PUCT](../examples/tree_search.jl)、[AlphaZero](../examples/alphazero.jl) |
| 模仿学习 | [Soft Q、SQIL 与 GAIL](../examples/imitation.jl)、[连续 SQIL 与 GAIL](../examples/continuous_imitation.jl) |
| 延迟奖励 | [SARSA(λ) 与 Watkins Q(λ)](../examples/delayed_credit.jl) |
| 探索与内在奖励 | [三种多臂老虎机策略](../examples/bandit_exploration.jl)、[RND](../examples/rnd_novelty.jl)、[ICM](../examples/curiosity.jl) |
| 离散价值学习 | [DQN](../examples/gridworld_dqn.jl)、[多种回放](../examples/gridworld_replay.jl) |
| 学习回报分布 | [QR-DQN](../examples/gridworld_quantile.jl)、[Rainbow](../examples/gridworld_rainbow.jl)、[IQN](../examples/iqn.jl)、[FQF](../examples/fqf.jl) |
| 固定离线数据 | [离散 CQL 与 IQL](../examples/gridworld_offline.jl)、[BC 与 BCQ](../examples/gridworld_bcq.jl)、[连续 IQL 与 AWAC](../examples/continuous_offline.jl)、[连续 CQL](../examples/continuous_cql.jl)、[连续 BCQ](../examples/continuous_bcq.jl) |
| 连续动作 | [SAC 与 TD3](../examples/continuous_control.jl)、[连续 PPO](../examples/continuous_ppo.jl)、[TD3+BC](../examples/td3_bc.jl) |
| 离散策略优化 | [PPO](../examples/gridworld_ppo.jl)、[离散 SAC 与 AWAC](../examples/discrete_actor_critic.jl) |

用 `julia --startup-file=no --project=rl rl/rl_final_test.jl` 运行模块测试。测试包含可手算目标、数值梯度、优化器更新、终止与截断处理以及回放边界。详见[训练与验证](../examples/RL_CONTROL.md)。
