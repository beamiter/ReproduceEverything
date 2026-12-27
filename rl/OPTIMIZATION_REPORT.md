# RL 代码分析与统一优化

## 结论

`rl` 原有的 21 份 Pluto 教学笔记重复维护环境、采样、经验回放和训练循环，还各自内嵌完整的 Manifest。现在由 [rl_final.jl](rl_final.jl) 加载各算法文件并统一导出 `JuliaFunRL` 接口。[测试入口](rl_final_test.jl)汇集各模块的数值检查，训练实验放在 [examples](../examples/) 目录。旧笔记仍可从 Git 历史查阅。

## Batch CB 学习进程中断后的自动续训

[学习进程](../examples/apex_supervised.jl)每次写回优先级后，记录抽样槽位、权重、损失、TD 误差、写回计数和两个网络权重的摘要。每批完成 16 次更新，每 4 批保存一次完整断点。摘要写入日志的时间早于目标网络同步和断点发布，因此日志中的最后一次更新可能还没有对应的断点。

[监督脚本](../scripts/apex_supervisor.py)复用现有的进程清理和目录锁。重启时只保留最近完整断点覆盖的日志前缀，之后的更新需要重算。每次尝试都保留独立日志，重算的更新必须与相同编号的历史摘要一致。出现缺失断点、跳号或摘要差异时停止，成功后才发布 `result.log`。

[故障测试](../scripts/tests/test_apex_supervisor.py)覆盖首个断点之前退出、发布前退出、信号打断写入、重复中断和重试次数耗尽。[同机实验](../examples/RL_APEX.md#学习进程退出后自动续训)把中断点设在第 149 次更新。第 128 次更新之后的 21 次需要重算，最终日志可与[连续训练记录](../evidence/rl-apex/supervised.txt)比较。实验依赖固定种子和交付顺序。

## Batch CA 保存和恢复整个 Ape-X 训练会话

采集者交付一批经验后会立即接收下一批请求，学习端随后才开始更新网络。因此断点中既有已入库的经验，也有使用旧网络采集、仍在等待交付的批次。重启时若用最新网络重采，动作和初始优先级都可能改变。

[`snapshot_apex_stream`](apex.jl) 等待正在采集的批次，复制转移、初始 TD 误差和派发时的策略版本，再把原始结果放回原队列。[训练断点](apex_restore.jl)把这份快照、学习器和独立回放池保存在同一个文件里。加载时检查剩余调度与批次编号，再重建队列和回放服务。[多进程测试](test_apex_resume.jl)覆盖了重复恢复、进程调换、动量更新和文件损坏。

[三步选择实验](../examples/RL_APEX.md#恢复整个训练会话)在第 112 次更新后退出。目标网络停在第 96 次更新，两个采集者待交付的批次分别使用版本 96 和 80。恢复时保留这些版本，交换采集进程的分工。每批单独验证实际生产进程，跨会话对照时按逻辑采集者匹配报告。[实测记录](../evidence/rl-apex/training.txt)还核对了恢复后每次更新的抽样位置、重要性权重、损失和 TD 误差。

## Batch BZ 退出 Julia 后验证回放池

[跨会话测试](../examples/RL_APEX.md#跨会话核对抽样)先运行一个写入和抽样的 Julia 进程，等它退出后再启动读取进程。两次运行可能得到相同的 `Distributed.RRID`。[测试脚本](../examples/test_apex_restart.jl)保留了旧池中仍有效的一个键，检查新池拒绝它后所有计数都保持原值。

恢复前后的回放池标识不同，因此每批只比较转移各字段、物理槽位、写入编号和抽样权重的原始字节。连续抽样 32 批，每批都为抽到的 5 个位置写回优先级。

另一次并发保存的时刻由调度决定。[实测记录](../evidence/rl-apex/restart.txt)中的 `concurrent_snapshot_completed` 表示保存时已完成的抽样批数。重复运行时这个数字可以不同，测试会根据它找出对照序列中的下一批，与恢复后抽到的第一批逐项比较。

## Batch BY 回放服务断点恢复

[断点接口](apex_restore.jl)在回放进程独占池的时段内序列化物理槽位、优先级、随机状态和计数。学习端将文件写到目标目录下的临时路径，写完再通过硬链接发布，避免覆盖已有断点。加载时先核对版本、平台和摘要，再检查转移与计数。只应加载可信文件。

恢复时从叶节点向上重建索引，耗时与已有转移数成正比。叶节点已经包含优先级偏移量，再加一次会改变抽样概率。新池使用独立生成的标识，避免 Julia 重启后复用远程引用编号而误收旧池的写回。[回归测试](test_apex_restore.jl)还检查环形覆盖后下一次写入的位置与抽样权重。

[同机演练](../examples/RL_APEX.md#从断点更换回放进程)在第 128 次更新完成后保存 384 条转移，移除原进程，在备用进程上恢复。[实测记录](../evidence/rl-apex/restore.txt)显示，后续 128 次更新的抽样位置、权重、损失和 TD 误差与连续训练完全一致。学习进程和两个采集进程一直运行，实验只验证了批次边界上的回放进程替换。

## Batch BX 独立进程中的 Ape-X 回放池

[回放服务](apex_replay.jl)将索引优先回放池和随机数生成器放在单独的 Julia 工作进程中。学习进程按交付顺序转发整批转移，从服务取回小批量样本，算完梯度再写回优先级。三次操作分别串行执行，计算梯度时回放池仍可接收经验。

写回时需要识别物理槽位上的经验是否已被覆盖。设总写入数为 N，容量为 C，抽到的槽位为 s，编号都从 1 开始。当前经验的写入编号为 `N - mod(N - s, C)`。抽样时把编号和回放池身份一起返回。写回时若累计写入数已比该编号多出至少 C，原经验就已被覆盖。[覆盖测试](test_apex_replay.jl)核对了部分覆盖、整圈覆盖、同一工作进程中的不同回放池和错误输入下的整批拒绝。

[同机对照](../evidence/rl-apex/replay.txt)使用两个采集进程和一个独立回放进程。与学习进程维护回放池相比，256 次更新的抽样位置、权重、损失和误差逐项相等。该实验检查训练结果的一致性，未测量跨机器传输或吞吐量。

## Batch BW 多进程 Ape-X DQN

[采集端](apex_actor.jl)复用多步累积器和 Double DQN 目标计算。每个工作进程接收同一时刻的在线网络和目标网络，按本进程的探索率选择动作，随每条经验返回初始 TD 误差。[学习端](apex.jl)与 R2D2 共用有界的异步交付队列，每个进程最多有一批在途。采集结果先整批检查，再由学习端写入普通或索引优先回放池。

[三步选择实验](../examples/RL_APEX.md)分别以 0.5 和 0.9 为折扣系数，在五个种子上检查立即领取和等待的取舍。[十组训练](../evidence/rl-apex/results.txt)都选对了首步动作。每次训练完整检查五个状态的十个动作价值。实验规模限于单机、两名采集者和一张线性网络。

[采集测试](test_apex_actor.jl)区分终止和截断，并检查尾部短窗口的实际折扣步数。[多进程测试](test_apex_workers.jl)检查快照、策略滞后、环形覆盖、异常批次与权重。手算例中，抽样顺序为槽位 2、1，重要性权重为 0.5、1，加权 Huber 损失为 7/6。一次梯度更新后两个残差分别为 2.75、−0.5，回放池按各自的绝对值加一次优先级偏移量。

## Batch BV 双端迁移验证

[双端验证](../examples/RL_R2D2_STREAM.md#验证两端的训练结果)固定了中断位置和恢复起点，单独传递 ZIP 摘要。验证端在创建目录前核对收到的字节，检查每批的调度与回报，并重算动作价值相对解析解的误差。[测试](../scripts/tests/test_r2d2_handoff.py)区分了正常的浮点舍入差异、训练结果异常和未按约定中断。

[同一迁移包的两次恢复](../evidence/rl-r2d2/handoff.txt)使用了不同的 OpenBLAS 内核。默认内核 Cooperlake 复现了全部 24 行。换成 Nehalem 后，前 22 行仍然完全相同，最终四个动作价值与归档的最大绝对差为 0.000347。两次都满足原实验的判定条件。

## Batch BU 离线迁移未完成的训练

[迁移工具](../scripts/r2d2_transfer.py)复用监督脚本的日志核验逻辑，只保留已发布断点覆盖的行。[运行记录](../scripts/r2d2_run.py)新增训练源码、依赖清单和平台标识。导入时先核对[归档](../scripts/r2d2_archive.py)的文件名和摘要，再检查训练记录与断点。旧版 v1 运行仍可在原目录续训。

[同机独立检出演练](../examples/RL_R2D2_STREAM.md#离线迁移未完成的训练)在第 13 批后中断，保留到第 10 批。移走原运行目录后，另一份检出从第 11 批继续。[实测记录](../evidence/rl-r2d2/transfer.txt)中，最终日志与连续训练逐字节一致。分别修改六个输入文件后，导入均在创建目标目录之前停止。

## Batch BT 监督进程退出后恢复训练

[监督脚本](../scripts/r2d2_supervisor.py)支持用 `--resume` 继续可信私有目录中的未完成训练。[运行记录](../scripts/r2d2_run.py)保留保存间隔、每次尝试的起始批号和进度记录开关。脚本按这些边界核对历史日志，只合并已发布断点覆盖的行。

在 Linux 上，[独立清理进程](../scripts/r2d2_guard.py)在监督脚本消失后继续持锁，直到完成本次清理。[两组实验](../examples/RL_R2D2_STREAM.md#监督进程退出后如何恢复)分别在自动重启额度耗尽和监督进程被强制结束后重新启动脚本，检查了断点选择、原始文件保留和最终输出。

## Batch BS 单个采集器超时接管

[独立采集流](recurrent_stream.jl)可为每个在途批次单独计时。计时器和采集结果分别写入该请求的私有通道，只有先到的一项进入交付队列。超时后，备用进程按原始策略、种子和逻辑编号重采。原进程晚到的结果不会进入回放。[恢复接口](recurrent_resume.jl)支持为新请求重新指定等待上限。

[演练](../examples/RL_R2D2_STREAM.md#采集进程停滞后如何接管)在备用进程交付首批后才放行原采集器。[两次接管的记录](../evidence/rl-r2d2/failover.txt)显示，无论采集器退出还是停滞，24 条序列均与正常采集逐项一致。[测试](test_recurrent_timeout.jl)还检查了快照期间重派、备用耗尽、提前关闭和旧策略的版本。

## Batch BR 训练停滞检测

[学习进程](../examples/r2d2_supervised.jl)每批完成 10 次更新和目标网络同步后报告进度。[监督脚本](../scripts/r2d2_supervisor.py)可分别设置首批和后续批次的超时。首批为 Julia 编译预留时间，后续批次只有完整的新进度才会重新计时。[协议测试](../scripts/tests/test_r2d2_watchdog.py)检查了部分写入、重复批号、断点超前、主动中断和多种故障共用重启限额等情况。

[训练停滞实验](../examples/RL_R2D2_STREAM.md#检测训练停滞)分别在第 8 批后暂停训练、第 7 批后用 Linux 信号暂停学习进程。两次均从第 5 批断点恢复。[三组实测记录](../evidence/rl-r2d2/watchdog.txt)显示，两次恢复与无中断对照的最终日志均与归档逐字节一致。

## Batch BQ 学习进程自动重启

[监督脚本](../scripts/r2d2_supervisor.py)在本次运行的私有目录中查找最近发布的断点。恢复时只沿用该断点覆盖的日志行，重新核对每个采集器的批号、策略版本和滞后次数。重复计算的批次保留在原始日志里。[协议测试](../scripts/tests/test_r2d2_supervisor.py)覆盖无断点重启、连续两次中断、重启次数耗尽、错误日志和主动停止。

[单机实验](../examples/RL_R2D2_STREAM.md#学习进程异常退出后自动重启)在第 8 批后主动退出，另一次用外部信号强制结束学习进程。首次信号实验暴露了 Julia 独立会话中工作进程的残留问题。Linux 监督脚本现在先回收本次训练遗留的子进程，再启动下一次尝试。[三组实测](../evidence/rl-r2d2/supervisor.txt)中，两次恢复和无中断对照的最终日志均与归档逐字节一致。

## Batch BP 学习进程断点续训

[采集流快照](recurrent_resume.jl)等待在途批次完成，并保留待交付结果和剩余顺序。[训练示例](../examples/RL_R2D2_STREAM.md#学习进程退出后如何续训)把快照与网络、优化器、优先回放和计数一起保存。种子 933 在第 70 次更新后停止，重启时从第 8 批继续训练。[两次输出](../evidence/rl-r2d2/resume.txt)拼接后与连续训练的 24 行日志逐字节一致。

[恢复测试](test_recurrent_resume.jl)验证工作进程互换、快照与回放互不影响、异常传播以及剩余调度和待交付批次的一致性。[文件测试](../examples/test_r2d2_resume.jl)检查新旧进程交界处的两个批次、模型参数和抽样结果。

## Batch BO 备用进程接管采集

[独立采集流](recurrent_stream.jl)支持预先指定备用进程。工作进程退出后，主进程沿用原策略快照和随机种子重派未完成批次。[三进程实验](../examples/RL_R2D2_STREAM.md#采集进程退出后如何接管)在一个批次中途移除进程，24 条序列与无中断对照逐项一致。[回归测试](test_recurrent_failover.jl)还在首批提交后中断第二批，核对策略版本、滞后次数和后续采集的随机流。

## Batch BN 各进程独立交付

[独立采集](recurrent_stream.jl)允许先返回的进程继续采集，按各批使用的策略版本筛掉过旧数据。[并发测试](test_recurrent_stream.jl)固定一个进程等待，核对另一个进程可以连续交付两批。交换进程编号后，测试按逻辑进程和批号核对随机流。[五次训练](../examples/RL_R2D2_STREAM.md)记录每一批的处理顺序，支持按原顺序重放。

## Batch BM 采集与学习重叠

[同一任务的两种调度](../examples/RL_R2D2.md#采集下一轮时训练当前批次)分别在学习前后发送下一批采集请求。[通信测试](test_recurrent_workers.jl)让一个工作进程在首次决策前等待主进程放行，另一个先走完所有回合。主进程翻转读出层权重后再放行，核对轨迹仍与原权重的同步采集逐项一致。测试也覆盖了重复提交、主动丢弃和工作进程异常时的回放保护。

## Batch BL 多进程 R2D2

[线索回忆实验](../examples/RL_R2D2.md)把两个采集进程接到已有的循环 Double DQN 学习端。每轮分发同一份在线网络，汇总后由主进程独占回放和优化器。三个测试文件均纳入 `rl_final_test.jl`。

| 实现 | 独立检查 |
| --- | --- |
| [单回合采集](recurrent_actor.jl) | [重叠片段](test_recurrent_actor.jl)检查起始隐藏状态、复用观测缓冲区、末段对齐和截断自举 |
| [多进程采集](recurrent_workers.jl) | [两个本地进程](test_recurrent_workers.jl)交换顺序并翻转网络权重，检查动作、随机流和失败后回放内容 |
| [非线性价值变换](recurrent_dqn.jl) | [手算多步目标](test_recurrent_rescaling.jl)核对原始回报、变换后的误差、优先级和梯度更新 |

## Batch BB 策略适应与序列学习

[六个 CPU 实验](../examples/RL_ADAPTATION.md)检验策略如何利用候选动作的特征、已知动力学和历史反馈。表格策略搜索和元学习从有限 MDP 计算期望回报。三个序列模型对历史的使用方式不同，测试分别检查哪些信息应当保留、何时重置，以及哪些信息不能提前用于决策。

| 实现 | 学习或决策方式 | 验证方法 |
| --- | --- | --- |
| [LinUCB 与线性 Thompson 采样](contextual_bandits.jl) | 用所选动作的特征和奖励更新共享线性模型 | [重建岭回归方程](test_contextual_bandits.jl)，核对预测均值和置信半径。用固定种子检查同一轮所有候选是否共用一组采样参数 |
| [表格策略搜索](policy_search.jl) | 支持普通策略梯度、自然策略梯度和带回溯的 TRPO | [用中心差分核对梯度和 Hessian 向量积](test_policy_search.jl)，从新旧策略的概率复算 KL 散度，检查回溯接受和拒绝两种结果 |
| [MAML、FOMAML 与 Reptile](meta_policy.jl) | 在支持任务上适应，再用查询任务评估。三种方法对内层更新的处理不同 | [对适应后的平均回报做有限差分](test_meta_policy.jl)核对 MAML，分别用查询梯度和适应前后的参数差核对 FOMAML 与 Reptile |
| [RL²](rl2.jl) | 同一任务跨回合保留隐藏状态，切换任务时清空历史反馈 | [比较逐步执行与批量预测](test_rl2.jl)，核对跨回合回报和任务边界的梯度截断，确认本步奖励不会影响本步决策 |
| [循环 Double DQN](recurrent_dqn.jl) | 单进程学习端按整段回放，在线网络和目标网络分别预热 | [手算两张网络的隐藏状态和多步目标](test_recurrent_dqn.jl)，区分终止和片段截断，检查预热梯度隔离、重要性权重及优先级回写 |
| [Decision Transformer](decision_transformer.jl) | 用目标剩余回报、状态和历史动作预测当前离散动作 | [改写当前动作标签与未来输入](test_decision_transformer.jl)，确认当前预测不变。替换填充值后对照损失和参数更新 |

## Batch BA 离线评估与策略改进

[五个 CPU 实验](../examples/RL_BATCH.md)覆盖有行为概率的回合日志、固定转移记录、连续动作示范和动力学模拟。新增方法复用 `FiniteMDP`、SAC、连续 PPO 与现有 Flux 环境。各例的命令和数值输出见[运行记录](../evidence/rl-batch/results.txt)。

| 实现 | 独立检查 |
| --- | --- |
| [离线策略评估](off_policy_evaluation.jl) | 手算提前终止时的归一化分母、前缀有效样本量、零概率和零折扣。用 1,080 步轨迹核对最终权重抵消极小折扣的情况 |
| [表格批量学习](batch_control.jl) | FQE 和 FQI 核对 Bellman 方程及返回残差，SPIBB 核对低计数概率冻结和阈值退化，KL 正则化核对变分恒等式与零概率支持 |
| [连续 BCQ](continuous_bcq.jl) | 条件 VAE 的 KL 与重参数化、候选分组、动作扰动上限、双 Q 混合、梯度隔离和目标网络同步 |
| [连续 SQIL 和 GAIL](continuous_imitation.jl) | 对照手动重标后的 SAC 更新，核对判别器更新后的奖励、分回合回报和 PPO 更新 |
| [MBPO](mbpo.jl) | 高斯对数似然、独立重采样、分支逐步终止、混合批次索引与直接调用 SAC 的等价性 |

## Batch AZ 模型规划、自我对弈与连续控制

[七个实验的复现步骤](../examples/RL_PLANNING.md)和[输出记录](../evidence/rl-planning/results.txt)覆盖下列模块。算法与测试统一接入 `JuliaFunRL`，无新增依赖。连续 CQL 与 SAC 共用策略、熵系数和目标网络的更新代码。

| 实现 | 重点核对 |
| --- | --- |
| [有限 MDP](finite_mdp.jl) | 按状态构造策略评估线性方程，枚举确定性策略核对最优值，区分普通回报与含熵价值 |
| [CEM、MPPI](shooting.jl) | 按种子重建两轮精英样本拟合，用独立计算的高斯密度比核对加权轨迹 |
| [UCT、PUCT](tree_search.jl) | 交替行动时的符号变化、合法动作、访问次数、深度上限、根节点探索噪声 |
| [AlphaZero](alphazero.jl) | 自我对弈的胜负标签、温度、非法动作的零梯度、搜索目标固定与训练步 |
| [连续动作 CQL](continuous_cql.jl) | 混合密度、tanh 雅可比、惩罚梯度、权重为零时与原 SAC 更新及随机流一致 |
| [MADDPG](maddpg.jl) | 只替换当前智能体的动作，核对每个智能体的梯度、后继目标和终止屏蔽 |
| [Option-Critic](option_critic.jl) | 动作策略与终止概率的有限差分、到达状态的梯度、原地转移时的参数快照 |

## Batch AY 回报估计与多智能体策略

[六个示例的复现方法和指标定义](../examples/RL_RETURNS.md)与[运行记录](../evidence/rl-returns/results.txt)对应下表。新增接口统一从 `JuliaFunRL` 导出，沿用原有的 Julia 和 Flux 环境。

| 实现 | 独立核对方法 |
| --- | --- |
| [FQF](fqf.jl) | 检查分位边界的梯度方向、分位点与分位值的梯度隔离，逐项求和复算带概率质量的目标损失 |
| [MAPPO、COMA](multiagent_policy.jl) | 按智能体核对 PPO 裁剪，枚举单人替代动作，核对集中式 critic 和局部 actor 各自的梯度 |
| [连续动作 IQL、AWAC](continuous_offline.jl) | 比较压缩高斯的解析密度和梯度，按种子重建每个动作的双 Q 最小值，再求策略期望 |
| [V-trace](vtrace.jl) | 把反向递推与逐段累加 TD 误差的结果对照，覆盖多条轨迹、截断、真实终止与策略漂移 |
| [SMDP 和选项内 Q 学习](options.jl) | 枚举所有可达终点，核对持续时间折扣、随机终止和自环时的同步更新 |
| [蒙特卡洛控制](monte_carlo.jl) | 对照首次访问和每次访问的回报，检查贪心后缀与长度为 1,100 的轨迹权重 |

## Batch AX 协作、离线控制与模仿学习

[实验指南和复现命令](../examples/RL_TEAMS.md)与[六个脚本的输出](../evidence/rl-teams/results.txt)覆盖下列方法。所有公开接口均通过 `JuliaFunRL` 加载，无新增依赖。

| 实现 | 重点核对 |
| --- | --- |
| [VDN、QMIX](value_decomposition.jl) | 联合动作穷举、混合器单调性、集中训练与分散执行、逐样本多步目标 |
| [离散 SAC 与 AWAC](discrete_actor_critic.jl) | 逐动作双 Q 最小值、精确策略期望、优势权重梯度隔离、策略概率解析解 |
| [Soft Q、SQIL 与 GAIL](imitation.jl) | 稳定的软价值计算、等量重标、判别器更新后的奖励、回合边界 |
| [TD3+BC](td3.jl) | 延迟策略更新、行为克隆损失、阻断 Q 缩放系数的梯度 |
| [ICM](icm.jl) | 逆向分类、前向特征预测、切断前向目标的梯度、更新前的内在奖励 |
| [双表 Q 学习](double_q.jl) 与[优先扫描](sweeping.jl) | 跨表选动作和估值、前驱重定向、自环、阈值、更新预算与溢出检查 |

## Batch AW 策略优化、风险与探索

[六个新增示例](../examples/RL_EXPLORATION.md)使用原有 Julia 与 Flux 环境，所有接口均由 `JuliaFunRL` 导出。

| 实现 | 训练时保留的信息 | 核对方法 |
| --- | --- | --- |
| [连续动作 PPO](continuous_ppo.jl) | 压缩前动作、旧对数密度和价值 | 解析密度与梯度，填充和紧凑批次对照，KL 早停 |
| [隐式分位数网络 IQN](iqn.jl) | 当前、目标与选动作的独立分位样本 | 逐项核对 Huber 梯度，对照全分布和最差 20% 的均值 |
| [行为克隆与离散 BCQ](bcq.jl) | 日志动作、行为概率和目标 Q | 固定模型切换阈值，对照多步目标和未记录动作计数 |
| [SARSA(λ) 与 Watkins Q(λ)](traces.jl) | 同一轨迹内各状态动作对的累积资格迹 | 五步延迟奖励、并列最优动作、截断与终止 |
| [UCB1、Thompson Sampling 与 EXP3](bandits.jl) | 经验均值、Beta 后验或对数权重 | 同一奖励序列上的累计伪遗憾 |
| [随机网络蒸馏 RND](rnd.jl) | 冻结目标和预测器的更新前误差 | 对照单热输入下的解析衰减，检查目标权重不变 |

## Batch AV 新增训练接口

[五个 CPU 示例与实测结果](../examples/RL_CONTROL.md)给出运行命令、数据生成方式和评估限制。入口统一从 `rl_final.jl` 导出，单元测试由 `rl_final_test.jl` 加载。

| 任务 | 训练入口 | 独立核对方法 |
| --- | --- | --- |
| 连续动作 | [TD3](td3.jl)、[SAC](sac.jl) | 解析求解两步调节器，比较 201 个起点的平均代价 |
| 离线数据 | [离散 CQL 和 IQL](offline_rl.jl) | 移除一个动作，统计策略在各个状态选择该动作的次数 |
| 回报分布 | [QR-DQN](quantile_dqn.jl)、[Rainbow](rainbow.jl) | 核对分位数梯度、分布投影、优先级回写与实际路线 |
| 表格更新 | [Expected SARSA 和 Dyna-Q](planning.jl) | 复算策略期望、Bellman 残差和已观测状态动作对的规划次数 |

## 主要问题与修正

| 范围 | 原实现风险 | 统一实现 |
| --- | --- | --- |
| 全部训练循环 | 环境交互可能无上限运行，导入 notebook 即可能开始长训练 | 核心模块只定义算法，不产生导入副作用；训练入口可自行设置 episode step 上限 |
| DQN 系列 | 多处写死 4 个动作；回放使用 `Any`；epsilon、target sync 和损失定义不一致 | 动作数来自模型/配置；类型稳定的环形回放；统一线性 epsilon、Huber loss、hard/Polyak target update；Round 54：导出 `td_errors`；Round 75：`exponential_epsilon_schedule` |
| Double/Dueling/PER/N-step | 各文件各自复制 batch 与 target 逻辑，终止状态和 n-step 折扣容易漂移 | `dqn_targets` 统一处理 Double Q、terminal mask 和逐样本 `n_steps`；PER 返回归一化 IS 权重 |
| Distributional DQN | C51 投影边界与整数 atom 落点容易丢失概率质量 | 严格检查等距 support 和输入分布，并显式处理 `lower == upper` |
| Noisy DQN | 噪声层与普通 Dense 混杂，评估阶段行为不明确 | Factorized Gaussian `NoisyDense`，支持显式重采样和关闭噪声 |
| REINFORCE/A2C/PPO | 常量 advantage 标准化可能除零；log-softmax/entropy 重复且数值路径不统一 | 稳定的 advantage RMS 标准化；共享 log-probability、entropy、GAE；PPO 同时返回 KL 和 clip fraction；Round 45：GAE 区分 truncation / termination，并提供 `explained_variance`；Round 65：导出 `approximate_kl` / `policy_clip_fraction`；Round 88：`n_step_returns`；Round 97：`importance_sampling_ratio`；Round 106：`clipped_importance_ratio` |
| Retrace/ACER | ACER 只保存所选动作的 behavior probability，无法正确计算全动作 bias correction | `acer_loss` 要求完整 behavior-policy 概率矩阵，实现截断 IS、全动作 correction、熵和平均策略 KL |
| DDPG | OU 噪声按标量生成，多维动作共享同一噪声 | `OUNoise` 按动作维度维护状态；actor/critic loss 与 target 计算独立可测 |
| TRPO | 替换模型可能使优化器引用失效，共轭梯度还需处理退化分母 | 保留共轭梯度和回溯线搜索工具。已知有限 MDP 可另用 `tabular_trpo` 解析求解局部 Fisher 方程，按代理目标和实际 KL 散度决定是否接受候选步 |
| DPO/GRPO | 偏好差值与组内 reward 相同时容易产生不稳定结果 | DPO 使用稳定 `logsigmoid`；GRPO 共用零方差安全的组内标准化 |

## 已删除旧文件映射

| 原文件 | `rl_final.jl` 对应实现 |
| --- | --- |
| `q_learning.jl`, `sarsa.jl` | `GridWorld`, `TabularAgent`, `q_learning_update!`, `sarsa_update!` |
| `dqn.jl`, `double_dqn.jl`, `warm_start_dqn.jl` | `ReplayBuffer`, `prefill!`, `DQNConfig`, `dqn_targets`, `dqn_update!` |
| `dueling_dqn.jl`, `dueling_double_dqn.jl` | `DuelingNetwork` + Double-Q target |
| `per_dueling_double_dqn.jl` | `PrioritizedReplayBuffer`, `update_priorities!`, weighted Huber loss |
| `nstep_dqn.jl` | `NStepAccumulator` + per-transition n-step discount |
| `distributional_dqn.jl` | `c51_expected_values`, `c51_projection`, `c51_loss` |
| `noisy_dqn.jl` | `NoisyDense`, `reset_noise!`, `enable_noise!` |
| `policy_gradient.jl`, `reinforce.jl` | `discounted_returns`, `reinforce_loss` |
| `a2c.jl` | `ActorCriticNetwork`, `generalized_advantages`, `actor_critic_loss` |
| `ppo.jl` | `ppo_loss` |
| `retrace.jl`, `acer.jl` | `retrace_targets`, `acer_loss` |
| `ddpg.jl` | `OUNoise`, `ddpg_targets`, actor/critic losses |
| `trpo.jl` | `conjugate_gradient`, `backtracking_line_search` |
| `dpo.jl`, `grpo.jl` | `dpo_loss`, `grpo_advantages`, `grpo_loss` |

## 使用方式

从仓库根目录安装依赖并运行 RL 测试。最后一行 `JULIAFUN_TEST_TOTALS` 给出这次运行的统计，后文各批次的测试数仅对应当时的版本。

```bash
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl scripts/test_entry.jl rl/rl_final_test.jl
```

在仓库根目录启动 `julia --project=rl` 后可加载模块。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL
```

`rl_final_test.jl` 覆盖状态转移、学习目标、概率质量、损失有限性、网络维度、回放边界和数值优化工具。

## Batch H：梯度与回合边界修正

- **ACER 策略梯度**：`acer_loss` 曾对截断比率 `min(c, ρ)`、偏差修正权重 `[1 − c/ρ(a)]₊` 以及期望里的 `π(a)` 一并求导，主项梯度被乘上 `(1 + log π(a))`；`π(a) < 1/e` 时更新方向反转（4 动作均匀策略、优势为 +1 时所选 logit 的梯度为 +0.29，正确值为 −0.75）。现按 Wang et al. (2017) / OpenAI baselines 只对 `log π` 求导，损失数值不变；测试与解析参考梯度逐项比较。
- **DDPG / Retrace 目标**：`ddpg_targets` 逐元素计算，critic 的 `(1, batch)` 输出不再被广播成 `batch × batch` 矩阵（此前与 `ddpg_critic_loss` 组合时抛 `DimensionMismatch`）。终止步的 bootstrap 在算术前屏蔽（与 Round 134 的 DQN/GAE 一致），NaN/Inf 终止状态值不再污染目标。`retrace_targets` 同样屏蔽终止值，并增加 `truncated`：时间截断仍从 `next_state_values` bootstrap，但切断 trace，不把下一回合串入。
- **N-step 时间截断**：`push!(accumulator, transition; truncated=true)` 把剩余较短窗口作为非终止转移输出并清空队列。此前无法表达截断，残留转移会与下一回合拼接（例：state 1 → next_state 11，`n_steps = 3`）。

## 优势标准化的数值稳定性

`normalize_advantages` 先减去上下界中点，再按偏移的最大幅值缩放并中心化，避免大偏移下相邻浮点数的差异丢失。此前 `Float32[-1e30, 1e30]` 和 `Float64[-1e300, 1e300]` 的方差溢出后返回全零，导致策略梯度被丢弃。常数 `fill(0.1f0, 1000)` 也曾因均值舍入变成全 +1。现在这两类输入分别返回标准化的 ±1 和全零。非有限优势与非有限 epsilon 会抛出 `ArgumentError`，避免把无效训练数据静默转换成零。

补充回归覆盖 `Float32[1f8, nextfloat(1f8)]`、Float64 相邻数、矩阵形状与整数极值。整数输入先浮点化，避免 `abs(typemin(Int))` 溢出。标准差与 epsilon 的比较保留原始单位。

## Batch M 的 N-step 回放及目标精度

批量 `n_step_returns` 与流式 `NStepAccumulator` 现在用 Float64 计算折扣
和奖励项，并保留求和的多个浮点余项，最后才写入 Float32 reward/return。
原先 `[floatmax(Float32), 1, -floatmax(Float32)]` 的三步奖励会变成 0；
两个最大值再减一个最大值则会先溢出为 Inf。多层抵消
`[m, 1e20, 1, -m, -1e20]` 也保留最终奖励 1。折扣不再先按 Float32
下溢再乘奖励，例如 `0.5^150 * floatmax(Float32)` 保留约 2.38e-7。

流式窗口在提交之前先计算全部待输出转移。任一窗口的最终 Float32 reward
无法表示时，队列保持原样，调用方可以纠正末步后重试。该保证覆盖终止和
时间截断的整组尾窗口，避免先输出一个成功窗口后，后续失败留下半清空队列。
Transition 构造器同时拒绝转换成 Float32 后溢出的 reward，累加器也会在
入队前拒绝绕过外层构造器产生的非有限 reward。

批量 N-step 只读取实际参与 bootstrap 的值。终止、零折扣、长度不足的
尾窗口和未选中的向量位置无需有效 bootstrap；形状仍会校验。原有终止/
时间截断以及窗口实际步数约定保持不变。

DQN 目标按 transition 扁平化 rewards、terminated 和 n_steps，避免
`1×batch` 数组与向量广播成 `batch×batch`。每条转移仍返回一个目标，
Double DQN 与终止屏蔽保持兼容。折扣与 Q 值先在较宽类型中相乘，必要时将
折扣幂与 Q 幅值合并到 log 空间，避免折扣自身的下溢吞掉有效 bootstrap。
例如 Float64 最大 Q 值乘 `0.5^1075` 仍约为 4.44e-16。
DQN 输出保留 target Q 数组原有的共同浮点类型，N-step reward/return
继续采用原有 Float32 约定。

旧实现的第一组定向测试有八项缺陷断言失败、一项已有校验通过，另三个
DQN 布局/下溢断言全部失败。新增回归覆盖批量/流式结果一致性、多个尺度
抵消、较晚尾窗口失败后的事务性、长折扣、无效和未使用的 bootstrap、
Float32/Float64 输出类型及 Double DQN 的 row-batch 输入。

折扣乘积及 log 回退仍受浮点舍入影响。本轮验证为 CPU 模块和回放 benchmark，
未执行完整训练或 GPU。

Batch M 当时的 RL CPU 模块测试 330/330 通过，其中新增 64 条断言。
现有 replay benchmark 的 smoke 校验通过，固定随机种子的采样索引一致，
归一化重要性权重在 rtol=1e-6 内匹配参考实现。

## DQN 端到端批形状复核

`gather_actions`、`td_errors`、`dqn_loss` 和训练入口现在按列主序将
actions、targets 和 weights 转成每转移一个元素的批向量。向量、1×batch
行矩阵和 batch×1 列矩阵使用相同的语义，不再因广播得到 batch×batch
残差。gather/TD residual 的输出始终是批向量。训练入口也接受以行矩阵
保存的 Transition 批次。target 的原有 Float32 有限性约定保持不变。

旧 weighted Huber 将行 weights 与向量 errors 广播后，会计算损失总和并
忽略各样本的相对权重。原 errors=[1,3]、weights=[1 0] 的正确结果是 0.5，
旧结果是 3。现在先按最大权重缩放再归一，并在与逐样本损失相乘前完成
归一，避免有限 Float32/Float64 大权重的和或乘积溢出。

Huber 使用等价公式，令 q=min(abs(error),delta)，损失为
q*(abs(error)-q/2)。这避免了计算不应使用的巨大平方项。旧实现对
Float32 最大有限误差的前向损失可有限，但 Zygote 梯度会出现 NaN；
新梯度正确为 1。工作类型至少为 Float64，接近最大值的均值另按共同尺度
计算，稳定尺度与舍入修正不改变加权 Huber 的反传系数。

DQN 的 n_steps 现在只接受正的非 Boolean 整数，明确拒绝小数、1.0 这样的
浮点计数和 Boolean。actions 同样要求非 Boolean 整数索引。合法整数调用
及模型训练接口保持兼容。

可在仓库根目录使用 `julia --project=rl` 执行下例。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL
q = Float32[1 4; 2 8]
loss, residuals = dqn_loss(q, [2 1], Float32[1 2]; weights=Float32[1 0])
@assert loss == 0.5
@assert residuals == Float32[1,2]
```

新回归除形状等价性外，还检查 Zygote 梯度与解析值一致，包含零误差、
Float32/Float64 极大值和不同权重。真实 `dqn_update!` 使用相同初始 Dense
参数及 SGD，对比向量、行 weights 和整批行 Transition 的损失、返回 TD
residual 和更新后参数，三者一致。旧版十条定向回归有九条失败，另一次
DQN loss 因错误残差形状报维度错误。

这次端到端复核新增 60 条断言，当时的 RL CPU 模块测试 390/390 通过。
replay benchmark smoke 的固定索引与权重参考检查通过。未执行 GPU 或完整训练。

## Batch U 策略梯度、分布型 DQN 与完整小型训练

### 一条样本对应一个损失项

REINFORCE、Actor-Critic、PPO、GRPO、DPO、ACER 的标量批次在做算术前按相同顺序展开。
输入可以用向量、行矩阵或列矩阵。旧版在新旧策略完全相等时，仅将旧对数概率改成
一行，KL 就从 0 变成 13.31，解释方差也会从 1 变为 −1。现在两种布局逐项对齐。

[策略计算](policy_math.jl)先判断优势的正负，再对相应方向的对数比率裁剪。
零优势不会求出溢出的比率。诊断 KL 在接近零时用局部级数，差值 1e-8 时仍有
约 5e-17 的非零结果。未裁剪比率和 KL 以至少 Float64 计算，极大比率的真实值
超出范围时仍可能成为 Inf。零 KL 系数会跳过该正则项。
DPO 在相减时保留低位残差，避免两组共同的大负对数概率淹没较小偏好。
解释方差先分别平移，再比较缩放后的离差。输入的数值精度仍决定能否区分两条样本。

### 掩码、投影和更新

- 概率为零的禁止动作对熵和对应梯度贡献为零。C51 在归一化之前只取本条样本的动作。
  目标零质量的支撑点不会产生 `0 × -Inf`。无有限候选的分布会报错。
- C51 以实际存储的相邻支撑点插值。Float32 的 51 个等距支撑点在旧实现中
  即使奖励为零且折扣为 1，单位矩阵仍有 96 个元素改变。新实现对 21、51、
  101、501 个支撑点的单位投影逐位一致。终止或零折扣时只投影奖励本身。
- DQN 的单样本输入仍是二维特征矩阵。终止或零折扣时不调用后继状态网络。
  更新前检查梯度，避免在非有限导数下污染 Adam 状态。
- 直接复制和 Polyak 更新先准备完整结果，检查后再写入。后层形状不兼容时
  先前各层保持不变。Polyak 更新还检查参数路径并按更新前的值处理共享数组。
- 表格型更新以 Float64 计算有符号 TD 误差，Q 表仍按 Float32 存储。
  不可表示的更新在改写字典前拒绝。网格向外移动在坐标边界处保持原位。

### 网格世界验收

```sh
julia --startup-file=no --project=rl examples/gridworld_dqn.jl
julia --startup-file=no --project=rl examples/gridworld_dqn.jl --smoke
```

[训练示例](../examples/gridworld_dqn.jl)遍历 4×4 网格中 14 个非终止状态，
每个状态有四个动作。目标为 (4,4)，陷阱为 (2,2)，步进、到达、落入陷阱的奖励
分别是 −0.02、1、−1，折扣 0.9。独立图搜索计算到达目标的最短步数，
据此给出 56 个状态动作对的参考 Q 值。每个起点的贪心评估上限为 16 步。

快速版运行 16 轮表格备份和 16 次线性 Double DQN 更新。线性模型使用独热输入、
无偏置和零初始化，学习率抵消 56 项的批均值，逐轮更新目标网络。完整版另做三次
独立的 Dueling Double DQN 训练，每次用宽度 32 的网络、Adam 0.005、600 次
全批次更新，每 20 次同步目标网络。实测 Julia 1.12.6、Flux 0.16.10，单线程 CPU。

| 方法 | 走出最短路径的起点 | Q 值平均绝对误差 | Q 值最大绝对误差 |
| --- | ---: | ---: | ---: |
| 表格 Q-learning | 14/14 | 1.81e-8 | 3.26e-8 |
| 线性 Double DQN | 14/14 | 1.81e-8 | 3.26e-8 |
| Dueling，种子 9601 | 14/14 | 0.000711 | 0.00444 |
| Dueling，种子 9602 | 14/14 | 0.001898 | 0.01488 |
| Dueling，种子 9603 | 14/14 | 0.009444 | 0.03645 |

所有状态动作都参与训练。这里检验损失、目标网络同步、梯度和贪心决策在一个
可完整枚举的任务上能否配合工作。没有留出环境，不据此推断探索效率或泛化能力。

## Batch V 多回合优势估计

`generalized_advantages` 接受一条向量或 `[时间, 批次]` 矩阵。
奖励、价值、下一状态价值、终止、截断和有效标志须同形。返回优势和
价值目标的形状与奖励相同。每列独立倒推。终止切断后续回报且不读取下一状态价值，
时间截断保留下一状态估值并切断后续回报。无效位置返回零并断开递推。
标准化只覆盖有效项，不影响价值目标。训练模块会拒绝有效位置的非有限数据。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL
rewards = Float32[1 10; 2 20]
advantages,targets = generalized_advantages(rewards,zero(rewards),zero(rewards),
    Bool[0 0; 1 1]; discount=1,lambda=1,normalize=false)
@assert advantages == targets == Float32[3 30; 2 20]
```

同一状态的价值可能很大。直接将小回报减掉大价值再加回来，会让价值目标变成零。
[共享实现](../shared/returns.jl)将下一步目标与估值分开保存，先消去相邻的
共同基线，再加奖励。即使当前回报为 1、基线为 1e30，目标也能保留为 1。
`rl` 与 `exp` 两套环境共用仓库中的 `shared/` 数值函数，复制模块时请保留此目录。

跨模块复测命令为 `julia --startup-file=no --project=rl benchmarks/rollout_consistency.jl`，
需预先实例化 `rl/` 和 `exp/` 两套环境。可加 `--smoke` 减少案例。
脚本分别检查 256 位精度的独立递推、C51 的概率质量与期望值、屏蔽位置的梯度、
有效位置与紧凑批次的梯度，以及 PPO 的有限差分。

## Batch W 从采样回合更新 PPO

[更新接口](ppo_update.jl)接受 `[特征, 样本]` 或 `[特征, 时间, 批次]` 的 CPU 状态。
动作、采样时的旧对数概率与价值、价值目标、优势及 `valid` 使用相同样本维度，
可在最前面加一个长度为 1 的维度。数据先复制到有效样本批次，更新过程不会
覆盖调用者提供的旧策略记录。模型应在采样和训练时使用相同的确定性前向计算。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL, Flux, Random
Random.seed!(17)
model = ActorCriticNetwork(3,2;hidden_dim=8)
state = Flux.setup(Flux.Adam(0.003f0),model)
x = randn(Float32,3,5,2)
a = [1 2;2 1;2 2;1 1;1 2]
prev = model(reshape(x,3,:))
old_logp = reshape(action_logprobs(prev.logits,a),5,2)
old_values = reshape(prev.values,5,2)
adv = randn(Float32,5,2)
targets = old_values + adv
stats = ppo_update!(model,state,x,a,old_logp,old_values,targets,adv;
                    epochs=2,batch_size=4,rng=MersenneTwister(17))
@assert stats.samples==10 && stats.updates==6
```

每轮重排全部有效样本，保留不足整批的尾批。`max_grad_norm` 默认 0.5，
对 actor、critic 和共享网络的梯度整体缩放，传 Inf 可关闭。
`target_kl` 默认 Inf。若更新前或两轮之间的全批 KL 超出阈值，
则不再开始下一轮。已经完成的更新保留。每次写入前检查该小批损失和梯度。
返回的 `initial`、`final` 为同一份采样记录上的更新前后诊断，
另有实际轮数、更新次数、裁剪次数、最大梯度范数和最小缩放比例。
训练后的策略性能需另行评估。

### 可枚举的随机策略评估

运行 `julia --startup-file=no --project=rl examples/gridworld_ppo.jl`。
加 `--smoke` 只跑一个初始化的两轮训练。完整版从三个独立初始化分别训练
60 轮，每轮从 14 个非终止格各采样 4 个回合。回合最多 12 步，超时保留末值
bootstrap。采用 32 维共享隐藏层、折扣 0.9、GAE λ=0.95、Adam 0.003，
每轮最多 4 遍小批更新，批量上限 64，策略与价值裁剪均为 0.2，
梯度范数上限 0.5，KL 上限 0.025。没有用最优动作作训练标签。

[示例](../examples/gridworld_ppo.jl)逐起点执行贪心策略，并用完整非终止状态转移矩阵
P 计算随机策略回报。无限时域折扣价值解为 `(I-γP)⁻¹r`，用线性方程求解。
16 步内成功、掉入陷阱和仍未结束的概率单独递推。对起点均匀平均。
Julia 1.12.6、Flux 0.16.10、单线程 CPU 的实测如下。

| 种子 | 更新次数 | 梯度裁剪 | KL 提前停止轮数 | 训练前到达概率 | 训练后到达概率 | 训练后折扣回报 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9621 | 788 | 70 | 1 | 25.975% | 99.964% | 0.767429 |
| 9622 | 798 | 47 | 2 | 26.735% | 99.950% | 0.767703 |
| 9623 | 800 | 57 | 0 | 26.793% | 99.958% | 0.767559 |

最优折扣回报为 0.768631。三个种子的最终贪心策略均从全部 14 个起点走出最短路径，
随机采样仍有约 0.036% 到 0.050% 的概率进入陷阱。这是同一个训练网格的评估，
不表示对未见布局的适应能力。

## Batch AN 增量优先经验回放

[IndexedReplayBuffer](indexed_replay.jl) 适合在大容量回放池中反复采样和更新
优先级。保留原有 `PrioritizedReplayBuffer` 接口，两种实现都支持
`prefill!`、`push!`、`sample_batch` 和 `update_priorities!`。
原实现显式指定插入优先级时也省去了对全池最大值的扫描。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL, Random
b = IndexedReplayBuffer{Transition{Int}}(100_000; rng=MersenneTwister(55))
prefill!(b, (Transition(i,1,1,i+1,false) for i in 1:100))
batch, slots, weights = sample_batch(b,64; beta=0.4)
errors = [0.01f0 * t.state for t in batch]  # 示例误差，训练时用实际 TD 误差
update_priorities!(b,slots,errors)
```

- 写入的原始优先级为 `abs(error)+epsilon`。插入时省略 `priority`
  则采用当前最大优先级，空池取 1。抽样有放回，概率与原始优先级的
  `alpha` 次幂成正比。重要性权重在本批内归一化，最大值为 1。
- 接入 DQN 训练时，向 `dqn_update!` 传入 `weights=weights`，用返回的原始 TD 误差回写优先级。无需再次给误差乘权重。
- `slots` 为物理槽位，回写前请确保相应数据尚未被覆盖。更新会先检查整批
  索引与误差，重复索引按最后一次写入取值。请通过接口修改池中数据。
- 每个子树用本地最大优先级归一化质量。更新时沿树向上重算，避免直接
  对极端优先级取幂产生无穷大，也能在移除主导项后恢复其它叶子的分布。
  极小相对质量仍可能在 Float64 中下溢。浮点累加顺序与普通 CDF 不同，
  边界附近的抽样结果可能有差异，复现实验时应固定实现和随机种子。
- 存有 N 项时，单次抽样、单项更新和摊销插入均为 O(log N)。树随数据增长，
  需要额外 O(N) 常驻内存。叶子容量按二次幂增长，扩容时会复制现有树。

[独立测试](test_indexed_replay.jl) 在四种 `alpha` 下用 256 位 BigFloat
直接计算累积分布和归一化权重，核对 320 轮写入、覆盖、回写和采样，
另覆盖零质量分支、极端尺度和失败时状态不变。

### 复用回放采样数组

三种回放池都可以把样本和物理槽位写入已有数组。两个优先回放池还会
写入批内归一化的重要性权重。返回的元组引用同一组输出，下一次复用时
会覆盖这些值。原有 `sample_batch` 接口与返回类型保持不变。

```julia
include("rl/rl_final.jl")
using .JuliaFunRL, Random
uniform = prefill!(ReplayBuffer{Int}(1000; rng=MersenneTwister(55)), 1:100)
flat = prefill!(PrioritizedReplayBuffer{Int}(1000; rng=MersenneTwister(55)), 1:100)
indexed = prefill!(IndexedReplayBuffer{Int}(1000; rng=MersenneTwister(55)), 1:100)

samples, slots = Vector{Int}(undef, 64), Vector{Int}(undef, 64)
weights = Vector{Float32}(undef, 64)
cdf = Vector{Float64}(undef, flat.capacity)

sample_batch!(samples, slots, uniform)                    # 返回样本和槽位
sample_batch!(samples, slots, weights, flat; cdf, beta=0.4)
sample_batch!(samples, slots, weights, indexed; beta=0.4)
```

输出长度必须相同，至少为 1，且不能大于当前池中样本数。输出数组、
CDF 工作区、回放存储和优先级数组之间不能共享内存。参数、尺寸或
数组别名验证失败时，输出、工作区、存储和随机数状态保持不变。
检查只覆盖传入的数组及回放池自身的存储。样本若包含可变数组，采样返回
原对象的引用。请单独分配输出与 CDF 工作区，避免借用样本内部数组。
要修改抽到的可变样本并保留池中原值，可先对样本使用 `deepcopy`。

普通优先回放逐项计算相对质量，直接写入累积分布表，再由抽到的最小
优先级计算权重归一化因子。每批只需要一个长度为 N 的 Float64 工作区。
省略 `cdf` 时自动分配。传入预分配数组时，每次只重建前 `length(flat)`
项，池增长、覆盖或优先级更新都能立即生效。此路径仍需 O(N) 扫描。
频繁更新的大池可用索引树避开整池扫描。

[回归测试](test_replay_sampling.jl) 用原有分配算法对照每批样本、槽位、
权重、完整累积分布和随机流，覆盖跨越分段求和边界、极端优先级、
更新、环形覆盖和验证失败。可从仓库根目录执行以下命令。

```sh
julia -O1 --startup-file=no --project=rl -e 'include("rl/rl_final.jl"); include("rl/test_indexed_replay.jl"); include("rl/test_replay_sampling.jl")'
julia -O1 --startup-file=no --project=rl rl/benchmark_indexed_replay.jl
```

[基准](benchmark_indexed_replay.jl) 在满池中每轮默认插入一项、抽取 64 项、
回写 64 个误差。先核对固定种子的样本、索引与权重，再预热并测量。
下表记录 Julia 1.12.6 单线程下每轮分配的字节数，使用原有 `sample_batch`
调用方式。基准还报告 50 轮耗时中位数，共享 CPU 负载会影响用时。

| 池容量 | 优化前普通 CDF | 优化后普通 CDF | 索引树 |
| ---: | ---: | ---: | ---: |
| 1,000 | 36,752 | 10,664 | 2,592 |
| 10,000 | 324,752 | 82,664 | 2,592 |
| 100,000 | 3,204,752 | 802,664 | 2,592 |

单独测量纯采样时，先以相同种子核对十批结果并预热，再测量一次采样。
容量 100,000、批量 64 时，均匀、普通 CDF、索引树的分配接口分别使用
1,152、801,544、1,472 字节。三者复用输出及所需工作区后，在上述
三种容量下测得的采样分配均为 0 字节。测量不含建池、预分配数组和
模型训练。
