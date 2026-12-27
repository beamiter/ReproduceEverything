# Ape-X DQN 如何学会等待

有两个选择。动作 1 立即得到 0.5 分，动作 2 在两步后得到 1 分。两条路都走满三步，后两步的动作不改变收益。第一步该怎么选？

[实验程序](apex_dqn.jl)让两个 Julia 工作进程分别以 0.1 和 0.8 的概率随机选动作。它们把经验和初始优先级交给主进程。主进程维护一个共享的优先回放池，边接收数据边更新同一张网络。这个 CPU 小实验复现了 [Horgan 等人的 Ape-X](https://arxiv.org/abs/1803.00933) 中分布式采集和集中式优先回放的配合。这里的进程在同一台机器上运行。

## 运行实验

在仓库根目录使用 Julia 1.12.6。首次安装锁定的依赖后，训练可离线运行。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/apex_dqn.jl
```

默认使用种子 941 到 945，每个种子分别训练两次。两次沿用相同的网络初始化、回放和采集随机种子，只改变折扣系数 γ。第一步的两个动作价值为 0.5 和 γ²。分界点是 γ = √0.5，约等于 0.7071。

| γ | 立即领取的价值 | 等待的价值 | 最优选择 | 训练后选对的种子数 | 全部动作价值的最大绝对误差 |
| ---: | ---: | ---: | --- | ---: | ---: |
| 0.5 | 0.5 | 0.25 | 立即领取 | 5/5 | 1.073 × 10⁻⁵ |
| 0.9 | 0.5 | 0.81 | 等待 | 5/5 | 2.885 × 10⁻⁶ |

表中误差取自[逐次训练日志](../evidence/rl-apex/results.txt)。每次训练结束后，程序同时检查首步的贪心选择和全部十个动作价值，最大绝对误差必须小于 0.02。网络用五维独热向量表示状态，经无偏置线性层输出两个动作的价值。每个参数都可以和下面的解析解直接比较。

| 动作 | 初始状态 | 已领取，剩两步 | 等待中，剩两步 | 已领取，剩一步 | 等待中，剩一步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5 | 0 | γ | 0 | 1 |
| 2 | γ² | 0 | γ | 0 | 1 |

日志中 `delayed_eps_0.1` 和 `delayed_eps_0.8` 统计两个进程在训练时选择等待的回合数，包含探索动作。`greedy` 是训练结束后网络在初始状态选择的动作。

例如，γ = 0.9 时，汇总五个种子的 640 个回合，探索率 0.1 的进程选择等待 502 次，探索率 0.8 的进程选择等待 350 次。后者有 80% 的概率均匀随机选择两个动作，因此在采集时仍会频繁立即领取。两者共同训练出的网络最终在五个种子中都选择等待。

## 一条经验如何影响训练

1. [采集进程](../rl/apex_actor.jl)接收在线网络和目标网络的快照。每次决策产生一条两步转移，尾部不足两步时保留实际长度。真正终止时不再自举，达到步数上限时仍使用末次观测。
2. 采集进程用 Double DQN 计算初始 TD 误差。以等待路线为例，前两步的奖励都是零，在线网络在最后一个状态选动作，目标网络为该动作估值。两步目标是这项估值乘以 γ²。
3. [主进程](../rl/apex.jl)接收一批结果，给刚完成采集的进程派发下一批，再把转移写入[索引回放池](../rl/indexed_replay.jl)。各条经验按自身的绝对 TD 误差加 10⁻⁵ 设置初始优先级。抽样概率与优先级的 0.6 次方成正比。
4. 每次有放回地抽取 32 条经验，重要性权重参数 β = 0.4，使用加权 Huber 损失和学习率 0.8 的梯度下降。一次更新后对同一批训练目标重新计算当前 Q 值，用未乘重要性权重的 TD 误差更新优先级。每 32 次更新把在线网络复制给目标网络。

每个进程采集 8 批，每批 16 个回合。合计 256 个回合、768 条转移，恰好填满回放池。每收到一批就训练 16 次，总计 256 次更新。两个进程各自最多有一批在途。默认模式只有主进程写回放池，抽样到写回期间不会被另一批数据覆盖。

## 交付顺序与策略滞后

默认把进程编号顺序 `[2, 2, 1, 1]` 重复四次。网络种子为 s，回放种子为 s + 1，采集起始种子为 s + 2。派发时记录在线网络已完成的更新次数，收到结果时用最新次数减去这个版本号，就得到 `lag_updates`。默认实验中最大滞后为 48 次更新。可在 `next_apex_batch!` 中传入 `max_lag`，超过上限的批次会消耗采集配额并返回 `accepted=false`，不会进入回放池。

省略 `arrival_order` 时，主进程先处理最早交回的批次。固定种子无法决定两个进程的完成顺序。可运行下面的单组实验，记录实际顺序并按原顺序重新训练。

```sh
julia -O0 --startup-file=no --project=rl examples/apex_dqn.jl --live
```

[一次自由交付实测](../evidence/rl-apex/live.txt)使用种子 941、γ = 0.9。进程 2 先交回第一批，随后两进程交替交付，最大滞后为 32 次更新。程序只记录交付顺序用于重训，重新初始化网络、优化器、环境与回放池。重训后 16 份批次报告、两进程的等待次数和 10 个未取整的动作价值逐项相同。再次自由运行时，交付顺序可能变化。

调用方应使用相同的采集和学习折扣系数，在 `finally` 中调用 `close(stream)` 等待并丢弃尚未读取的结果，再释放自己创建的进程。采集失败会使当前流失效，先前已入库的批次仍可读取。

[单回合测试](../rl/test_apex_actor.jl)用手算值核对多步回报、终止、截断和 Double DQN 选动作。[双进程测试](../rl/test_apex_workers.jl)检查网络快照、初始优先级、旧批次过滤、采集失败和一次可手算的学习更新。

## 让独立进程维护回放池

用种子 941、折扣系数 0.9 和固定交付顺序，从零训练两次。第一次把回放池放在主进程，第二次由第三个 Julia 工作进程独立维护。两个采集进程把批次交给主进程，主进程按交付顺序转发给[回放服务](../rl/apex_replay.jl)。回放池、优先级索引树和采样随机数生成器保留在服务进程中。网络、梯度计算和优化器留在主进程。

```sh
julia -O0 --startup-file=no --project=rl examples/apex_dqn.jl --remote
```

[本次实测](../evidence/rl-apex/replay.txt)的四个进程都在同一台机器上。程序按更新次序逐项比较，遇到差异会报告首次出现差异的更新编号和字段。

| 核对内容 | 本地与独立进程一致的数量 |
| --- | ---: |
| 采样槽位、重要性权重、损失和 TD 误差 | 256/256 次更新 |
| 采集报告 | 16/16 批 |
| 最终动作价值（取整前） | 10/10 项 |

每次抽样 32 个位置，共抽样并写回 8,192 次。有放回抽样允许同一个槽位重复出现。回放池恰好容纳 768 条转移，这次对照中没有发生覆盖。

### 训练过程中槽位被覆盖时

`sample_batch(service, n)` 返回转移、回放键和重要性权重。每个键记录回放池身份、物理槽位和经验写入编号。采样、入库和优先级写回分别由服务串行处理，计算梯度期间其他任务仍能提交采集结果。

以容量 2 的回放池为例，第 1、2 条经验分别写入槽位 1、2。学习端抽到两条后，第 3 条经验覆盖槽位 1。此时调用 `update_priorities!(service, keys, errors)`，服务只更新仍在槽位 2 的经验，返回 `(updated=1, stale=1)`。即使两条经验数值完全相同，编号也能区分新旧。[回归测试](../rl/test_apex_replay.jl)还检查了整圈覆盖、重复抽样、不同回放池的键以及含非有限误差的写回请求。

使用 `start_apex_replay(pid, capacity; seed)` 时，先在该工作进程加载 JuliaFunRL。在创建服务的进程中将句柄传给 `next_apex_batch!` 和 `apex_replay_update!`，用 `apex_replay_stats(service)` 查看容量、已用槽位和累计计数。训练结果里的 `indices` 仅用于对照，手动更新优先级需要传入抽样时的原始键。

等所有读写任务结束后调用 `close(service)` 释放回放池，再回收工作进程。进程退出时，尚未保存的数据会丢失。如果优化器已经完成更新，随后的优先级写回失败不会回滚这次模型更新。

## 从断点更换回放进程

回放池恢复后，下一批抽到的经验能否与连续训练相同？运行下面的实验。它先在主进程使用本地回放池做连续训练，再以相同种子和交付顺序重训，中途移除独立回放进程。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia -O0 --startup-file=no --project=rl examples/apex_dqn.jl --restore
```

本次使用四个同机 Julia 工作进程。两个采集进程不断开，另两个先后维护回放池。主进程保留网络、优化器和已派发的采集任务。第 8 批结束时，第 128 次更新的优先级写回和目标网络同步均已完成。程序把回放池保存到主进程的临时目录，移除原工作进程，确认它已经退出，再让备用进程加载文件。

| 时刻 | 池内经验数 | 累计抽样位置数 | 累计成功写回数 |
| --- | ---: | ---: | ---: |
| 第 128 次更新后 | 384 | 4,096 | 4,096 |
| 备用进程加载完成 | 384 | 4,096 | 4,096 |
| 第 256 次更新后 | 768 | 8,192 | 8,192 |

[实测记录](../evidence/rl-apex/restore.txt)中，恢复后的第 129–256 次更新与连续训练逐次相同。每次都比较了抽样槽位、重要性权重、损失和 TD 误差。全部 16 份采集报告和最终 10 个动作价值也逐项相等。

### 保存和读取文件

调用 [`save_apex_replay(path, service)`](../rl/apex_restore.jl) 前先暂停入库并完成当前更新的写回。文件保存在调用方的文件系统中。请指定尚不存在的路径，保存成功后原服务仍可使用。示例退出会清理临时目录，需要长期保留时可在自己的训练程序中指定持久目录。

`load_apex_replay(path, pid)` 在已加载 JuliaFunRL 的工作进程上创建独立回放池，返回新的服务句柄。恢复内容包括物理槽位中的转移、已加偏移量的优先级、采样器随机状态和累计计数。程序按原槽位重建优先级树，不会再次添加偏移量。新池拒绝旧池的抽样键，即使两次运行复用了同一进程编号，也需要重新抽样才能写回。

**只加载来自可信来源、由相同代码和环境保存的文件。** 读取时先核对格式、Julia 和 Flux 版本、平台以及文件负载的 SHA-256，再执行 Julia 反序列化。摘要可检测文件损坏，无法证明来源。[断点测试](../rl/test_apex_restore.jl)还检查了空池、多次覆盖后的续写位置、旧键失效、文件截断和无效优先级。

`--restore` 的断点只保存回放池。学习端和采集端必须与它处在同一训练进度。演练在已知的批次边界更换进程，未覆盖更新中途突然崩溃、学习进程重启或整机掉电。

## 跨会话核对抽样

在仓库根目录运行[启动脚本](apex_restart.jl)。它依次启动两个独立的 Julia 会话执行[测试](test_apex_restart.jl)。第二个会话只读取第一个会话在私有临时目录中生成的可信断点和对照文件。脚本退出时自动清理该目录。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia -O0 --startup-file=no --project=rl examples/apex_restart.jl
```

第一个会话向容量为 5 的池中写入 14 条经验，保存断点，再连续抽样 32 批，每批抽取 5 个位置并写回优先级。第二个会话加载断点，先验证旧会话的抽样键会被拒绝且计数不变，再重复这 32 批操作。[实测记录](../evidence/rl-apex/restart.txt)显示，每批的转移内容、槽位、经验写入编号和重要性权重均与连续运行逐项相同，最终计数也一致。

测试还在连续抽样期间并发保存另一份断点。恢复时根据累计抽样数确定已完成的批数，核对下一批是否与对照序列中对应的一批完全相同。这项测试只验证回放池跨会话恢复，未重启学习器或恢复训练。

## 恢复整个训练会话

在仓库根目录运行[训练断点示例](apex_resume.jl)，为 `--save` 指定尚不存在的文件。第一条 Julia 命令保存断点后退出，第二条在新会话中启动两个采集进程和一个回放进程。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia -O0 --startup-file=no --project=rl examples/apex_resume.jl --save payout.jls
julia -O0 --startup-file=no --project=rl examples/apex_resume.jl --verify payout.jls
```

示例在第 7 批结束时暂停，此时在线网络已更新 112 次，目标网络上一次同步在第 96 次。调用 [`save_apex_training(path, learner, stream, service)`](../rl/apex_restore.jl) 前先暂停其他读写并完成优先级写回。文件保存两个网络、优化器动量、训练配置、计数、批次报告、回放池和剩余交付顺序。保存时会收齐在途结果，按逻辑编号分别是采集者 1 的第 4 批和采集者 2 的第 5 批，留待恢复后按序入库。

`load_apex_training(path, make_env, pids, replay_pid)` 返回学习器、采集流和回放服务。只需续训时，把第二条命令的 `--verify` 换成 `--resume`。训练结束后先关闭采集流和回放服务，再回收工作进程。

`--verify` 会先从零连续训练一遍作为对照，再交换两个采集进程的分工并从断点恢复。已采集的两批保留原生产进程编号，之后的请求才发给新进程。[训练循环](apex_dqn.jl)逐批检查进程归属。两次运行按逻辑采集者比较报告，单独核对第 113 至 256 次更新的抽样位置、权重、损失和 TD 误差，以及最终选择延迟奖励的次数、动作价值和回放计数。详见[训练验证日志](../evidence/rl-apex/training.txt)。

只加载自己在同一台机器、相同代码和 Julia 环境下生成的可信文件。逐次对照依赖已记录的交付顺序，自由交付时后续顺序可能改变。`apex_resume.jl` 需要手动保存和恢复。要在学习进程退出后自动重启，请使用下面的监督脚本。

## 学习进程退出后自动续训

在仓库根目录用相同的代码和 Julia 环境运行两次[监督脚本](../scripts/apex_supervisor.py)。每次指定一个尚不存在的目录，脚本会创建私有目录，分开保存各次尝试的日志和训练断点。

```sh
run=$(mktemp -d)
python3 scripts/apex_supervisor.py "$run/baseline"
python3 scripts/apex_supervisor.py "$run/restart" --crash-after 149
cmp "$run/baseline/result.log" "$run/restart/result.log"
```

默认每 4 批保存一次断点（`--interval 4`），每批更新 16 次。第二次运行让首个[学习进程](apex_supervised.jl)在第 149 次更新写回优先级并记录摘要后以状态码 86 退出。这个退出点在检查是否同步目标网络或保存断点之前。最近的完整断点位于第 8 批末尾，即第 128 次更新。新进程从第 129 次更新开始，重算第 129 至 149 次共 21 次更新。监督脚本逐项核对这些更新的 SHA-256 摘要，遇到差异就停止。

训练成功后，`result.log` 保留每次更新的一条摘要和最终报告。`cmp` 无输出且退出码为 0 表示两份文件逐字节一致。每条更新摘要覆盖抽样槽位、重要性权重、损失、TD 误差、优先级写回计数及两个网络的权重。最终摘要还包括按逻辑采集者归一的 16 份报告、未取整的 10 个动作价值和累计计数。详见[监督运行记录](../evidence/rl-apex/supervised.txt)和[逐次更新摘要](../evidence/rl-apex/updates.txt)。

若要定位差异，可用 `diff -u "$run/baseline/result.log" "$run/restart/result.log"` 查看首次分歧的更新编号。中断时每次尝试的原始输出都保留在 `attempt-N.log` 和 `attempt-N.err`。摘要使用本机数值的原始字节，跨平台或更换 Julia、Flux 版本时可能不同。

同机实测还用外部进程在第 8 批断点发布后向学习进程发送了 `SIGKILL`。启动第二个学习进程之前，已确认原学习进程和三个工作进程全部退出。

| 中断方式 | 中断前最后一次更新 | 重启后首次更新 | 重算次数 | 与连续训练一致的日志行 |
| --- | ---: | ---: | ---: | ---: |
| `--crash-after 149` | 149 | 129 | 21 | 258/258 |
| 外部 `SIGKILL` | 128 | 129 | 0 | 258/258 |

默认最多额外重启两次（`--max-restarts 2`）。默认重试条件是演练触发的退出码 86 和 POSIX 系统上学习进程收到的 `SIGKILL`。如果首个断点尚未发布，重试会从头训练。用户主动停止监督脚本、学习进程报错或重算结果不一致时，不再重试。

Linux 下会先清理上次尝试遗留的工作进程。自动重试需要监督脚本保持运行。尚未验证整机掉电后的恢复。

## 学习进程不再更新时自动重启

学习进程仍然存活却长时间没有完成新更新时，可用 `--stall-timeout` 启用超时重启。默认关闭。下面在第 149 次更新写回优先级、输出摘要后让首个 Julia 学习进程暂停，三个工作进程仍在运行。在仓库根目录执行。

```sh
run=$(mktemp -d)
python3 scripts/apex_supervisor.py "$run/baseline"
python3 scripts/apex_supervisor.py "$run/stalled" --startup-timeout 480 --stall-timeout 30 --stall-after 149
cmp "$run/baseline/result.log" "$run/stalled/result.log"
```

看到 `timeout=stall completed=149` 后，监督脚本先停止本次尝试，核对已发布断点和日志，再从第 8 批断点启动新进程。第 129 至 149 次更新共重算 21 次，每次的摘要都必须与第一次相同。详见[超时恢复实测](../evidence/rl-apex/stall.txt)。

第二次演练将暂停点设在第 128 次更新。此时第 8 批的最后一条更新摘要已经写完，断点仍未发布。监督脚本使用第 4 批断点，从第 65 次更新开始重算。64 次重复更新的摘要逐条相同，两次演练的最终 258 行日志都与连续训练逐字节相同。可用下面的命令复核。

```sh
python3 scripts/apex_supervisor.py "$run/boundary" --startup-timeout 600 --stall-timeout 60 --stall-after 128
cmp "$run/baseline/result.log" "$run/boundary/result.log"
```

正常训练时去掉 `--stall-after 149`。按本机负载调整两个时间限制，单位均为秒，须为有限正数。

| 阶段 | 计时规则 | 需要预留的时间 |
| --- | --- | --- |
| `timeout=startup` | 每次启动到首条完整更新，默认取 300 秒与 `--stall-timeout` 的较大值。可用 `--startup-timeout` 指定 | Julia 编译、启动工作进程、恢复断点和首次更新 |
| `timeout=stall` | 从观察到完整更新起，每条有效的新更新重新计时，直到学习进程退出 | 采集、训练、保存断点，以及末次更新后的汇总与进程退出 |

[监督脚本](../scripts/apex_supervisor.py)按顺序核对 `attempt-N.log` 中的更新编号和摘要。未写完的末行、标准错误输出和最终报告都不会延长时限。完整行格式异常、重算不一致或清理失败时脚本停止。超时与其他可重试的退出共用同一个 `--max-restarts` 上限，耗尽次数后保留目录供排查和手动恢复。

`--stall-after` 仅用于演练，取值为 1 至 255，与 `--crash-after` 互斥。演练暂停一小时，因此需指定小于 3600 秒的 `--stall-timeout`。若在指定更新前就超时，脚本会报告未观察到预定暂停。可先调大相应时限，再换新目录演练。

## 离线复核训练记录

训练退出后，在仓库根目录用 [Python 脚本](../scripts/apex_audit.py)复核已有的私有目录。沿用[超时实验](#学习进程不再更新时自动重启)中的 `run` 变量。第一条命令与本机连续训练比较，第二条与[仓库归档](../evidence/rl-apex/updates.txt)比较并输出 JSON。

```sh
python3 scripts/apex_audit.py "$run/stalled" --reference "$run/baseline/result.log" --require-complete
python3 scripts/apex_audit.py "$run/boundary" --reference evidence/rl-apex/updates.txt --require-complete --json
```

脚本只用 Python 标准库。它以只读方式打开目录并取得 POSIX 排他锁，校验 `run.json` 中的来源摘要和平台信息，逐次核对更新编号、重复更新的摘要、断点边界和最终报告。运行中的目录会被拒绝。复核时请使用原来的实验源码和项目清单，无需安装 Julia。

| 超时位置 | 第二次尝试起点 | `replayed_updates` | 与归档相同的行数 |
| --- | ---: | ---: | ---: |
| 更新 149 后 | 129 | 21 | 258/258 |
| 更新 128 后，保存第 8 批前 | 65 | 64 | 258/258 |

复核这两次[实测](../evidence/rl-apex/stall.txt)时，程序分别检查了 3 份断点的文件头、负载校验和及 `run.json` 中的整文件摘要。若最后一次尝试尚未写回摘要，JSON 报告中的 `recorded` 为 `false`。`recorded_checkpoints` 只统计已有整文件摘要的断点。程序不反序列化模型，也无法凭摘要确认文件来源或证明模型可恢复。

- `status=complete` 表示 `result.log` 与各次尝试的更新和最终报告一致。指定 `--reference` 时还会核对给定的完整日志。跨平台数值可能不同，建议优先用同机连续训练作参考。
- `status=interrupted` 表示尚无 `result.log`。`observed_updates` 是所有尝试中有完整记录的最大更新编号，`resume_at` 是按最新断点恢复时的下一次更新。未写完的末行不参与比较。`reference.matching_rows` 只统计已经观测到的完整行。
- 默认情况下，上述两种状态通过校验都返回 0。自动验收请加 `--require-complete`，这会让中断状态返回 1。日志分歧、断点损坏或目录占用也返回 1。加 `--json` 后可读取 `ok` 和失败时的 `error`。

## 在另一台机器复核更新记录

如果只想让同事核对重算的更新和最终结果，可以把[上面的本地复核](#离线复核训练记录)导出为一个 JSON 文件。沿用超时实验的 `run` 变量，在仓库根目录执行。

```sh
python3 scripts/apex_audit.py "$run/stalled" --export stall-review.json --require-complete
```

请指定运行目录以外的新文件。脚本先锁定目录，复核日志与断点，通过后才写入[审阅包](../scripts/apex_bundle.py)。文件只含完整的更新和报告行、各次尝试的批次边界、演练中断位置、运行状态和摘要。模型、断点文件、未写完的末行、标准错误、私有路径和参考日志均不随包导出。请保持文件原样，重新排版也会改变摘要。文件上限为 16 MiB。

接收方只需要仓库 `scripts/` 下的 Python 脚本和审阅包，无需原运行目录、Julia 或原机环境。下面额外使用[归档日志](../evidence/rl-apex/updates.txt)作参考。示例摘要对应本次第 149 次更新暂停的实测包。复核自己的文件时，请把 `--sha256` 后的值换成通过独立渠道收到的 `bundle_sha256`。

```sh
python3 scripts/apex_audit.py --bundle stall-review.json \
    --sha256 af042dbb2ebda32b73252b786f4c9f7db888c28c514527ad7dc3cf68907892e8 \
    --reference evidence/rl-apex/updates.txt --require-complete --json
```

`--sha256` 核对整个文件，`--reference` 逐行比对训练结果。两项均可省略。脚本始终检查包内摘要、更新顺序、重算一致性及各次尝试的边界。对已完成的记录，它会从各次尝试重建 258 行输出，并核对 `trace_sha256`。输出中的 `trace_only=true` 表示仅复核日志。批次编号来自包内记录，接收方无法据此确认断点可恢复。包内摘要也无法证明文件来源。

导出和检查中断记录时都去掉 `--require-complete`。下表在仅有 Python 脚本和参考日志的独立目录中复核了四份包。后两份来自前两次实测的副本，各自只保留第一次尝试和当时已发布的断点。

| 记录 | 文件大小（字节） | 与参考一致的完整行 | 已核对的重复更新 |
| --- | ---: | ---: | ---: |
| 更新 149 后超时，已完成 | 27,337 | 258 | 21 |
| 更新 128 后超时，已完成 | 31,430 | 258 | 64 |
| 仅保留至更新 149 | 14,568 | 149 | 0 |
| 仅保留至更新 128 | 12,552 | 128 | 0 |

## 交叉比对多份审阅包

[比对脚本](../scripts/apex_compare.py)先单独验证每份包，再按更新编号比较所有可见记录，包括各次重算后留下的最长前缀和最后两行报告。接收方只需 Python 标准库和脚本。沿用上一节的 `stall-review.json`，从另一次演练导出第二份包，即可在没有参考日志时比较两次训练。

```sh
python3 scripts/apex_audit.py "$run/boundary" --export boundary-review.json --require-complete
python3 scripts/apex_compare.py stall-review.json boundary-review.json --require-complete
```

输入至少两份包，编号从 1 开始，顺序与命令行相同。也可以直接使用仓库中的[四份实测审阅包](../evidence/rl-apex/review/)对照归档日志，无需先完成本机训练。

```sh
review=evidence/rl-apex/review
python3 scripts/apex_compare.py "$review/stall.json" "$review/boundary.json" \
    "$review/stall-prefix.json" "$review/boundary-prefix.json" \
    --reference evidence/rl-apex/updates.txt --pairs --json > comparison.json
```

用浏览器打开本地的[更新覆盖图](../docs/apex_viewer.html)，点击“打开比对报告”并选择 `comparison.json`。拖动滑块或输入编号查看覆盖该次更新的审阅包，选中区间可跳到起点。若发生分歧，页面会列出首处分歧对应的包和参考日志分组。可用“保存离线副本”把图表和比对数据合并为一个 HTML 文件。页面只在本机展示命令行结果，不能代替原始日志校验。

这四份实测记录中，前两份已完成，分别重算 21 和 64 次。两份中断记录各自保留至更新 149 和 128。四份包的公共前缀为 128 次更新，全部 256 次更新均有至少两份包可核对。参考日志匹配 258 行，包含两行报告。

| `coverage.ranges` 更新区间 | 覆盖该段的包编号 |
| --- | --- |
| 1 至 128 | 1、2、3、4 |
| 129 至 149 | 1、2、3 |
| 150 至 256 | 1、2 |

- `coverage.covered_updates` 和 `ranges` 表示有记录的范围。`common_prefix_updates` 统计所有包从头一致的更新数，`cross_checked_updates` 统计至少两份包从头一致的更新数。两项均在首次分歧前停止。同一包中的重算只计一次，参考日志不增加覆盖。可用 `head -n 128 evidence/rl-apex/updates.txt | sha256sum` 复算本例的 `common_prefix_sha256`，摘要包含每行末尾的换行符。
- `records` 列出每包状态、文件摘要、演练中断位置、重算次数及完成时的 `trace_sha256`。默认允许混合或仅有中断记录，此时 `status=partial`。需确认每份包都有已发布结果时加 `--require-complete`。即使已看到 256 次更新，仍可能尚未发布。
- 出现分歧时，`first_conflict` 按内容将涉及的包分组，标注参考日志所在组。更新分歧给出 `update` 编号，末两行分歧以 `payout` 或 `completion` 标记。即使最短记录已经结束，仍继续比较其余记录。例如在第三份包的副本里改动更新 141 并重算包内摘要后，脚本定位到第 141 次更新，第一、二份与参考日志相同，第三份不同，第四份已结束。
- 验收看退出码和 JSON 的 `ok`。重复文件、损坏、分歧、没有共同更新或未满足完整性要求时均返回 1。脚本按整文件摘要拒绝重复输入，包括改名后的副本。不同文件可能来自同次训练，例如表中的中断副本。覆盖数不能证明有多少次独立实验，也不能确认来源或断点可恢复性。

### 逐对核对中断与分歧

一份记录提前中断或出现分歧后，其他包之间仍可能有更长的一致前缀。上面的 `--pairs` 会分别比较每一对包，也会逐包对照可选的参考日志。四份包和一份参考日志共有 10 对。在[覆盖图](../docs/apex_viewer.html)的“两两核对”中选择一份记录，再点击另一份即可查看。只需要全局结果时可省略 `--pairs`，避免输出随包数平方增长。

| 实测配对 | 一致行数 / 共同可见行数 | `pairs[].status` | 说明 |
| --- | ---: | --- | --- |
| 1 与 2 | 258 / 258 | `complete` | 两份结果均已发布，含两行最终报告 |
| 1 与 3 | 149 / 149 | `prefix` | 第三份在更新 149 中断 |
| 3 与 4 | 128 / 128 | `prefix` | 共同记录到更新 128 |
| 2 与参考日志 | 258 / 258 | `complete` | 第二份与归档逐行一致 |

JSON 中每对的 `left`、`right` 使用包编号，参考日志标为 `"reference"`。`overlap_rows` 为双方都有的行数，`matching_rows` 只计首次分歧前连续匹配的行，`matching_updates` 排除两行最终报告。只要有一方未发布结果，即使所有行都相同也只记为 `prefix`。无共同更新为 `insufficient`，出现分歧为 `conflict`。这些配对不改变全局退出码，也不能通过一份较短的前缀推断两份长记录一致。

发生分歧时，按 `first_conflict_row` 查找全局 `first_conflict` 或 `later_conflicts` 中的同一行。每个诊断按本行内容分组，`fields` 仅列出有区别的字段。`values` 和 `deltas` 与 `groups` 顺序一致。`baseline_group` 从 1 编号，有参考日志时采用它所在的组，否则取首个仍有该行的包所在组。

- 更新和完成报告给出原日志中的 `sha256`。它与整行的 `line_sha256` 含义不同。仅凭摘要无法定位具体网络权重或损失值的变化。
- 收益报告保留原始数值字符串。延迟选择次数保留分母 128，Q 值和最大误差按十进制计算本组减对照组的差。若无法精确表示差值则返回 `null`。数值相同而文本不同仍按字节判定分歧。

合成示例中，第三份记录在更新 141 出现分歧，第一份和第二份仍有 256 次一致更新。两者首次分歧在第 257 行，第二份的 `delayed_eps_0.1` 从 `89/128` 变为 `87/128`，`Q_now` 从 `0.5000003` 变为 `0.5000004`，相对参考日志分别差 `-2/128` 和 `1E-7`。仓库里的四份实测包仍保持原值。可运行以下命令检查归档记录与合成边界用例。

```sh
python3 -m unittest discover -s scripts/tests -p test_apex_compare.py
```

## 监督进程中断后继续训练

若监督脚本已经退出，在同一台机器上使用原来的源码、Julia 和 Flux 环境，指定原目录并加 `--resume`。脚本沿用原来的保存间隔，保留已有尝试的日志，先校验断点和更新记录，再为新尝试分配下一个编号。恢复时可以调整本次调用的 `--max-restarts`，不能再指定 `--crash-after` 或 `--stall-after`。超时设置仅对本次调用生效，恢复后仍需监测时请再次传入 `--stall-timeout`。

下面让学习进程在第 149 次更新后退出，禁止自动重试，等监督脚本退出后再单独启动。使用 POSIX 系统，在仓库根目录执行。首次运行前按[运行实验](#运行实验)安装锁定的 Julia 依赖。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=$(mktemp -d)
python3 scripts/apex_supervisor.py "$run/baseline"
python3 scripts/apex_supervisor.py "$run/paused" --crash-after 149 --max-restarts 0
wc -l "$run/paused/attempt-1.log"
```

第二条 Python 命令应报告 `restart limit reached after learner exit 86` 并返回 1。在同一个终端先复核中断记录。

```sh
python3 scripts/apex_audit.py "$run/paused" --reference "$run/baseline/result.log"
```

确认输出中的 `status=interrupted`、`observed_updates=149/256` 和 `resume_at=129` 后，再启动恢复。

```sh
python3 scripts/apex_supervisor.py "$run/paused" --resume
cmp "$run/baseline/result.log" "$run/paused/result.log"
```

恢复时应看到 `checkpoint_batch=8 resume_at=129`。最终文件共 258 行，包含 256 条更新摘要和两行报告。第 129 至 149 次更新会重新计算并核对，任意一项不同都会停止发布。未保存过断点时从第 1 次更新重算。

### 目录和校验范围

- 只恢复自己在本机生成的可信私有目录。需要 POSIX 目录锁和新版脚本生成的 `run.json`。已生成 `result.log` 的目录不会再次运行。旧版目录没有恢复记录，仍可查阅其中的日志。
- Linux 下，监督进程被强制结束后，[守护进程](../scripts/r2d2_guard.py)会清理当前学习进程和工作进程。如果提示 `run directory is in use`，请等旧进程退出后再恢复。
- [运行记录](../scripts/apex_run.py)保存实验代码、JuliaFunRL 源文件、项目清单的联合摘要以及平台信息。已结算的尝试还保存日志和新增断点的摘要。监督进程意外退出时，末次尝试可能尚未结算。此时先核对所有完整行与已发布断点的边界，丢弃未写完的末行。Julia 加载时另行检查断点格式、版本和内容摘要。
- 摘要只能帮助发现数据变化。请勿加载他人提供的断点或把运行目录开放给其他用户写入。遇到日志分歧、断点缺失或版本变化时，请保留原目录用于排查。

### 在 Linux 上中断监督脚本

沿用上面的 `run` 变量和连续训练结果。下面的观察程序只向它自己启动的监督进程发送 `SIGKILL`。守护进程在清理期间持有目录锁。观察程序取得并释放该锁后，再启动一次监督脚本。

```sh
python3 - "$run" <<'PY'
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1])
job = root / "interrupted"
if job.exists():
    raise SystemExit("choose a new directory")
command = [sys.executable, "scripts/apex_supervisor.py", job]
with subprocess.Popen(command) as supervisor:
    while not (job / "checkpoint-8.jls").exists():
        if supervisor.poll() is not None:
            raise SystemExit("supervisor exited before checkpoint 8")
        time.sleep(0.001)
    supervisor.kill()
    if supervisor.wait() != -9:
        raise SystemExit("interruption was not observed")

fd = os.open(job, os.O_RDONLY | os.O_DIRECTORY)
try:
    fcntl.flock(fd, fcntl.LOCK_EX)
finally:
    os.close(fd)
subprocess.run([*command, "--resume"], check=True)
subprocess.run(["cmp", root / "baseline/result.log", job / "result.log"], check=True)
PY
```

从观察到断点到监督进程退出之间，学习进程可能已经写出更多更新。以日志中的完整行和实际发布的断点为准。

[同机实测记录](../evidence/rl-apex/supervisor-resume.txt)使用 Julia 1.12.6、Flux 0.16.10，Julia 与 OpenBLAS 均为单线程。两次都从新启动的监督进程恢复。最终日志与本次连续训练和[仓库归档](../evidence/rl-apex/updates.txt)逐字节一致。

| 中断情况 | 首次尝试的完整更新数 | 恢复起点 | 核对的重复更新 | 与连续训练一致的日志行 |
| --- | ---: | ---: | ---: | ---: |
| 监督进程收到 SIGKILL | 128 | 129 | 0 | 258/258 |
| 学习进程在更新 149 后退出，自动重试上限为 0 | 149 | 129 | 21 | 258/258 |
