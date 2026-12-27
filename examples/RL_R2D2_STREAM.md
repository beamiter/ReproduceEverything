# 独立采集的 R2D2 如何复现训练顺序

在[五步线索回忆任务](RL_R2D2.md)里，如果一个采集进程比较慢，另一个能否先交回两批数据？[独立采集示例](r2d2_stream.jl)让主进程先处理已经收到的批次。网络种子 933 的两次运行使用相同的随机种子和训练参数，前五批却有不同的顺序。

| 运行 | 前五批的采集进程编号 | 最终四项动作价值的最大绝对误差 |
| --- | --- | ---: |
| [五次训练中的第一组](../evidence/rl-r2d2/stream.txt) | 2、2、1、2、2 | 0.001073 |
| [单独重跑](../evidence/rl-r2d2/stream-repeat.txt) | 2、1、2、2、1 | 0.000870 |

第二批入库时，主进程已经完成 10 次更新。两次运行在这一步收到了不同的序列，后面抽到的数据和发给各进程的策略也可能随之变化。固定随机种子仍然需要记录交付顺序。

## 自由运行和按记录重放

在仓库根目录使用 Julia 1.12.6 和两个本地工作进程。首次安装依赖后，以下命令可离线执行。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=rl -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=rl examples/r2d2_stream.jl
```

默认运行种子 933。下面的第一条命令让五组训练各自按实际到达顺序学习。第二条按[归档](../evidence/rl-r2d2/stream.txt)的种子和进程编号顺序重训，重新采集全部观测、动作和奖励，重新计算每次参数更新。

```sh
julia -O0 --startup-file=no --project=rl -e 'include("examples/r2d2_stream.jl"); run_r2d2_stream(933:937)'
julia -O0 --startup-file=no --project=rl examples/r2d2_stream.jl --replay > replay.txt
tail -n +4 evidence/rl-r2d2/stream.txt | diff -u - replay.txt
```

最后一条命令比较完整日志。本次使用 Julia 1.12.6 和 Flux 0.16.10 重放，五组共 120 行输出与归档逐字节一致。不同平台、BLAS 或 Julia 版本可能产生浮点差异。按顺序重放时，如果另一个进程的结果先到，主进程会暂存这一批，轮到它时才写入回放。

## 采集和学习如何交错

两个进程的探索率分别为 0.2、0.8。每个进程承担 10 批，每批 16 回合。主进程每接收一批就用当前网络给该进程派发下一批，然后训练 10 次并同步目标网络。最后一批无需再派发。两进程分别完成自己的配额，快进程不会用掉慢进程的配额。每次训练总计 320 回合、1,600 步和 200 次更新。

| 模式 | 每次入库 | 何时给进程发送下一份网络 |
| --- | --- | --- |
| [同步](RL_R2D2.md#同步训练每轮做什么) | 两个进程共 32 回合 | 收齐后训练 20 次，再同时发送 |
| [提前采集](RL_R2D2.md#采集下一轮时训练当前批次) | 两个进程共 32 回合 | 收齐后同时发送，再训练 20 次 |
| [独立采集](../rl/recurrent_stream.jl) | 单个进程的 16 回合 | 收到该进程的数据就给它发送，再训练 10 次 |

`arrival` 是主进程处理的总批次序号，`actor` 是进程在列表中的位置，`batch` 是该进程自己的批次序号。每个进程第 k 批的随机流与同步实验第 k 轮对应。`lag_updates` 是入库时已完成的更新次数减去采集策略的 `policy_version`。例如第一组训练中，第 7 批由进程 1 使用版本 20 采集，入库时已完成 60 次更新，落后 40 次。

## 五组实测

| 网络种子 | 平均落后更新次数 | 最大落后更新次数 | 最大绝对误差 |
| ---: | ---: | ---: | ---: |
| 933 | 17.0 | 40 | 0.001073 |
| 934 | 18.0 | 20 | 0.006684 |
| 935 | 18.5 | 20 | 0.004932 |
| 936 | 18.5 | 30 | 0.003222 |
| 937 | 18.5 | 20 | 0.003890 |

五组训练均保留全部批次。可见线索时每组答对 2/2，遮住线索后答对 1/2。误差按[原任务解析值](RL_R2D2.md#从网络输出还原分数)计算。不同模式的入库频率和策略版本都可能影响结果。这些数据只检验回忆能力与调度行为，未测量吞吐量。

## 在其他环境中限制策略滞后

[采集接口](../rl/recurrent_stream.jl)与[按轮采集](../rl/recurrent_workers.jl)共用 `make_env(i)` 和回合回调。每批重新创建环境。每个进程最多有一批正在采集或等待交付。主进程在调用 `next_recurrent_batch!` 之前应先写回上一次学习的优先级。

- 启动时指定每个进程的 `batches_per_actor` 和 `episodes_per_batch`。可选的 `arrival_order` 是所有批次的进程编号向量，每个编号必须恰好出现 `batches_per_actor` 次。
- 调用 `next_recurrent_batch!(buffer, stream, model; policy_version=updates, max_lag=20)` 时，若落后超过 20 次更新，返回的 `accepted` 为 `false`。主进程跳过写入，保留统计并照常派发下一批。被拒批次仍消耗配额。默认 `max_lag=nothing` 接收所有批次，全部交付后返回 `nothing`。
- 同一条流只允许一个消费者。工作进程报错且无法恢复时，本批不入库，已提交的批次保留。用 `finally` 调用 `close(stream)`，等待未处理的请求完成或超时并丢弃结果。关闭时不再重派，进程生命周期由调用者管理。

[双进程测试](../rl/test_recurrent_stream.jl)让进程 1 等待，进程 2 连续交付两批，再检查过旧数据被拒、新策略重新采集、重复关闭和进程顺序互换。运行方式见[循环网络测试](RL_R2D2.md#测试)。

## 采集进程退出后如何接管

[故障切换示例](r2d2_failover.jl)启动三个本地工作进程，其中两个负责采集，一个备用。运行以下命令可以比较正常采集和中途退出的结果。

```sh
julia -O0 --startup-file=no --project=rl examples/r2d2_failover.jl
```

两组都按 1、2、1、2、1、2 的顺序交付，每批 4 个回合。第二组中，采集器 2 在首批完成一个回合后暂停。主进程收到采集器 1 的第一批，翻转输出层偏置，使贪心动作从 1 变为 2，再用 `rmprocs` 移除暂停的工作进程。备用进程要从首个回合重新采集这一批，仍须选择动作 1。这一步专门检查重派时使用的网络权重。

[实测记录](../evidence/rl-r2d2/failover.txt)中，进程 4 接管进程 3 的三批工作。六批的策略版本均与对照一致，24 条序列的观测、动作、奖励、终止标记和初始隐藏状态也逐项相同。这里用手动翻转偏置模拟策略变化，未执行梯度更新。

先在所有工作进程上加载网络和环境定义，再给 `start_recurrent_stream` 传入 `spare_pids=[spare]`。这里的 `spare` 是备用工作进程的编号，不能与正在采集的进程重复。

- 采集进程退出后，主进程按列表顺序选择仍在线的备用进程。逻辑编号 `actor` 不变，`stats.pid` 标明实际执行的进程。未交付的批次沿用原随机种子和策略版本，仍受 `max_lag` 限制。
- 有备用进程时，主进程为在途批次保留网络副本。环境须能从头运行同一批次。回放只写入成功交付的数据，外部文件或服务上的写入可能重复。
- [异常测试](../rl/test_recurrent_failover.jl)还检查了回调抛错的情形。回调错误会直接传回主进程。如果没有可用的备用进程，进程退出也会终止采集流。学习进程退出时可使用下文的断点。

## 采集进程停滞后如何接管

如果工作进程还在运行，却迟迟没有返回一批数据，可在 `start_recurrent_stream` 中同时设置 `actor_timeout=10` 和 `spare_pids=[spare]`。以下演练先用正常采集预热三个进程，再让采集器 2 在第一个回合结束后等待。

```sh
julia -O0 --startup-file=no --project=rl examples/r2d2_failover.jl --timeout
```

| 时刻 | 采集器 2 的工作进程 | 处理方式 |
| --- | --- | --- |
| 第一批开始 | 3 | 完成一个回合后暂停 |
| 等待结果超出 10 秒 | 4 | 沿用第 0 版网络和原随机种子，从第一个回合重新采集 |
| 备用进程交付第一批后 | 4 | 让进程 3 继续跑完原批次，丢弃其迟到结果。后两批仍交给进程 4 |

[实测记录](../evidence/rl-r2d2/failover.txt)中，两种故障下的实际交付进程均为 2、4、2、4、2、4。六批的策略版本和全部 24 条序列与无故障对照逐项一致。

### 定位超时和处理旧进程

- 调用 `recurrent_timeouts(stream)` 获取已经观察到的超时记录副本。每条记录包含逻辑采集器编号 `actor`、Julia 工作进程编号 `pid`、该采集器的批号 `batch` 和等待秒数上限 `timeout`。流关闭或失败后仍可查询。
- 超时的进程退出本条流的调度。每次重试使用一个可用的备用进程，重新计时。备用耗尽时，读取下一批或保存快照会抛出 `RecurrentActorTimeout`。已经写入的回放保留。回调本身抛出的异常仍按应用错误处理。
- `close(stream)` 不终止调用方创建的进程。超时后，旧回调及等待它的本地任务可能继续运行。调用者须释放阻塞的回调或移除旧进程。可能重复的外部写入应由环境处理。
- 默认 `actor_timeout=nothing`。启用时传入正的有限秒数，留出首次编译和数据传输的时间。计时从主进程开始等待结果时算起，首批在全部初始请求派发后开始计时。同步发送请求卡住、主进程无法调度计时器等情形可另用[训练停滞检测](#检测训练停滞)处理。
- [断点恢复](../rl/recurrent_resume.jl)保留已完成的待交付批次。超时设置和历史只属于当前流，恢复时为 `resume_recurrent_stream` 重新指定 `actor_timeout` 和 `spare_pids`。[测试](../rl/test_recurrent_timeout.jl)覆盖了恢复后的首个新请求超时、快照期间接管、无备用进程和提前关闭。

## 学习进程退出后如何续训

[断点示例](r2d2_resume.jl)用两个独立的 Julia 进程先后训练同一个模型，网络种子为 933。第一条训练命令在第 7 批完成后保存并退出，同时关闭全部工作进程。第二条命令用新进程加载断点，从第 8 批开始，只执行剩余 130 次更新。它从断点读取剩余交付顺序，无需再次读取归档。

在仓库根目录运行。最后两条命令将两段输出与[连续训练的第一组](../evidence/rl-r2d2/stream.txt)逐行比较。

```sh
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
julia -O0 --startup-file=no --project=rl examples/r2d2_resume.jl --save "$work/cue.jls" > "$work/before.txt"
julia -O0 --startup-file=no --project=rl examples/r2d2_resume.jl --resume "$work/cue.jls" > "$work/after.txt"
cat "$work/before.txt" "$work/after.txt" > "$work/combined.txt"
sed -n '4,27p' evidence/rl-r2d2/stream.txt | diff -u - "$work/combined.txt"
```

[两次运行的实测日志](../evidence/rl-r2d2/resume.txt)分别有 8 行和 16 行输出。在相同的 Julia 1.12.6 和 Flux 0.16.10 环境中，合并的 24 行与连续训练逐字节一致，包括 20 批的策略版本、平均回报和最终四个动作价值。该次断点文件为 73,800 字节，重复运行时文件大小可能不同。

用下列命令[检查断点](test_r2d2_resume.jl)。测试会核对模型、回放抽样和待交付批次，并用临时副本检验截断、内容损坏及重复写入。

```sh
julia -O0 --startup-file=no --project=rl examples/test_r2d2_resume.jl "$work/cue.jls"
```

### 为什么要保存尚未入库的两批数据

第 7 批训练结束时，学习进程已更新 70 次，回放里有 112 条序列。此时两个工作进程各自接过一份旧网络。若重启时直接用版本 70 的网络重新采集，探索动作和奖励都可能改变。

| 交付顺序 | 采集器 | 该采集器的批次 | 策略版本 | 入库前已完成的更新 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2 | 6 | 50 | 70 |
| 9 | 1 | 3 | 60 | 80 |
| 10 | 2 | 7 | 70 | 90 |

[采集流快照](../rl/recurrent_resume.jl)会等待这两批完成，把 32 条序列留在待交付队列里。它们在原定的第 8 和第 9 批才进入回放。新进程接手后首次采集的数据在第 10 批入库。

### 在自己的训练循环中使用

1. 完成该批更新，写回回放优先级并按训练计划同步目标网络。调用 `snapshot_recurrent_stream(stream)`。成功后，原流可以继续运行，也可以关闭。
2. 同时保存在线网络、目标网络、优化器状态、训练配置、计数和完整回放。回放包括优先级树、下次覆盖位置和抽样随机数生成器。跨进程复现时显式传入 `MersenneTwister` 等带独立状态的生成器，默认的 `TaskLocalRNG` 依赖当前任务。
3. 在新工作进程上加载相同的模型和环境定义，调用 `resume_recurrent_stream(snapshot, make_env, pids)`。保持采集器数量和逻辑顺序一致。已存批次的 `stats.pid` 指向原进程，新批次使用新进程。备用进程需重新指定。
4. 用恢复的更新次数调用 `next_recurrent_batch!`。不指定交付顺序时，快照保留已收批次的先后关系，后续新批次的到达顺序仍可能变化。[恢复测试](../rl/test_recurrent_resume.jl)覆盖进程编号互换、过旧批次过滤、重复恢复和回放数据隔离。

**文件限制**　仅加载自己生成的可信断点，保持 Julia、Flux、依赖和代码版本一致。示例在目标目录写完临时文件后用硬链接创建断点，要求文件系统支持硬链接，并拒绝覆盖已有文件。载入前检查格式、Julia 和 Flux 版本及 SHA-256 摘要。摘要只能帮助发现意外损坏，不能证明文件来源。若进程意外终止，只能回到最近一次成功写入的断点。

## 学习进程异常退出后自动重启

[监督脚本](../scripts/r2d2_supervisor.py)用 Python 标准库启动[训练进程](r2d2_supervised.jl)，按种子 933 的交付顺序训练。它固定 Julia 和 OpenBLAS 各用一个线程。默认每 5 批保存一次，最多重启 2 次。首次运行必须使用新目录。要继续自己先前中断的训练，见[监督进程退出后如何恢复](#监督进程退出后如何恢复)。

### 复现退出和回滚

在仓库根目录运行以下命令。可用 `--julia /path/to/julia` 指定解释器。去掉 `--crash-after 8` 即可正常训练。

```sh
work=$(mktemp -d)
python3 scripts/r2d2_supervisor.py "$work/run" --interval 5 --crash-after 8
sed -n '4,27p' evidence/rl-r2d2/stream.txt | diff -u - "$work/run/training.log"
```

| 阶段 | 本次执行的批次 | 本次执行的更新次数 | 最终日志采用的批次 |
| --- | --- | ---: | --- |
| 首次训练 | 1–8 | 80 | 1–5 |
| 重启续训 | 6–20 | 150 | 6–20 |

第 8 批更新完毕后，学习进程以约定的演练退出码 86 结束。最新断点只记录到第 5 批。监督脚本重新启动 Julia，从第 6 批继续。前后两次共做了 230 次参数更新，最终模型包含 200 次更新的结果。第 6–8 批在两次原始日志中各出现一次，合并时只采用重启后的记录。

### 在 Linux 上强制结束学习进程

另一次实验未设置 `--crash-after`。测试程序在原始日志出现第 7 批后，向自己启动的第一个学习进程发送 `SIGKILL`。Julia 的两个本地工作进程各自拥有独立的会话。仅清理学习进程所在的进程组时，一个工作进程在 45 秒后仍未退出。

修复后重复实验，监督脚本收养并回收了两个旧工作进程，随后才创建第二次尝试的日志并启动新进程。此次观测到的回收时间约 0.3 秒。两种退出方式都从第 5 批断点恢复。

[三组实测记录](../evidence/rl-r2d2/supervisor.txt)包括每 6 批保存一次的无中断对照、第 8 批后退出的演练和外部强制终止实验。三份最终日志各有 24 行、1,811 字节，都与连续训练归档逐字节一致。可见线索时均答对 2/2，遮住线索时均答对 1/2，四项动作价值的最大绝对误差为 0.0010734239。

### 如何检查运行目录

- `attempt-1.log` 和 `attempt-1.err` 分别保留第一次学习进程的标准输出与错误输出。每次重启新增一对文件。监督脚本将重启原因、所用断点和恢复批号写到自己的标准错误。
- 每批训练完成后，学习进程先刷新日志，再按间隔发布 `checkpoint-5.jls` 等文件。第 20 批直接评估。若首个断点尚未发布就发生可重试的退出，下一次从头启动。
- 学习进程正常结束后，监督脚本检查每批的编号、所属采集器、策略版本、滞后次数和最后的评估记录。通过后才发布 `training.log`，并将相同内容写到标准输出。数值复现由上面的 `diff` 单独检查。

### 适用范围

- `--interval` 和可选的 `--crash-after` 取 1 至 19 的整数。退出演练只在第一次启动时生效。`--max-restarts 0` 禁用重启。
- 默认只重试退出码 86 和 POSIX 下学习进程收到的 `SIGKILL`。可另外开启下文的超时检测。用户中断、训练报错、断点损坏或日志校验失败都会停止。重复执行的批次可能重复外部写入，示例的环境仅在内存中运行。
- 在 Linux 上，Julia 工作进程可能处于独立会话。监督脚本为每次尝试启动[独立的清理进程](../scripts/r2d2_guard.py)，通过内核的子进程收养机制回收本次学习进程退出后遗留的工作进程。若清理超时则停止。其他系统未验证这项清理能力。
- 当前不支持自动切换到其他机器或主机掉电恢复。可手动[离线迁移未完成的训练](#离线迁移未完成的训练)。使用相同的 Julia、Flux 和代码版本，保持断点目录私有，勿载入他人提供的序列化文件。

[协议测试](../scripts/tests/test_r2d2_supervisor.py)使用临时子进程验证连续重启、历史日志截断、重试次数限制、中断和工作进程回收，无需安装 Julia。

```sh
python3 -m unittest scripts.tests.test_r2d2_supervisor -v
```

## 检测训练停滞

学习进程还在运行，却长时间没有完成新一批训练时，可用 `--stall-timeout` 指定等待秒数。默认关闭。以下命令让首次训练在第 8 批完成后停住，允许重启一次。正常训练时去掉 `--stall-after 8`。

```sh
work=$(mktemp -d)
python3 scripts/r2d2_supervisor.py "$work/run" --interval 5 \
    --startup-timeout 360 --stall-timeout 25 --max-restarts 1 --stall-after 8
sed -n '4,27p' evidence/rl-r2d2/stream.txt | diff -u - "$work/run/training.log"
```

日志中的 `arrival=8` 表示第 8 批数据已送达。学习进程完成这一批的 10 次更新和目标网络同步、刷新日志后，才把批号写入 `attempt-1.progress`。监督脚本读到新的完整批号后重新计时。普通输出、错误信息和没写完的一行都不会延长等待时间。

本例的标准错误会依次出现以下两行。

```text
attempt=1 timeout=stall completed=8
attempt=1 exit=timeout checkpoint=5 resume_at=6
```

第 8 批已算完，最新的完整断点仍是第 5 批。监督脚本先终止本次训练并回收工作进程，再从第 6 批重算。`attempt-2.progress` 从 6 记到 20。超时与异常退出共用 `--max-restarts` 限额。

### 如何设置超时

- 每次启动都要为 Julia 编译、加载断点和完成首批训练留出时间。`--startup-timeout` 默认取 300 秒和 `--stall-timeout` 中较大者。超过该时间仍未完成首批时会记录 `timeout=startup`。
- 此后按 `--stall-timeout` 计时，写断点、等待采集、最终评估和进程退出都可能耗时。建议先测量正常训练，再给最慢的阶段留出余量。阈值过小会误判。检测以读到完整进度为准，轮询间隔最多 0.25 秒，清理进程另需时间。
- 两项超时均以正的有限秒数指定。`--stall-after` 仅供首次启动演练，批号取 1 至 19，与 `--crash-after` 互斥。演练最多暂停一小时，因此演练时 `--stall-timeout` 须小于 3600 秒。

### 三次训练的对照

| 实验 | 首次完成的批次 | 重启后完成的批次 | 最终日志与连续训练归档的差异 |
| --- | --- | --- | --- |
| 正常训练，禁用重启 | 1–20 | 无 | 0 字节 |
| 第 8 批后暂停，等待 25 秒 | 1–8 | 6–20 | 0 字节 |
| 第 7 批后由外部发送 `SIGSTOP`，等待 20 秒 | 1–7 | 6–20 | 0 字节 |

第三次在 Linux 上只暂停学习进程。进程收到暂停信号约 25.35 秒后退出，其中包含等待它响应终止信号的 5 秒宽限期。两个独立会话中的旧工作进程均在创建 `attempt-2.log` 之前被回收。[实测记录](../evidence/rl-r2d2/watchdog.txt)列出了命令、逐批进度、进程事件和三份最终日志的摘要。

[协议测试](../scripts/tests/test_r2d2_watchdog.py)可用 `python3 -m unittest scripts.tests.test_r2d2_watchdog -v` 运行。

## 监督进程退出后如何恢复

在同一台机器上，重新运行监督脚本并指定原目录和 `--resume`。只使用自己生成并信任的私有目录。以下演练用两次命令模拟中断和恢复，第一条训练命令会按预期以状态码 1 退出。

```sh
work=$(mktemp -d)
python3 scripts/r2d2_supervisor.py "$work/run" --interval 6 --crash-after 8 --max-restarts 0
python3 scripts/r2d2_supervisor.py "$work/run" --resume --max-restarts 0
sed -n '4,27p' evidence/rl-r2d2/stream.txt | diff -u - "$work/run/training.log"
```

第一次在第 8 批后结束，本次禁用了自动重启。第二次读取原来的保存间隔 6，沿用第 1–6 批日志，从第 7 批继续。若首个断点还未发布，重新从第 1 批开始。先前的原始日志保持不变。

### 如何判断可以继续

- 需要支持目录锁的 POSIX 本地文件系统。原目录须归当前用户所有，其他用户和组无访问权限。目录被占用、已有 `training.log`、缺少有效的 `run.json` 或关键文件为符号链接时，脚本拒绝恢复。已有 v1 记录的目录可继续本地训练。v2 还会检查训练源码和平台是否一致。
- [运行记录](../scripts/r2d2_run.py)在启动学习进程前写入新的尝试编号、起始批号和进度记录开关。恢复时按每次尝试的起点划分日志，检查断点是否连续、已保存批次是否有完整记录，再由 Julia 核验断点版本和内容。未写完的临时文件不会被用作断点。
- `--interval` 可省略，指定时必须与原值一致。每次调用重新计算 `--max-restarts` 限额。需要停滞检测时重新传入 `--stall-timeout` 和可选的 `--startup-timeout`。恢复时不能注入 `--crash-after` 或 `--stall-after`。

### 在 Linux 上强制结束监督进程

另一组实验在第 8 批完成后只向最外层监督进程发送 `SIGKILL`。清理进程从管道关闭得知监督进程已退出，继续持有目录锁，停止本次学习进程并回收工作进程。两次实测中，旧进程分别在约 0.93 秒和 0.86 秒后全部退出。新监督进程随后取得锁，从第 5 批断点恢复。若看到 `run directory is in use`，等正在运行的训练或清理结束后再试。

[实测记录](../evidence/rl-r2d2/supervisor-resume.txt)列出两组实验的命令、尝试编号和恢复批号。每次恢复后，最终日志都与连续训练归档逐字节一致，共 24 行、1,811 字节。

清理进程不会自行启动新的监督脚本。它与监督脚本同时被杀时，不能保证回收所有工作进程。[恢复测试](../scripts/tests/test_r2d2_supervisor_resume.py)覆盖跨多次中断的日志拼接和错误目录拒绝，[清理测试](../scripts/tests/test_r2d2_guard.py)检查强制退出后的目录锁和独立会话回收。

## 离线迁移未完成的训练

要在另一份同版本的仓库中继续训练，可用[迁移脚本](../scripts/r2d2_transfer.py)导出一个 ZIP 文件。源目录须已停止训练，包含 v2 运行记录和至少一个完整断点。只导入自己保管的可信文件。ZIP 内含 Julia 序列化数据，摘要能发现意外损坏，无法证明来源。

### 在源端导出

已有中断的运行时，直接对原目录执行最后一条命令。下面的演练先在第 13 批后退出，禁用自动重启，因此训练命令会以状态码 1 结束。

```sh
work=$(mktemp -d)
python3 scripts/r2d2_supervisor.py "$work/run" --interval 5 --max-restarts 0 \
    --stall-timeout 90 --startup-timeout 360 --crash-after 13
python3 scripts/r2d2_transfer.py export "$work/run" "$work/cue.zip"
```

导出时会先锁定原目录，核验各断点文件、批号、策略版本和进度。包中保留第 5、10 批断点和前 10 批日志。第 11–13 批只留在源目录，错误输出、临时文件和无关文件也不会打包。原目录保持不变。导出路径必须尚不存在。

### 在目标端导入并续训

将 ZIP 文件复制到目标端的私有目录，使用相同的仓库版本和 Julia 环境。在目标仓库根目录运行以下命令。同机演练可沿用上面的 `$work`，换机器时将它设为存放 `cue.zip` 的目录。

```sh
python3 scripts/r2d2_transfer.py import "$work/cue.zip" "$work/restored"
python3 scripts/r2d2_supervisor.py "$work/restored" --resume \
    --stall-timeout 90 --startup-timeout 360
sed -n '4,27p' evidence/rl-r2d2/stream.txt | diff -u - "$work/restored/training.log"
```

导入与训练分开执行。导入只校验并创建新的私有目录。已有目录不会被覆盖。如果从源端另行取得了 ZIP 的 SHA-256，可在导入命令末尾加上 `--sha256 "$digest"`。脚本会先核对整包摘要，再解析同一份字节。续训会沿用原尝试编号，从第 11 批开始重算。最后一条命令没有输出即表示与连续训练归档逐字节一致。

| 检查阶段 | 检查内容 |
| --- | --- |
| [ZIP 读取](../scripts/r2d2_archive.py) | 文件名、重复成员、普通文件类型、每个成员的 SHA-256。仅接收该工具生成的无压缩格式，整包上限 16 MiB |
| [导入与本地恢复](../scripts/r2d2_run.py) | 系统、处理器架构、字节序，以及训练示例、RL 模块、共享代码、Julia 项目与依赖清单、交付顺序归档的源码摘要 |
| [Julia 加载](r2d2_resume.jl) | Julia 和 Flux 版本、断点内容摘要、更新次数、回放数量和剩余调度 |

[实测记录](../evidence/rl-r2d2/transfer.txt)来自同一台 Linux 主机上的两份独立检出。导入前已移走原运行目录。迁移包共 160,597 字节，重新导出得到相同字节。恢复后的 24 行日志与归档完全一致。未在两台物理主机之间验证。可运行[迁移测试](../scripts/tests/test_r2d2_transfer.py)和[归档测试](../scripts/tests/test_r2d2_archive.py)检查异常文件和多次中断。

```sh
python3 -m unittest scripts.tests.test_r2d2_transfer scripts.tests.test_r2d2_archive
```

## 验证两端的训练结果

[双端验证脚本](../scripts/r2d2_handoff.py)将上述演练固定为两条命令。两端都使用 Julia 1.12.6 和仓库的 `rl` 环境。在同一台机器上可直接运行以下命令。

```sh
work=$(mktemp -d)
digest=$(python3 scripts/r2d2_handoff.py prepare "$work/source")
python3 scripts/r2d2_handoff.py verify "$work/source/cue.zip" "$work/restored" --sha256 "$digest"
```

`prepare` 检查第 13 批已完成、学习进程按约定以 86 退出，并确认最新断点在第 10 批。此处标准错误中的重启次数耗尽是演练预期。验证通过后命令退出码为 0，标准输出仅含 `cue.zip` 的 SHA-256。分开执行时，把这个 ZIP 和通过可信渠道取得的摘要交给目标端。目标端不需要源目录。

`verify` 核对摘要，检查导入的第 1–10 批记录，再从第 11 批训练到第 20 批。前 22 行必须与[种子 933 的归档](../evidence/rl-r2d2/stream.txt)逐字节一致，包括种子、每批的策略版本、回报和最终计数。最后两行按[原实验](r2d2.jl)的解析解检查。保留线索应答对 2/2，遮住线索应答对 1/2。四个动作价值的最大绝对误差须小于 0.12，按 Julia 日志的 8 位有效数字取整后须与报告值相等。

命令成功后输出一行 JSON。不同 CPU 上浮点计算可能有差异，验收通过时 `byte_identical` 仍可能为 `false`。

| 字段 | 含义 |
| --- | --- |
| `checkpoint`、`resume_at` | 恢复的断点批号和重新开始的批号 |
| `byte_identical` | 完整 24 行是否与归档逐字节一致 |
| `max_q_delta_vs_reference` | 四项动作价值与归档相比的最大绝对变化 |
| `max_q_error` | 四项动作价值与解析解相比的最大绝对误差 |
| `training_sha256` | 本次完整训练日志的 SHA-256 |

在[同机独立检出实验](../evidence/rl-r2d2/handoff.txt)中，两次恢复使用同一个 ZIP，只改变恢复端的 OpenBLAS 内核。

| 恢复端内核 | 与归档相同的日志行 | 动作价值与归档的最大绝对差 | 与解析解的最大绝对误差 |
| --- | --- | ---: | ---: |
| Cooperlake（默认） | 全部 24 行 | 0 | 0.00107342 |
| Nehalem | 第 1–22 行 | 0.00034691 | 0.00085148 |

两次的采集顺序、回报、更新次数和答对题数都相同，只有最后两行的动作价值和误差发生变化。若使用支持 Nehalem 的动态架构 OpenBLAS，可保留上面的 `$work` 和 `$digest`，换一个新目录复测。默认内核取决于主机。

```sh
OPENBLAS_CORETYPE=NEHALEM python3 scripts/r2d2_handoff.py verify "$work/source/cue.zip" "$work/second" --sha256 "$digest"
diff -u "$work/restored/training.log" "$work/second/training.log"
```

日志有差异时 `diff` 返回 1。[命令行测试](../scripts/tests/test_r2d2_handoff.py)还覆盖了错误摘要、错误退出码、恢复批号和接近零的数值误差。

[GitHub Actions 工作流](../.github/workflows/r2d2-transfer.yml)在相关代码推送到 `master` 时自动运行，也可在 `master` 上手动启动。两个任务分别使用独立的 Ubuntu 24.04 运行器。第一个任务上传合成实验的 ZIP，通过任务输出传递摘要。第二个任务只下载本次运行的 ZIP，并把比对结果写入运行摘要。ZIP 保留一天，过期后需重跑整个工作流。

另一次[跨环境实测](../evidence/rl-r2d2/handoff.txt)使用 GitHub 托管运行器生成的迁移包，在本地 Linux 环境恢复。下载后先按 GitHub 产物元数据核对外层 ZIP 摘要，再取出唯一的 `cue.zip` 并计算内层摘要。两层摘要对应不同文件。恢复后的 24 行日志与归档逐字节一致。

提交 `b1867af` 的[双运行器实测](../evidence/rl-r2d2/handoff.txt)中，GitHub Actions 的两个任务均通过。接收端从第 11 批续训到第 20 批，最终日志与归档逐字节一致，四个动作价值的最大差异为 0。
