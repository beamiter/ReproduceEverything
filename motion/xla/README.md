# G1 全规模训练与官方评测

在 `ReproduceEverything/motion` 目录运行。训练入口为 [Mimic.XLA.train](../src/mimic/xla.jl) 和 [scripts/mimic_xla.jl](../scripts/mimic_xla.jl)。完整实验需要 NVIDIA GPU、Julia 1.12 和对应的 Python 环境。CPU 小规模算法实验见 [Mimic 和 XSoma](../notes/mimic.md)。

## 复核已完成的实验

[DSW 实测记录](RESULTS.md)列出各项训练使用的硬件、时间口径、独立评测和 Julia 端的策略一致性检查。

[分组统计](../benchmark_results/mimic/xla/metrics.json)按训练方法、完整配置、硬件和预算分组。[索引](../benchmark_results/mimic/xla/index.json)列出每次独立训练的结果文件及其 SHA-256。各文件的 `curve` 记录全部评测点。以下离线核验只依赖标准库，已在 Python 3.10–3.13 通过。

```sh
python3 xla/study.py --verify benchmark_results/mimic/xla
python3 xla/quality.py --verify benchmark_results/mimic/xla
python3 xla/check_scores.py --verify benchmark_results/mimic/xla
python3 xla/replicas.py benchmark_results/mimic/xla --verify benchmark_results/mimic/xla/replicas.json
python3 xla/study.py --verify benchmark_results/mimic/instant-main --require-inference
python3 xla/check_scores.py --verify benchmark_results/mimic/instant-main
python3 -m unittest discover -s xla -p 'test_*.py'
```

训练和独立评测分别计时。InstantTrack 与 BlinkMimic 默认从填充回放缓冲区之后开始计时，含学习器编译或缓存加载。XMimic、XSoma 在预编译后开始计时。∇Mimic 使用原版运行器记录的训练时间。XSoma v2 默认将库初始化和 20 轮预热耗时另列为 `pre_runtime_s`。比较结果时应同时看保存间隔、训练总时长、达标种子数和后续回落次数。首次达标不能保证此后一直达标。

每个跟踪实验的 `dips` 列出首次连续达标后又回落的轮次和失败动作名。同一个检查点中，多个副本都失败的同一动作只列一次。归一化回报低于阈值也会计为回落。较新的实验还会在 `launch_runtime.launch_load` 记录进程启动时的 CPU 核数、GPU 负载和计算进程数量。这只是一次采样，无法证明整个训练期间独占 GPU。

## 已配置的 DSW

在本次 DSW 上，权重、逐轮日志、固定版本的上游源码、数据和运行环境保存在 `motion/runs/lux-xla-20261216/`。下列命令从同一环境启动新实验。输出目录必须尚未创建。载入环境文件仅影响当前 shell。

```sh
cd /jfs/application/user/bgl/ReproduceEverything/motion
source runs/lux-xla-20261216/runtime.env
julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    xmimic "$SOURCES" "$KERNELS" "$XDATA/new-xmimic" --seed 0
```

用 [`Mimic.XLA.train_seeds`](../src/mimic/xla.jl) 或 `--seeds 起点:终点` 可在同一张卡上顺序运行多个种子，包含两端。每次实验都会先完成训练和独立评测。进行中的日志为 `<方法>-s<种子>.log`，结束后移到对应目录的 `console.log`。最后统一核对曲线和权重摘要，写入 `results/metrics.json`。例如复现 ∇Mimic 的三个种子可执行以下命令。

```sh
julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    deltamimic "$SOURCES" "$KERNELS" "$XDATA/nabla-study" --seeds 0:2 --iterations 24000
python3 xla/study.py --verify "$XDATA/nabla-study/results"
```

如果共享主机内存紧张，可以在启动前设置 `export MIMIC_EVAL_CPUS=12`。在 Linux 上，这会将独立评测进程限制在前 12 个可用逻辑核上，减少编译期并发，训练进程和每组评测的世界数保持不变。默认沿用系统设置。对于已完成训练并生成 `lux.json`、评测中途被系统终止的 XMimic v1/v2，可用原来的权重恢复评测。

```sh
RUN="$XDATA/new-xmimic"
MIMIC_EVAL_CPUS=12 "$JAX_PYTHON" xla/evaluate.py "$SOURCES" "$RUN"
"$JAX_PYTHON" xla/report.py "$RUN"
```

如果训练本身中断，没有写完 `lux.json`，需用同一参数和种子在新目录从头训练。不要用中断时的最后一个检查点代替完整实验。多种子批次中，已经评测完并生成 `summary.json` 的种子可以保留。例如种子 0–9 完整而种子 10 中断，第二批只需跑 10–14，然后用 `--root` 合并。合并时显式列出完整目录可以排除中断记录。

```sh
taskset -c 0-7 julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    instanttrack "$SOURCES" "$KERNELS" "$XDATA/it-retry" --protocol fine --seeds 10:14
python3 xla/study.py --root "$XDATA" --out "$XDATA/it-combined" \
    "$XDATA"/it-fine/instanttrack-s{0..9} "$XDATA"/it-retry/instanttrack-s{10..14}
python3 xla/study.py --verify "$XDATA/it-combined"
```

## 评测协议

| 方法 | 训练配置 | 独立评测 |
| --- | --- | --- |
| [InstantTrack v1.4.1](https://github.com/Huy-Quang-Dao/instantTrack/tree/v1.4.1) | `instanttrack`，默认细网格，6 分钟，每 100 轮存一次 | InstantTrack 的 `tools/eval_batch.py` 与 `tools/time_to_target.py` |
| [InstantTrack 主实验](https://github.com/Huy-Quang-Dao/instantTrack/blob/v1.4.1/scripts/reproduce_main.sh) | `instanttrack --protocol main`，默认 30 分钟，每 3 分钟、每 2,000 轮及结束时保存 | 每组最多 8 个检查点，各跑单副本，按 `tools/compare.py` 的顺序判断连续达标 |
| [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) | `blinkmimic`，main 参数，3,500 轮，每 100 轮存一次 | BlinkMimic 的同名工具 |
| [XMimic v1](https://github.com/nico-bohlinger/xmimic/tree/v1) | `xmimic`，单卡 fast，6.2 分钟 | v1 的 `xmimic.evaluate` |
| [XMimic v2](https://github.com/nico-bohlinger/xmimic/tree/7f99ee2f5bc3be6ccacb0b573639f4e1a5f98df5) | `xmimic2`，best1，1.6 分钟 | v1 的 `xmimic.evaluate`，每组最多 25 个检查点 |
| [XSoma v1](https://github.com/nico-bohlinger/xsoma/tree/v1) | `xsoma`，15 分钟，每隔至少 15 秒保存一次 | 同版本的 `xsoma.evaluate` |
| [XSoma v2](https://github.com/nico-bohlinger/xsoma/tree/f05c91249b1ea7e78cc7684254465701449941df) | `xsoma2`，best1，15 分钟。追加 `--minutes 0.6` 使用每 25 轮保存的细网格 | 同版本的 `xsoma.evaluate` |
| [∇Mimic / NablaMimic](https://github.com/sailab-ai/NablaMimic/tree/v0.3.1) | `nablamimic`，nablapo 0.1.0 的 LAFAN1 方案，24,000 次更新 | `nablapo.cli.eval` 的 `lafan1_nominal_origin` |

上游的单卡表格中，BlinkMimic 与 ∇Mimic 各有 3 次实验，两代 XMimic 各 8 次，XSoma v1 有 5 次、v2 细网格有 4 次。InstantTrack v1.4 的发布代码复测使用种子 0–2，论文仓库中 15 个种子的表格来自开发版本。这里按发布版实现与评测。不同版本、计时协议、时间预算、保存间隔或训练约束容量的结果分别汇总。

**动作跟踪**使用 40 段完整 LAFAN1 G1 动作。InstantTrack、BlinkMimic 和两代 XMimic 从每段首帧开始，关闭噪声和随机化，摩擦系数 1.0。细网格每个检查点跑四份，共 160 个回合。归一化分母使用整段动作长度，提前终止后没有奖励。先在每个片段内归一化，再算片段和副本的均值。报告首次回报 ≥ 0.82 及连续三个、六个检查点回报 ≥ 0.82 且无失败的时间。一次失败即可使该检查点不达标。取连续达标序列起点的训练时间。

**计时与保存**按 [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack/blob/v1.4.1/src/instanttrack/train.py) 和 [BlinkMimic](https://github.com/fuyichen0725/blinkmimic/blob/d264658d6c9ce61fb52f9f0f8985a369f3ccc409/src/blinkmimic/train.py) 的更新循环实现。两者的 [XLA 入口](release_clock.py) 在 64 步初始采集后启动时钟，逐轮检查预算。首次学习器编译或缓存加载、探测和训练期间的保存均计入训练时间，保留原始 `clock.json` 和 `compile.json`。首次使用空缓存会更慢，建议先短跑一次。默认的 `--protocol fine` 在第 100 轮起每 100 轮保存，结束时补存最后一轮。网格外末次只参与独立评测与首次达标统计，连续达标只看间隔正好 100 轮的整百检查点。可选的 `--protocol aot` 沿用 XMimic 计时，先编译再按 50 轮一批派发，可能在最后一次定期保存后又训练了 50 轮。两种计时的结果单独汇总。

同一批的世界数量会影响模拟器浮点舍入。InstantTrack 使用 [fine_protocol.sh](https://github.com/Huy-Quang-Dao/instantTrack/blob/v1.4.1/scripts/fine_protocol.sh) 的分组，每组最多 26 个检查点。BlinkMimic 按 [reproduce.sh](https://github.com/fuyichen0725/blinkmimic/blob/d264658d6c9ce61fb52f9f0f8985a369f3ccc409/scripts/reproduce.sh) 先评 100–900 轮的 9 个检查点，再评 1,000–3,500 轮的 26 个。报告核对分组和每份副本的失败名单。

**逐副本复核**使用 [replicas.py](replicas.py) 读取上述两种方法的四副本原始评测文件。它核对 CSV、同组检查点、40 段动作的顺序、每份副本的回报和失败名单。下面第一条命令把仓库中的[记录](../benchmark_results/mimic/xla/replicas.json)与 JFS 原始输出逐项比对，第二条在新目录重新生成报告和[细网格图](../benchmark_results/mimic/xla/replicas.png)。画图需要 Matplotlib。

```sh
study=benchmark_results/mimic/xla
python3 xla/replicas.py "$study" --root "$XDATA" --verify "$study/replicas.json"
out=$(mktemp -d "$XDATA/replicas.XXXXXXXX")
"$JAX_PYTHON" xla/replicas.py "$study" --root "$XDATA" --out "$out/replicas.json" --plot "$out/replicas.png"
```

每个检查点的 `scores` 和 `failed` 按副本 0–3 排列。失败动作编号从 0 起，对应顶层 `clips`。`failed_replicas_histogram` 的五个值依次表示有 0–4 个副本失败的检查点数。`fixed_slot_s` 在所有检查点固定选取同一副本，按上游 CSV 的六位小数回报重算连续三次达标时间。图中的白点和 `official_s` 始终使用四副本联合判定。不同副本并行运行，共享同一策略及模拟器配置，不能视为独立训练种子。

例如下面的命令先让两种学习器各编译一次，再用相同的 XLA 缓存运行正式实验。两次短测保存在独立目录，训练数据和权重不带入后续实验。初次编译可能超过短测预算，此时会在第一次更新后保存。DSW 用 `taskset -c 0-7` 限制整条命令的 CPU 并发，应按机器实际可用的核修改或去掉此前缀。

```sh
julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    instanttrack "$SOURCES" "$KERNELS" "$XDATA/it-warm" --protocol main --minutes 0.5
taskset -c 0-7 julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    blinkmimic "$SOURCES" "$KERNELS" "$XDATA/blink-warm" --iterations 100
taskset -c 0-7 julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    instanttrack "$SOURCES" "$KERNELS" "$XDATA/it-fine" --protocol fine --seeds 0:14
taskset -c 0-7 julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    blinkmimic "$SOURCES" "$KERNELS" "$XDATA/blink-fine" --protocol fine --seeds 0:2
```

**InstantTrack 主实验**使用独立的保存和评测协议。训练每次派发一个完整 XLA 更新，保留每 50 轮判断一次学习率衰减的窗口。按 `clock.json` 重建 3 分钟和 2,000 轮两个保存条件及最后一次保存，重合时只存一次。每个检查点评测 40 个回合。连续达标使用相邻的三个检查点。`at_9min`、`at_15min`、`at_30min` 等统计按 [compare.py](https://github.com/Huy-Quang-Dao/instantTrack/blob/v1.4.1/tools/compare.py) 取预算内的末个点，训练刚超过预算时保存的末次策略另列。`steady_iterations_per_s` 按 [make_report.py](https://github.com/Huy-Quang-Dao/instantTrack/blob/v1.4.1/tools/make_report.py) 排除前 2,000 轮和末两个记录窗口。传入 Julia API 时用 `protocol=:main`，命令行如下。

在这台共享 DSW 上复测时，用 `MALLOC_ARENA_MAX=2` 限制分配器的内存池数量。InstantTrack 细网格种子 10 起另设 `MALLOC_TRIM_THRESHOLD_=524288`，让 glibc 更早归还空闲内存。这两个变量不改变网络、仿真规模或评测分组。

```sh
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=524288
taskset -c 0-7 julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    instanttrack "$SOURCES" "$KERNELS" "$XDATA/instant-main" --protocol main --seeds 0:4
taskset -c 0-7 julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    instanttrack "$SOURCES" "$KERNELS" "$XDATA/instant-long" --protocol main --minutes 90
```

**速度跟踪**使用 Holosoma FastSAC 任务和 MuJoCo Warp，评测平均策略。固定评测种子 1、混合地形、地形尺度 0.5 和鞋底摩擦系数 0.8。每个检查点并行评测 2,048 个机器人，每个机器人跑一个最长 20 秒的回合，超时转换计入后最多 1,001 步。线速度奖励 ≥ 0.95 且角速度奖励 ≥ 0.8 连续满足三次才达标。XSoma v2 另要求此后无回落，查看 `sustained_from` 及 `later_dips`。线速度误差和偏航角速度误差越小越好。另报无摔倒率和首次达标后的回落次数。

XSoma 的 `seconds` 按 [make_figures.py](https://github.com/nico-bohlinger/xsoma/blob/f05c91249b1ea7e78cc7684254465701449941df/tools/make_figures.py) 计算。评测数据缺少 `train_s` 时，从 `wall_s` 减去训练日志中二者差的中位数。检查点自身的 `train_s` 另存为 `recorded_s`。表格的 `at_15min` 使用 15 分钟内最后一个检查点，`last` 使用训练结束时的策略。

复现[同卡细网格比较](https://github.com/nico-bohlinger/xsoma/blob/f05c91249b1ea7e78cc7684254465701449941df/results/README.md)时，三组均每 25 轮保存并评测。对照组取自 [v1 单卡配置](https://github.com/nico-bohlinger/xsoma/blob/f05c91249b1ea7e78cc7684254465701449941df/results/xsoma_v1_1gpu_fine/seed0/config.json)，预算 3.2 分钟。v2 的[严格计时配置](https://github.com/nico-bohlinger/xsoma/blob/f05c91249b1ea7e78cc7684254465701449941df/results/xsoma_v2_1gpu_readme/seed0/config.json)设置 `lib_start=0` 和 `prime=0`，首次运行开销实际发生在训练时钟内。默认的 v2 预热版按 [run_best.sh](https://github.com/nico-bohlinger/xsoma/blob/f05c91249b1ea7e78cc7684254465701449941df/run_best.sh) 使用 `ckpt_minutes=0`，发布记录中为 0.001。两者均对每个记录窗口保存一次，评分时检查完整覆盖。把预热耗时加回去的估算与严格计时的独立训练分别列出。

```sh
julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    xsoma "$SOURCES" "$KERNELS" "$XDATA/xsoma-matched" --protocol matched --seeds 0:1
julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    xsoma2 "$SOURCES" "$KERNELS" "$XDATA/xsoma-strict" --protocol strict --seeds 0:3
julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    xsoma2 "$SOURCES" "$KERNELS" "$XDATA/xsoma-primed" --minutes 0.6 --seeds 0:3
```

**∇Mimic** 使用连续窗口和 NablaEngine 解析伴随。每段动作从首帧开始跑一次，评测采用 MuJoCo Warp、10 次求解器迭代、刚体原点参考速度、FP32、无噪声和无域随机化。按上游 `plan_v1` 选取检查点，第一小时每 250 次更新，此后每 1,000 次更新，另含最后一次。记录 0.721、0.866、0.890 和 0.938 各档首次达到的时间以及首次零失败时间。命令行接受 `deltamimic` 作为本仓库的别名，检查点、运行记录和分组统计统一使用上游名称 `nablamimic`。

`time_to_*_s` 给出首次实际测得达到分数要求的时间。`interpolated` 另按[上游复现实验的插值方法](https://github.com/sailab-ai/NablaMimic/blob/v0.3.1/docs/results/lafan1_v2/README.md)，用相邻两个评测点的回报、时间和更新数估计首次越过各档的时刻，再对种子求均值。若第一个点已满足阈值，就使用第一点。失败次数始终来自实测。用论文版的[五条公开曲线](https://github.com/sailab-ai/NablaMimic/blob/v0.3.1/docs/results/reference/nablamimic_arxiv_v2_lafan1.json)可独立验证插值计算。DSW 已缓存这份输入。它与本次默认配置的训练结果分开保存。

```sh
python3 xla/check_nabla_reference.py "$XDATA/reference/nablamimic_arxiv_v2_lafan1.json" \
    "$XDATA/check-nabla-reference.json"
```

## 训练和推理分别运行了哪些代码

[export.jl](export.jl) 用 Lux.Dense、Lux.WrappedFunction 和 Enzyme 生成前向与反向图。Reactant 导出 8 个 StableHLO 模块时只需形状样例，导出阶段固定使用 CPU。每次使用前都核验导出源码及图文件的 SHA-256。图只含矩阵乘、偏置、激活及其导数。导出时采用互不相同的示例维度 31、17、23，[链接器](lux_hlo.py)仅对张量类型中的维度做特化，再验证函数签名。需要混合精度时将矩阵乘的结果类型设为 FP32，以保留 BF16 输入和 FP32 累加值。

[networks.py](networks.py) 将训练器的实时参数接到 Lux 图。JAX 的自定义 VJP 调用 Enzyme 导出的反向图，之后由 GPU XLA 将网络、循环及优化器一起编译。Python 负责组装训练和仿真，迭代中没有跨进程调用 Julia。世界模型和策略输出的舍入点按上游设置，v2 保留原有的融合归一化 CUDA 内核。数据采集、MuJoCo Warp 或 NablaEngine 物理、目标和优化器仍用相应上游实现。XLA 在单卡上选择实际调度顺序。

- BlinkMimic 用 XMimic v1 的 reference learner 实现对应的 main 训练方案。采用 500 行约束容量与完整探测，禁用快速学习器的延迟权重梯度。
- [InstantTrack](instant.py) 在同一个 XLA 模拟器上使用 v1.4 的采集及世界模型快照、滞后一轮的价值估计、目标批编码、余弦学习率尾部和失败优先的 372/1,489 个活动探测世界。原实现的 PyTorch CUDA 流由 XLA 依赖关系表达。两者都使用 XMimic 上游转换器严格加载到 PyTorch 策略，核对校验动作，再由各自上游评测。
- XMimic v1 原版训练每个世界分配 256 行约束，评测分配 500 行。若出现 `nefc overflow`，可以用 `--njmax 500` 单独复测。不同容量的实验分开统计。XMimic v2、XSoma v2 采用单卡 best1 的奖励、网络、采集与训练设定。保留实际 Blackwell 设备描述，禁用 XMimic 针对 H100 的 XLA 代价模型覆盖。XSoma v2 的 best1 计时从初始化和预热之后开始。
- ∇Mimic 的 actor 和 critic 均使用 Lux。环境的雅可比向量乘积保留 NablaEngine 的解析伴随，使用上游修补过的 MuJoCo Warp 库。
- [evaluate.py](evaluate.py) 在独立进程中调用固定提交的原版评测脚本。原版网络实现不安装训练时的 Lux 替换。每个实验保存配置、训练与评测曲线、检查点、`lux.json` 和 `summary.json`。不能将训练回报、重置探测失败数和正式评测结果混用。

## 新建环境

使用 Linux x86-64、支持 CUDA 12 的 NVIDIA 驱动、nvcc 12.8、C++ 编译器、uv、Python 3.11 和 3.12。以下命令从 `motion/` 执行。需要访问 GitHub、PyPI、Hugging Face 和 NVIDIA Warp 发布页。模型与数据只在实验目录下载。

```sh
julia --startup-file=no --project=. -e 'import Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmarks -e 'import Pkg; Pkg.instantiate()'
mkdir -p runs
export XDATA="$(mktemp -d "$PWD/runs/lux.XXXXXXXX")"
export SOURCES="$XDATA/official" KERNELS="$XDATA/kernels"
python3.12 xla/sources.py "$SOURCES"
export JAX_PYTHON="$XDATA/jax/bin/python" FAST_PYTHON="$XDATA/fast/bin/python"
export TORCH_PYTHON="$XDATA/torch/bin/python" NABLA_PYTHON="$XDATA/nabla/bin/python"
uv venv --python 3.11 "$XDATA/jax"
uv pip install --python "$JAX_PYTHON" -r "$SOURCES/xmimic/requirements.txt" joblib cloudpickle
uv venv --python 3.12 "$XDATA/fast"
uv pip install --python "$FAST_PYTHON" -r "$SOURCES/xmimic2/requirements.txt" joblib cloudpickle
uv pip install --python "$FAST_PYTHON" --no-deps nablaengine==1.0.5
(cd "$SOURCES/xmimic2" && bash native/build_xmk.sh "$XDATA/fast")
(cd "$SOURCES/xsoma2" && bash native/build_xtk.sh "$XDATA/fast")
(cd "$SOURCES/blinkmimic" && UV_PROJECT_ENVIRONMENT="$XDATA/torch" \
    uv sync --python 3.12 --frozen --no-install-project)
PYTHON=python3.12 bash "$SOURCES/nablamimic/scripts/setup_env.sh" "$XDATA/nabla"
python3.12 xla/assets.py "$SOURCES" --torch-python "$TORCH_PYTHON"
export NVCC="$(command -v nvcc)" XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$XDATA/jax-cache" WARP_CACHE_PATH="$XDATA/warp-cache"
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
julia --startup-file=no -O1 --project=benchmarks xla/export.jl "$KERNELS"
```

[releases.json](releases.json) 固定上游版本。[sources.py](sources.py) 下载对应版本的源码并核对训练和评测文件。[assets.py](assets.py) 验证 40 份动作 CSV、35 份 G1 网格、64 份 Menagerie 文件和模型，数据集来自 [LAFAN1 G1 重定向数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)。XSoma 使用其源码附带的模型。共享的数据目录通过符号链接绑定。已安装的 Python 环境可直接设置上述四个解释器路径。单独使用 v1 无需安装 v2、∇Mimic 和 PyTorch 环境，准备数据时加 `--no-nabla` 并略去 `--torch-python`。

## 重跑与核验

完整评测可按需要逐个执行。每种方法单独占一轮训练和评测。种子用 `--seed` 指定，默认 0。XSoma 用 `--minutes`，BlinkMimic 和 ∇Mimic 用 `--iterations`。XMimic 或 InstantTrack 可选其中一个预算参数。修改时长或迭代数会改变实验预算。以下为独立的单种子示例，使用新的 `suite` 目录。

```sh
suite=$(mktemp -d "$XDATA/suite.XXXXXXXX")
for m in xmimic instanttrack blinkmimic xsoma xmimic2 xsoma2 nablamimic; do
    julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
        "$m" "$SOURCES" "$KERNELS" "$suite/$m-s0" --seed 0
done
julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    xsoma2 "$SOURCES" "$KERNELS" "$suite/xsoma2-fine-s0" --minutes 0.6 --seed 0
python3 xla/study.py --out "$suite/study" "$suite"/*-s0
```

[report.py](report.py) 检查训练预算、保存间隔、有效数值、评测覆盖率和协议。报告给出首次连续达标时间、此后回落次数和一直保持到末次的起点。[study.py](study.py) 复查逐点曲线和原始结果摘要，区分不同训练预算与网格。若有种子没达到阈值，`misses` 会列出种子，时间统计中的 `n` 仅计算达标的种子。XSoma v2 的无回落达标时间、环境步数和未达标的种子分别看 `sustained_from_s`、`sustained_env_steps` 和 `sustained_misses`。硬件、编译和仿真器会影响计时。跨设备的绝对时间不能作为同卡加速比。

合并多批实验时，给 `--root` 传入共同的上级目录。这样可以在不同预算下重复使用相同的种子目录名。例如以下命令将 `fine/xsoma2-s0` 和 `long/xsoma2-s0` 分别写入 `fine--xsoma2-s0.json` 和 `long--xsoma2-s0.json`，保留相对目录名方便找到权重。

```sh
python3 xla/study.py --root "$XDATA" --out "$XDATA/combined" \
    "$XDATA"/fine/xsoma2-s* "$XDATA"/long/xsoma2-s*
```

若已安装 Matplotlib，可用 `"$JAX_PYTHON" xla/curves.py "$suite/study"` 生成曲线图。上图各条线代表一次独立训练，下方每个刻度代表一次真实评测。绿色表示该次通过，灰色表示该次未通过。红点标出首次连续通过的起点，XSoma v2 取此后不再回落的起点，∇Mimic 取首次零失败。

有原始输出时，可以用 [check_scores.py](check_scores.py) 做独立复核。它按索引定位每次训练并检查评测文件哈希，调用上游的 `time_to_target.py`、`compare.py` 或 `make_figures.py`，对照逐个检查点和达标时刻。∇Mimic 逐点核对 `nablapo.cli.eval` 的原始输出。`quality.py --check-exports` 对 InstantTrack 和 BlinkMimic 的每个检查点验证 NPZ 与 PyTorch 权重、偏置、归一化参数和时间戳，记录两份文件的 SHA-256。下面的命令对应 DSW 的总索引，单组实验可换成其训练根目录与 `results` 目录。未包含 PyTorch 评测的组可跳过第二条命令。

```sh
audit=$(mktemp -d "$XDATA/recheck.XXXXXXXX")
cp benchmark_results/mimic/xla/*.json "$audit/"
"$JAX_PYTHON" xla/check_scores.py "$SOURCES" "$XDATA" "$audit" --out "$audit/check-scores.json"
"$TORCH_PYTHON" xla/quality.py --check-exports "$XDATA" "$audit"
python3 xla/check_scores.py --verify "$audit"
```

补充评测文件 `quality-*.json` 中的 `requested_trials` 和 `requested_points` 分别记录运行目录名与种子、指定的取点方式。核验要求每个组合恰好出现一次。如果存在 `check-exports.json`，还会对照其中每个选定检查点的原始和转换权重哈希。早期的三份归档已按当时的启动命令补齐清单，保留原始测量值。自行迁移旧报告时应从原命令恢复这两项，单靠现存结果行无法识别整组缺失。

若需复核每个种子是否达到官方目标，可将同一方法的独立输出目录传给 `study.py --out`。将训练和评测的标准输出及错误输出保存到各实验目录的 `console.log`，统计脚本会按训练和评测阶段分别记录约束容量溢出和求解器达到迭代上限的提示。提示次数不代表受影响的机器人数量。下例使用 BlinkMimic 的三个独立训练目录，计算每种动作各跑一次时的身体、关节和足底误差。指定 `--points 2000 7.8min` 会比较第 2,000 轮和训练 7.8 分钟以内的最后一次保存。也可用 `last` 取末次策略。跟踪精度与四副本的达标判定分开统计。

```sh
julia --startup-file=no --project=. -O1 scripts/mimic_xla.jl \
    blinkmimic "$SOURCES" "$KERNELS" "$XDATA/blink-study" --seeds 0:2
"$TORCH_PYTHON" xla/quality.py "$SOURCES" "$XDATA/blink-quality" \
    "$XDATA"/blink-study/blinkmimic-s[012] --points 2000 7.8min
```

以下命令分别对照上游网络的前向与反向结果。比较相同权重、输入和余切，检查输出形状、精度、有限性及逐个张量的相对 L2 误差，误差上限为 0.005。另有 InstantTrack 探测、余弦衰减和评分器测试。DSW 上的结果见 [v1](../benchmark_results/mimic/xla/check-v1.json)、[v2](../benchmark_results/mimic/xla/check-v2.json) 和 [∇Mimic](../benchmark_results/mimic/xla/check-nabla.json)。

```sh
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false "$JAX_PYTHON" xla/check.py \
    "$SOURCES" "$KERNELS" "$XDATA/check-v1.json"
"$FAST_PYTHON" xla/check_fast.py "$SOURCES" "$KERNELS" "$XDATA/check-v2.json" v2
"$NABLA_PYTHON" xla/check_fast.py "$SOURCES" "$KERNELS" "$XDATA/check-nabla.json" nabla
JAX_PLATFORMS=cpu "$JAX_PYTHON" xla/check_instant.py "$SOURCES"
python3 xla/test_report.py
julia --startup-file=no --project=. -O1 test/runtests.jl
```

## Julia 独立推理

[policy_arrays.py](policy_arrays.py) 读取已评测的最后一个 NPZ，核对 SHA-256，用原版网络生成一致性输入和参考输出。动作跟踪的输入包含检查点自带的四个样例及其扰动。XSoma 和 ∇Mimic 使用固定随机输入。输出为小端 Float32 数组和 JSON，部署时无需运行 Python。∇Mimic 导出时使用 `NABLA_PYTHON`，其余使用 `JAX_PYTHON`。这组检查衡量网络数值一致性，正式得分来自完整仿真。

```sh
RUN="$suite/xmimic-s0"
JAX_PLATFORMS=cpu "$JAX_PYTHON" xla/policy_arrays.py "$SOURCES" "$RUN" "$RUN/policy"
julia --startup-file=no --project=benchmarks -O1 xla/policy.jl "$RUN/policy"
julia --startup-file=no --project=benchmarks -O1 xla/policy.jl --single "$RUN/policy"
```

[policy.jl](policy.jl) 中的 `load_policy(dir)` 返回 Julia 函数、参数、样例输入和参考动作。`compile_policy(policy)` 返回编译函数及设备参数。相同形状可以直接替换设备端输入。跟踪策略的观测矩阵按特征、历史、批次排列，目标按特征、批次排列，动作包含参考位置残差。∇Mimic 返回部署接口的残差动作，执行器目标仍需按上游策略规范换算。速度控制只需要当前观测。默认写入批量 512 的 `inference.json`，`--single` 使用同一个策略和第一个输入单独编译，写入批量 1 的 `single.json`。计时包括同步等待，排除编译、热身、数据传输与仿真。

两次推理均从结果数组读取实际设备型号和计算平台。单线程 Julia、单线程 BLAS 下，CPU 和 GPU 分别测量 15 次和 100 次。若所有实验都已完成两种批量的核验，重新生成索引后可用 `python3 xla/study.py --verify "$suite/study" --require-inference` 检查是否遗漏任何一次推理。该选项还核对两次推理的设备、Julia 源文件、导出的策略元数据和输入数组。相对 L2 误差需小于 0.005，最大绝对误差除以参考动作绝对值最大值（分母下限为 1）需小于 0.01。

## 来源

上游代码保留各自许可证。适配代码涉及 [XMimic / XSoma](licenses/XMimic-XSoma.txt)、[BlinkMimic](licenses/BlinkMimic.txt)、[InstantTrack](licenses/InstantTrack.txt) 和 [supermimic_vibed](licenses/supermimic_vibed.txt) 的 MIT 许可内容。另见 [XMimic 的第三方声明](https://github.com/nico-bohlinger/xmimic/blob/v1/THIRD_PARTY_NOTICES.md)、[XSoma 的第三方声明](https://github.com/nico-bohlinger/xsoma/blob/v1/THIRD_PARTY_NOTICES.md) 与 [NablaMimic 许可证](https://github.com/sailab-ai/NablaMimic/blob/v0.3.1/LICENSE)。LAFAN1 按 CC BY-NC-ND 4.0 使用，模型和数据衍生权重留在 DSW。仓库只保存代码、汇总指标与哈希。
