# G1 跟踪与速度控制的 CPU 实验

完整网络、40 段 LAFAN1、Holosoma 速度控制和 ∇Mimic 解析梯度见 [Lux/XLA 训练与官方评测](../xla/README.md)。本页保留原来的小规模 Julia 实验，便于验证各算法分支。

本仓库中 `Mimic.DeltaMimic` 是 `Mimic.NablaMimic`（∇Mimic）的别名。两个训练入口均接受 `deltamimic`，结果的算法名为 `nablamimic`。

[多动作训练与评估](multiclip.md)介绍四种跟踪器共用的均衡重置、完整动作选优、策略蒸馏和 XSoma 连续速度指令。当前 XSoma 的 CPU 采集、想象轨迹与评估还会按骨盆离地高度和机体倾角判断摔倒。下方 DSW 历史记录沿用当时的接触近似，旧记录中的完成步数不能直接与新判据比较。

本目录用 Julia 1.12、Lux 和 Zygote 做算法复现。仿真默认使用 MuJoCo。四个跟踪实验接受同一份 G1 参考动作，XSoma 只接收速度指令。它们使用 `MotionControl.SuperMimic` 的浮动基座、关节顺序、PD 控制、正向运动学、回放和奖励函数。保留了原版 SuperMimic 的训练接口及 v1 策略格式。

## 方法与边界

| 入口 | 实现和上游来源 | 本仓库的取舍 |
| --- | --- | --- |
| [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) | [残差策略](../src/mimic/Mimic.jl)把下一帧关节位置换算成动作，叠加小幅网络输出。隐藏权重使用 [Muon](../src/mimic/optim.jl)，输入、输出和偏置用 Adam，部署使用 0.995 的参数指数滑动平均。 | 选用 BlinkMimic 之前的主要算法，便于单独验证学习率与探测器。使用 Float32 的五次 Newton–Schulz 迭代。 |
| [BlinkMimic](https://arxiv.org/abs/2611.16422) | [部署探测与采样](../src/mimic/sampling.jl)用独立模拟器、无噪声平均策略探查失败。每片 300 帧，从片前 200–450 帧开始。失败统计每轮乘 0.7，覆盖失败处和同片段之前最多 10 个一秒分箱，占重置概率的 15%。 | 正常配置每 125 轮探测一次，从第 1000 轮开始。训练回合均值达到 0.75 或到第 1400 轮后，策略学习率从基准的四倍线性降到一倍，历时 300 轮。探测同步执行。 |
| [XMimic](https://github.com/nico-bohlinger/xmimic) | [并行训练](../src/mimic/learner.jl)预取窗口与起点，固定上一轮的归一化统计、策略与动力学参数。Julia 任务并行采集、拟合动力学、计算策略梯度及训练价值网络。三项完成后才提交策略更新。 | 模型和仿真运行在 CPU，使用同一进程的多个线程。没有实现上游 JAX/XLA、MuJoCo Warp、多卡流水线或 BlinkMimic 的 CUDA Graph 捕获。 |
| [XSoma v1](https://arxiv.org/abs/2611.20452) | [无参考动作的速度控制](../src/xsoma/XSoma.jl)在 50 Hz 下预测 48 步，无价值网络。动力学输入包括足底净空和 PD 增益。脚、髋、肩和骨盆由运动学计算。硬终止在反向传播时用 sigmoid 导数。每轮两次策略更新，一半回放起点重新采样速度。 | 复用 mjlab G1。MuJoCo 和预测器共用方块地形。足底偏移及躯干部位包围半径近似接触。随机化环境的 PD 增益。原版 Holosoma 的整套资产、接触力判定与域随机化未移植。 |
| [∇Mimic / NablaMimic](https://sailab.ai/nablamimic/assets/nablamimic.pdf) | [直接模拟器梯度](../src/mimic/nabla.jl)按每步样本梯度范数中位数的三倍裁剪反向梯度，再对整个窗口裁剪。默认用 0.02 rad RMS 的动作目标做四次回归，TD(λ) 更新价值网络。G1 站立控制器默认按有限窗口的仿真奖励更新策略，普通残差策略默认加入末端价值。 | 采用论文的回放起点方案。默认 MuJoCo 对整个控制步做中心差分。`--engine native` 按物理子步用[离散伴随](../src/nablaengine/adjoint.jl)回传，局部投影按实际分支求导。两条 CPU 路径均未使用上游 GPU 内核。 |

前三种方法都在半隐式积分上学习位姿修正，对一半世界模型训练窗口做左右镜像。参考足底标签来自每个动作、每只脚的第 5 百分位高度加 1.5 cm，并要求水平速度小于 0.5 m/s。接触和防滑项仅用于想象训练。评测只用基础跟踪奖励，整段归一化分母包含提前终止后的剩余步。

## 用 Julia 训练 G1 站立抬臂

在 `motion/` 目录运行，先将 `G1_XML` 设为 mjlab 1.6.2 的 29 关节 G1 XML 路径。安装 Julia 依赖后，下面的动作生成、训练和回放只需要这个 XML，无需网格文件、Python 或 MuJoCo。

```sh
export JULIA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
mkdir -p runs
ARM=$(mktemp -d runs/nabla-arm.XXXXXXXX)
julia -O0 --startup-file=no --project=. scripts/nabla_references.jl \
    "$G1_XML" "$ARM/clips" --long-tests
julia -O0 --startup-file=no --project=. scripts/mimic.jl \
    --engine native --g1-balance --smoke --balance-clips \
    --select-every 2 --validation "$ARM/clips/both.npz" \
    nablamimic "$G1_XML" 60 3 "$ARM/nablamimic" \
    "$ARM/clips/left.npz" "$ARM/clips/right.npz"
julia -O0 --startup-file=no --project=. scripts/nabla_trace.jl \
    --engine native --fps 60 "$G1_XML" "$ARM/right.json" \
    "$ARM/nablamimic/policy.jls" "$ARM/clips/right.npz"
```

在 [`mimic.jl`](../scripts/mimic.jl) 中，`--engine native` 和 `--g1-balance` 都只适用于 ∇Mimic，可以独立使用。前者把采集、求导、验证和回放切换到 [Julia CPU 后端](nablaengine.md)。后者在网络残差之前加入重力补偿、动作前馈和姿态反馈，针对 60 Hz 双脚站立抬臂设计，也可配合默认 MuJoCo 后端使用。`--balance-clips` 单独控制训练片段的重置概率。要区分控制器和网络各自的作用，见[四组对照与逐步回放](balance.md)。

脚本用左臂和右臂训练，用双臂验证。NablaMimic 使用 `--select-every` 时，`initial.jls` 保存预采集后、首次更新前的策略。`policy.jls` 是末轮策略，`best.jls` 从含第 0 轮在内的验证候选中选出。上例用末轮策略回放右臂，`right.json` 逐步记录质心、骨盆姿态、关节误差与终止原因。三个 `_slow` 片段留给[后续微调测试](refinement.md)。普通残差策略仍保存为 `residual_v1`，启用站立控制的策略保存为 `g1_balance_v1`，均用 `Mimic.load_policy` 加载。回放时沿用训练时的模型关节顺序和控制频率。

要复现旧版带反馈训练，可显式传入 `--actor-objective bootstrap`。新默认值 `window` 在参考片段结束时截断每个样本，策略不使用末端价值梯度。两种模式都训练价值网络。见[目标函数、训练种子和第 30 轮复测](stability.md)。

NablaMimic 还可以通过 `--policy-ema 0.95` 单独平滑部署权重，同时保留 `online.jls` 用于比较。默认关闭。加上 `--save-every 1` 后，训练结束也能用不同的系数离线重建策略。见[60 轮对照和分轮保存](averaging.md)。

配合 `--select-every` 可重复指定 `--validation`。默认先比完成片段数，再比均值。加入 `--select-rank worst` 后，完成数相同时先比最差片段。已有权重也可用[原生 Julia 选择器](selection.md)重新回放，无需重新训练。

### NPZ 参考动作

使用 `NablaEngine.Env` 时，[`SuperMimic.load_motion(path, env)`](../src/nablaengine/motion.jl) 默认用 Julia 解码，返回 71 行、每列一帧的 G1 状态矩阵。归档需要 `fps`、`joint_pos`、`joint_vel` 和世界系根状态。可以直接提供 `root_pos_w`、`root_quat_w`、`root_lin_vel_w`、`root_ang_vel_w`，也可以使用 mjlab 对应的 `body_*` 数组，此时第一个刚体必须是浮动根。四元数顺序为 wxyz。帧率须与控制频率匹配，加载时不重采样。

有 `joint_names` 时按名称重排关节列。无名称时可用 `joint_order` 传入源文件的列名顺序，若已确认使用模型顺序，可在 `mimic.jl` 加 `--model-order`。[`nabla_references.jl`](../scripts/nabla_references.jl) 通过 `NablaEngine.save_motion(path, env, clip)` 写出含关节名、根状态和关节状态的压缩 NPZ，状态精度为 Float32。该格式不含其余刚体的逐帧轨迹。MuJoCo 后端继续通过 Python 和 NumPy 加载动作。

## 在 DSW 复现

以下命令和历史结果使用默认 MuJoCo 后端，未启用 G1 站立控制。从 [motion 环境说明](../README.md)配置 Julia、`JULIA_DEPOT_PATH`、`PYTHON`、`MUJOCO_LIBRARY`、`G1_XML` 和 `MOTION_NPZ`。命令的工作目录为 `ReproduceEverything/motion`。本次输入为 mjlab 29 关节 G1 和 60 Hz 的 HandsUp。仅在 NPZ 已按模型顺序排列时指定 `--model-order`。有 `joint_names` 的其他动作可省去此参数。多个 NPZ 可依次传入。

```sh
export JULIA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p runs
OUT=$(mktemp -d runs/mimic.XXXXXXXX)
julia --startup-file=no --project=. -O1 test/runtests.jl
for method in instanttrack blinkmimic xmimic nablamimic; do
    n=120
    if [ "$method" = nablamimic ]; then n=6; fi
    julia --startup-file=no --project=. -O1 scripts/mimic.jl --smoke --model-order \
        "$method" "$G1_XML" 60 "$n" "$OUT/$method" "$MOTION_NPZ"
done
julia --startup-file=no --project=. -O1 scripts/xsoma.jl --smoke "$G1_XML" 12 "$OUT/xsoma"
python3 scripts/verify_mimic_runs.py "$OUT" "$G1_XML" "$MOTION_NPZ" > "$OUT/summary.json"
```

跟踪脚本的 `--smoke` 采用宽度 24、3 步想象和 2 步世界模型窗口，第二轮开始探测，第一轮触发学习率衰减。用 `--pilot` 可换成 10 步想象、4 步世界模型窗口、每轮三次世界模型更新和更宽的网络，第 100 轮起每 25 轮探测一次，最晚第 200 轮触发衰减。两档参数用于在有限时间内实际走到关键分支。XSoma 的 `--smoke` 保持 48 步想象，只缩小网络、回放、批次与模型拟合窗口。不带这两个选项时使用各模块的常规配置。

```sh
PILOT=$(mktemp -d runs/pilot.XXXXXXXX)
for method in instanttrack blinkmimic xmimic nablamimic; do
    n=1200
    if [ "$method" = nablamimic ]; then n=48; fi
    julia --startup-file=no --project=. -O1 scripts/mimic.jl --pilot --model-order \
        "$method" "$G1_XML" 60 "$n" "$PILOT/$method" "$MOTION_NPZ"
done
julia --startup-file=no --project=. -O1 scripts/xsoma.jl --smoke "$G1_XML" 120 "$PILOT/xsoma"
python3 scripts/verify_mimic_runs.py "$PILOT" "$G1_XML" "$MOTION_NPZ" > "$PILOT/summary.json"
```

每个方法使用新建子目录。脚本会重新加载自己的 `policy.jls`，逐项比较保存前后的确定性评测。`report.json` 保存初始、短窗口、整段结果与逐轮指标。仅加载可信的 Julia 序列化文件。跟踪检查点使用 `Mimic.load_policy`，输入的第一个参考帧是下一控制步的目标。速度控制使用 `XSoma.load_policy`。检查点只用于推理，未保存优化器和回放缓冲。

[独立检查脚本](../scripts/verify_mimic_runs.py)读取 JSON 并计算 SHA-256，检查更新次数、探测器、学习率、并发标记、动作梯度、短窗口、终止标记与检查点。对只包含前三种跟踪方法的目录可加 `--tracking-only`。长窗口中的失败会保留在报告内。基础 CPU 测试可独立运行 `julia --project=. test/mimic/runtests.jl`，无需 MuJoCo 或外部模型。

## 2026-12-16 DSW 实测

本次使用 AMD EPYC CPU、Julia 1.12.6、4 个 Julia 线程、单线程 BLAS 和 MuJoCo 3.3.7。代码基线为 `0ec50a1`，加入本次改动。模型、完整训练日志及各轮报告在 DSW 的 `ReproduceEverything/motion/runs/mimic-dsw.KRU4QoJT/`。版本库只保留摘要及输入、检查点和报告的哈希。

- [小规模测试](../benchmark_results/mimic/smoke.json)两次独立运行的逐轮训练指标和终止结果一致。25 步跟踪和 50 步速度控制都完成了回放。所有检查点重新加载后均复现了保存前的整段结果。
- [320 轮跟踪](../benchmark_results/mimic/pilot320.json)和[加长训练](../benchmark_results/mimic/pilot.json)使用相同起始种子。跟踪任务只用一个 60 Hz HandsUp 片段。首帧用来重置，余下 440 帧作为目标。表中的步数包含触发终止的那一步。完整回报除以 `440 × 5 × dt`。
- MotionControl 测试在 DSW 通过 641/641 项，包括 SuperMimic 230、Mimic 与 XSoma 56、WYS 83、TGI 272。另用五份故意破坏的临时报告验证了检查脚本的异常路径。

| 跟踪器 | 训练前步数 | 320 轮后步数 | 1,200 轮后步数 | 1,200 轮整段回报 |
| --- | ---: | ---: | ---: | ---: |
| InstantTrack | 72 | 123 | 48 | 0.0566 |
| BlinkMimic | 72 | 77 | 87 | 0.1092 |
| XMimic | 72 | 98 | 104 | 0.1406 |

三次加长训练的前 320 轮都和各自独立的 320 轮运行逐轮一致。InstantTrack 后期出现明显退化。BlinkMimic 和 XMimic 在 1,200 轮里各完成了 45 次探测。XMimic 的 1,200 轮都使用了并行分支。这些模型都未完成整段跟踪。

∇Mimic 单独用 48 轮直接仿真梯度、每轮四次目标回归，跟踪到 85/440 步，整段回报为 0.1331。原生 MuJoCo 中心差分成本与状态和动作维数成正比，因此与前三行训练预算不同。

| XSoma 速度指令 (vx, vy, ωz) | 12 轮完成步数 | 12 轮线速度误差 | 120 轮完成步数 | 120 轮线速度误差 |
| --- | ---: | ---: | ---: | ---: |
| (0, 0, 0) | 500 | 0.121 m/s | 76 | 0.708 m/s |
| (0.4, 0, 0) | 500 | 0.421 m/s | 78 | 0.551 m/s |
| (0.1, 0.2, 0.3) | 500 | 0.309 m/s | 79 | 0.688 m/s |

XSoma 以 500 步为上限。线速度误差是执行期间机体系平面速度与指令差的平均欧氏范数。旋转组合指令从地形内另一位置起步。12 轮时前进误差已超过指令模长，120 轮时三组均提前终止，增加轮数后稳定性下降。这组小网络没有学会可靠的速度跟踪。

以上数据仅用于核对 CPU 算法和接口。短窗口回报无法说明整段表现。全规模 GPU 实验的评测口径、计时和结果单独记录。
