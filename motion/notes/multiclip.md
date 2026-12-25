# SuperMimic 衍生策略的多动作训练与评估

[之前的 CPU 训练](mimic.md)里，InstantTrack 跟踪同一段动作，在第 320 轮能走 123 步，第 1,200 轮只走了 48 步。保留最终策略的同时，按完整动作选择另一个检查点，可以找出训练途中表现更好的策略。以下流程还可以把不同教师合成一个残差策略，并检查 XSoma 在单个回合内能否跟上变化的速度指令。

| 任务 | 实现 | 不依赖机器人资产的检查 |
| --- | --- | --- |
| 让长短动作获得均等的重置机会 | [按片段采样](../src/mimic/sampling.jl) | [分箱概率和收集器重置](../test/mimic/curriculum.jl) |
| 保留完整动作表现最好的策略 | [整段评分](../src/mimic/selection.jl) | [短片段、末步摔倒和并列](../test/mimic/selection.jl) |
| 把多位教师压缩成一个学生 | [残差策略蒸馏](../src/mimic/distill.jl) | [动作单位、窗口、权重和重载](../test/mimic/distill.jl) |
| 评估加速、转向和制动 | [XSoma 连续指令](../src/xsoma/evaluation.jl) | [坐标系、相位与提前终止](../test/mimic/xsoma_profile.jl) |

后续的[闭环微调实验](refinement.md)沿用下方策略与动作，比较自适应重置、DAgger、交叉熵策略搜索和 XSoma 速度指令课程。

## 快速验证

以下命令均从 `motion/` 目录运行。使用 Julia 1.12.6、Python 3.12 和单线程 BLAS。第一次需要安装锁定的 Julia 依赖。第二条 Julia 命令训练一个双关节学生策略。后两条命令分别验证整个 MotionControl 包和报告核验器。

```sh
export JULIA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=. scripts/mimic_distill.jl
julia -O0 --startup-file=no --project=. ../scripts/test_entry.jl test/runtests.jl
python3 test/mimic/test_verification.py
```

## 用 29 关节 G1 复现

有兼容的 mjlab G1 XML、网格、MuJoCo 3.3.7 和 NumPy 时，可以直接设置 `G1_XML`、`MUJOCO_LIBRARY` 和 `PYTHON`。以下为 Linux CPU 环境的设置示例。只解包 mjlab 提供的机器人资产，无需运行其训练框架。

```sh
mkdir -p runs
OUT=$(mktemp -d runs/multiclip.XXXXXXXX)
python3 -m venv "$OUT/venv"
export PYTHON="$PWD/$OUT/venv/bin/python"
"$PYTHON" -m pip install -r requirements-mujoco.txt
"$PYTHON" -m pip download --no-deps --only-binary=:all: -d "$OUT" mjlab==1.6.2
"$PYTHON" -m zipfile -e "$OUT/mjlab-1.6.2-py3-none-any.whl" "$OUT/assets"
export G1_XML="$PWD/$OUT/assets/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
export MUJOCO_LIBRARY=$("$PYTHON" -c 'import mujoco, pathlib; print(next(pathlib.Path(mujoco.__file__).parent.glob("libmujoco.so.*")))')
```

[动作生成器](../scripts/mimic_references.py)写出带关节名称的 60 Hz NPZ，首帧用于重置。左臂和右臂动作分别有 45 和 105 个跟踪目标，双臂动作有 75 个。肩和肘按余弦曲线弯曲再返回，速度使用曲线的解析导数。参考骨盆固定在 0.758 m，实际机器人在 MuJoCo 中使用浮动基座。这些是为检查训练与数据流构造的动作，不提供真实动捕基准。

```sh
"$PYTHON" scripts/mimic_references.py "$G1_XML" "$OUT/clips"
for method in instanttrack blinkmimic xmimic nablamimic; do
    julia -O0 --startup-file=no --project=. scripts/mimic.jl \
        --smoke --balance-clips --select-every 2 --validation "$OUT/clips/both.npz" \
        "$method" "$G1_XML" 60 3 "$OUT/$method" "$OUT/clips/left.npz" "$OUT/clips/right.npz"
done
julia -O0 --startup-file=no --project=. scripts/xsoma.jl \
    --smoke --command-profile "$G1_XML" 3 "$OUT/xsoma"
"$PYTHON" scripts/verify_mimic_runs.py "$OUT" "$G1_XML" "$OUT/clips/left.npz" \
    --extra-motion "$OUT/clips/right.npz" --extra-motion "$OUT/clips/both.npz" > "$OUT/summary.json"
```

每个脚本的输出目录都要使用新路径。这里用 `--smoke` 缩小网络和窗口，在三轮内覆盖优化器更新、探测、直接仿真梯度或并行训练等分支。若要换成真实动作，先核对各文件的采样率和机器人关节名。仅当没有关节名、且已确认列顺序与机器人完全一致时才传入 `--model-order`。

## 让不同长度的参考动作获得同样多的练习起点

假设三个动作分别有 1、5、11 个可重置帧，每秒 4 帧。原采样器按约一秒分箱，三个动作分别有 1、2、3 个箱。训练开始时没有失败记录，按全库均匀抽箱，三个动作被选中的概率分别为 1/6、2/6、3/6。启用 `balance_clips=true` 后，每个动作的概率都是 1/3。在第二个动作里，最后一个箱只有 1 帧，应获得该片段 1/5 的概率，剩下 4 帧均分 4/5。

[重置采样器](../src/mimic/sampling.jl)先等概率选择动作片段，再只计算该片段各箱的概率。在 [mimic.jl](../scripts/mimic.jl) 命令中加 `--balance-clips`，或在 Julia 中传入 `Mimic.XMimic(balance_clips=true)` 即可启用，InstantTrack、BlinkMimic 和 NablaMimic 也接受同一参数。默认沿用原来的全库采样。可调用 `Mimic.probabilities(tracker.bins, tracker.recipe.probe_share; balance_clips=true)` 查看全库分箱概率。

- 每箱内均匀抽取重置帧。片段最后一帧只作跟踪目标，第一步目标总是重置帧的下一帧。
- 片段内的基本分布混合三项。20% 按重置帧数分配，50% 按帧数乘以跟踪质量缺口的平方分配，30% 按摔倒统计分配。后两项缺少信号时，各自回到片段内均匀抽帧。
- 若本片段存在部署探测的失败记录，用 `probe_share` 指定的份额按这些记录分配，剩余份额沿用基本分布。探测结果不会改变其他片段的重置概率。

这里均衡的是重置机会。回合长度与失败率仍会影响各片段在回放缓冲区中的转移数。[测试](../test/mimic/curriculum.jl)对照手算概率，并用固定种子抽取 20,000 次重置，逐帧核对频率。

## 保留整段跟踪表现最好的检查点

`--select-every N` 在采集预热后、任何参数更新之前评一次，再于每 N 轮和最后一轮评估。若轮数正好是 N 的倍数，末轮只评一次。默认不开启选优。上面的三轮实验比较第 0、2、3 轮，若模型从第一轮起就退化，也能保留初始策略。

- `--validation FILE` 可以重复传入。加载这些参考动作后只在独立于训练采集的模拟器上评估，不参与训练采样、归一化或探测。脚本拒绝指向同一路径的训练与验证文件。文件副本或来自同一长动作的重叠片段仍需使用者自行排除。若不传此参数，选优使用训练集，报告标记为 `training`。
- `Mimic.evaluate_library!(env, policy, library)` 按原顺序从各片段首帧重置。每段回报除以 `5 × dt × 请求步数`，摔倒后剩余步数仍在分母中。完成率为实际步数除以请求步数。最后一步摔倒时完成率为 1，成功数仍记为 0。
- 先比较完整成功的片段数，再依次比较各片段等权平均回报、最低片段回报和平均完成率。四项都相同时保留更早的检查点。只在相同的片段和窗口之间比较。
- `policy.jls` 仍为最后一轮的部署策略，`best.jls` 是选出的快照。两者分别重载核对。`report.json` 的 `selection.candidates` 保存全部分数和逐片段结果，`selection.best_iteration` 给出胜出轮次。原来的 `prefix` 和 `evaluations` 始终对应末轮策略在训练动作上的回放。

[报告核验器](../scripts/verify_mimic_runs.py)从逐片段回放重新计算排名，检查轮次、分母、完整性和重载标记，并输出策略文件的 SHA-256。它不会反序列化策略。Julia 的 `.jls` 文件只能从可信来源加载。选出的动作已经用于选择检查点，衡量泛化时还要另备测试集。

## 把多位跟踪教师蒸馏成一个残差策略

[策略蒸馏](../src/mimic/distill.jl)为每个动作片段指定一位已部署的教师。教师可以来自 InstantTrack、BlinkMimic、XMimic、∇Mimic，也可以重复使用同一个策略。所有参考和策略须使用相同机器人的关节顺序、动作缩放和中立位。部署文件未记录关节名称，调用前需要自己核对顺序。每个片段的第 t 帧状态对应第 t+1 帧开始的参考窗口，越过片尾时重复最后一帧。教师和学生各用自己的窗口长度、步幅和归一化统计。

学生独立初始化一个 Lux 编码器和解码器。教师前向计算一次生成固定标签，训练只更新学生。损失对经过动作裁剪与缩放后的关节位置目标求均方误差，单位为 rad²。片段内各步和关节等权，不同长度的片段各占相同的总权重。报告中的 `rmse` 为片段均方误差平均值的平方根，`per_clip` 为各段的均方根误差，单位均为 rad。

在 `motion` 目录执行[示例脚本](../scripts/mimic_distill.jl)。无参数时无需 MuJoCo，脚本使用临时目录，传入全新目录名即可保留 `policy.jls` 和 `report.json`。

```sh
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
julia -O0 --startup-file=no --project=. scripts/mimic_distill.jl
```

合成实验使用两位随机初始化后冻结的双关节残差策略。训练片段共 256 个样本，另两段改变相位和频率的留出轨迹共 168 个样本。观测的第一关节位置含速度相关偏差。对照策略将残差置零，直接采用下一帧目标。实验测量的是动作模仿误差，无法证明机器人站立或跟踪的稳定性。

两位教师分别有 2,698 和 2,938 个参数，学生有 1,574 个。种子 213、批量 64、Adam 学习率 0.003，训练 100 轮后，训练集 RMSE 从 0.23866 降至 0.00100 rad。留出轨迹上，直接采用下一帧目标的 RMSE 为 0.24136 rad，学生为 0.00597 rad。

有真实 G1 模型和可信的策略文件时，脚本的后续参数按“教师、动作”成对传入。下面将训练过的 InstantTrack 和 XMimic 末轮策略分别用于左右臂。

```sh
julia -O0 --startup-file=no --project=. scripts/mimic_distill.jl \
    "$G1_XML" 60 20 "$OUT/student" \
    "$OUT/instanttrack/policy.jls" "$OUT/clips/left.npz" \
    "$OUT/xmimic/policy.jls" "$OUT/clips/right.npz"
```

该命令用各片段自身的状态训练，保存并重新加载学生后核对误差。报告的 `comparisons` 列出教师和学生在同一训练片段上的独立 MuJoCo 闭环回放。学生只接收状态和参考窗口，两个教师对完全相同输入给出不同指令时，可能学到折中动作。

如需使用对齐的实测状态，给 `states` 传入按片段排列、形状与参考一致的广义状态矩阵。以下代码假设已有 `task`、`library` 和 `measured`。

```julia
using MotionControl, Random
teachers = Mimic.load_policy.(["instanttrack/policy.jls", "xmimic/policy.jls"])
cfg = SuperMimic.TrainingConfig(actor_hidden=(16,16), latent_dim=4,
    goal_frames=3, goal_stride=2, learning_rate=0.003f0)
fit = Mimic.distill_policy(task, library, teachers; states=measured,
    config=cfg, epochs=20, batch_size=64, rng=MersenneTwister(213))
@show fit.before.rmse fit.after.rmse
Mimic.save_policy("student.jls", fit.policy)
```

用 `Mimic.distillation_error(fit.policy, task, held_out_library, teachers)` 可单独评估未参与训练的参考片段。检查点沿用 `Mimic.load_policy` 和 `Mimic.evaluate!` 接口。

## XSoma 在同一回合内换速和转弯

原来的三个固定指令各自从静止状态开始。给 [XSoma 训练脚本](../scripts/xsoma.jl) 加上 `--command-profile` 后，训练前和训练后还会各执行一条连续指令序列。评测使用独立模拟器，切换指令时保留机器人姿态、速度、上一步动作和步态时钟。训练后分别用内存中的策略和重新加载的策略执行整条序列，结果一致才写出报告。这个开关不改变训练过程。

在 `motion/` 目录运行，先设置 `MUJOCO_LIBRARY` 与 `G1_XML`，输出目录使用新路径。

```sh
julia -O0 --startup-file=no --project=. scripts/xsoma.jl --smoke --command-profile "$G1_XML" 3 runs/xsoma-profile
```

| 阶段 | 步数 | 前向速度 (m/s) | 侧向速度 (m/s) | 绕机体 z 轴角速度 (rad/s) |
| --- | ---: | ---: | ---: | ---: |
| 站立 | 50 | 0 | 0 | 0 |
| 前进 | 150 | 0.4 | 0 | 0 |
| 向左转弯 | 100 | 0.1 | 0 | 0.5 |
| 侧移并向右转弯 | 100 | 0 | −0.25 | −0.5 |
| 停步 | 100 | 0 | 0 | 0 |

[自定义指令](../src/xsoma/evaluation.jl)用 `XSoma.evaluate_profile!(env, terrain, policy, [(steps=50, velocity=(0,0,0)), (steps=100, velocity=(0.4,0,0.3))])`。整条序列只重置一次，默认起点为 `origin=(0,0)`。每一步按执行动作后的机体姿态，把实测线速度和角速度从世界系旋转到机体系。报告给出平面速度向量差的欧氏范数均值 `mean_velocity_error` 和绕机体 z 轴角速度差的绝对值均值 `mean_yaw_rate_error`。整体均值按实际执行步数加权。

`report.json` 的 `command_profile.before` 和 `command_profile.after` 分别记录训练前后结果，各有分段列表 `segments`。比较误差时同时核对 `steps` 与 `requested`。正常完成为 `completed`。触发摔倒的最后一个有效观测计入 `fall` 段，模拟器丢弃的不稳定步不计入 `unstable` 段。此后未到达的阶段标为 `unreached`。没有有效观测时，误差写作 JSON 的 `null`。

### 为什么还要检查姿态

旧版只用骨盆、髋和肩的近似包围半径检查地形接触。在这次 G1 短训练中，沿用该判据会把倒地静止算作继续执行。直接读取 MuJoCo 的 `qpos`，可以看到机体向上轴与世界竖直轴的点积在第 70 步低于 0.5，骨盆在第 72 步低于 0.4 m，最终高度仅 0.139 m。此时只看完成步数会误导读者。

[当前判据](../src/xsoma/XSoma.jl)保留接触检测。骨盆距其所在方块表面不超过 0.4 m，或机体向上轴与竖直轴的点积不超过 0.5（倾角至少 60°），也判为摔倒。高度相对地形计算，转向本身不会触发倾角条件。采集、想象训练和两种评估都用这项判断。想象训练前向采用硬终止，反向使用限制最紧的一项的平滑代理导数。这两个阈值是本次 G1 实验采用的工程设定。

## G1 短训练记录

这次使用 mjlab 1.6.2 的 29 关节 G1、MuJoCo 3.3.7、NumPy 1.26.4、Julia 1.12.6、4 个 Julia 线程和单线程 BLAS。四种方法各训练 3 轮，只验证短训练与部署流程。双臂动作共有 75 个目标，所有 12 次选优回放都完成了整段。表中前三个数值是双臂动作的归一化回报，最后两列是**末轮**策略执行各个训练动作的步数。

| 方法 | 更新前 | 第 2 轮 | 第 3 轮 | 选中轮次 | 左臂 | 右臂 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| InstantTrack | 0.734213 | 0.734429 | 0.734941 | 3 | 45/45 | 79/105 |
| BlinkMimic | 0.734213 | 0.735488 | 0.736266 | 3 | 45/45 | 80/105 |
| XMimic | 0.734213 | 0.737295 | 0.737182 | 2 | 45/45 | 80/105 |
| ∇Mimic | 0.734213 | 0.721177 | 0.716538 | 0 | 45/45 | 80/105 |

XMimic 在第 2 轮的分数比末轮高 0.000113，差距很小。∇Mimic 在这项验证动作上初始策略得分最高。所有方法都在较长的右臂动作上提前终止。单一动作、单一种子和三轮训练不足以给算法排序。

用 InstantTrack 和 XMimic 末轮策略作为教师，各有 8,797 个参数。学生有 5,489 个参数，在 150 个训练样本上蒸馏 20 轮，关节目标 RMSE 从 0.004804 降至 0.000398 rad。左臂闭环回放中，教师与学生的回报分别为 0.913199 和 0.912026，均完成 45 步。右臂回报分别为 0.571933 和 0.570760，两者都在第 80 步失败。

在不参与蒸馏的双臂片段上，两个教师与学生都完成了 75 步，回报分别为 0.734941、0.737182 和 0.731967。另用关闭选优的训练对照检验 InstantTrack 与 XMimic，两者各自的训练历史和最终策略文件都与打开选优时一致。

XSoma 按新终止条件从头训练 3 轮，更新策略 6 次、世界模型 3 次。训练前后都在长序列第 70 步终止，站立 50 步后前进 20 步。在这 70 步上，训练后的平面速度误差为 0.42974 m/s，绕机体 z 轴角速度误差为 0.01557 rad/s。实际到达的两段都没有要求转弯，因此这个角速度误差不衡量转弯能力。

把每段缩短到 10 步，保持指令、地形和策略不变，再执行两次。两次均完成了全部 50 步，各项结果完全一致。两个转弯段的角速度误差分别为 0.50978 和 0.49691 rad/s，与目标模长 0.5 rad/s 接近。模型仍未学会可靠地转弯。

- [五种方法的回放和选优记录](../benchmark_results/mimic/multiclip/summary.json)包含输入、策略和报告的 SHA-256，按上述流程运行核验器即可生成对应的摘要。
- [双关节蒸馏](../benchmark_results/mimic/multiclip/synthetic.json)和 [G1 蒸馏](../benchmark_results/mimic/multiclip/student.json)分别保留训练误差与部署检查。另有 [G1 逐帧核对](../benchmark_results/mimic/multiclip/student-replay.json)，按每个策略的窗口重建输入，独立累积闭环回报。
- [XSoma 短序列记录](../benchmark_results/mimic/multiclip/short-profile.txt)列出 5 段指令的实际步数与误差。
