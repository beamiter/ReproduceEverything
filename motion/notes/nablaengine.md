# 原生 Julia NablaEngine 与 ∇Mimic

[MotionControl.NablaEngine](../src/nablaengine/NablaEngine.jl) 是本仓库面向 CPU 的独立复现。[NablaMimic](../src/mimic/nabla.jl) 可以直接对这个仿真器求导，无需先拟合世界模型。给定 G1 XML，Julia 可以生成参考动作、读写 NPZ、训练、选优并逐步回放。训练脚本默认使用 MuJoCo，指定 `--engine native` 即可使用 Julia 后端。原有的 [Lux/XLA 训练与官方评测](../xla/README.md) 使用独立环境。

本页保留未开启平衡反馈的基线。要比较同一组网络权重在开启与关闭反馈时的表现，见 [G1 平衡控制与消融实验](balance.md)。使用 [30 轮训练与梯度核验](stability.md) 可以比较同一控制器下的两种策略目标。

| 目标 | 安装 Julia 依赖后还需要什么 |
| --- | --- |
| 双连杆优化、单元测试 | 无 |
| G1 仿真、梯度核验、生成 NPZ、原生训练与回放 | mjlab G1 的单个 `g1.xml` |
| 可选的训练报告核验 | Python 标准库 |
| 可选的 NPZ 兼容性测试 | Python 和 NumPy |
| 与 MuJoCo 做数值对照、跨引擎回放 | 完整机器人资产、Python、NumPy 和 MuJoCo 3.3.7 |

## 先运行一个无外部资产的例子

在仓库的 `motion/` 目录，使用 Julia 1.12.6。第一次运行要安装锁定的依赖。

```sh
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=2
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia -O0 --startup-file=no --project=. scripts/nabla_demo.jl
julia -O0 --startup-file=no --project=. ../scripts/test_entry.jl test/nablaengine/runtests.jl
```

[双连杆示例](../scripts/nabla_demo.jl)在浮动底座的四个角设置地面接触。每隔 30 ms 给两个铰链一组位置目标，共控制 8 步。程序从末端位置误差反向计算全部 16 个控制量的梯度，并用回溯线搜索优化。12 次更新后，末端与目标的距离从 22.44 cm 降至 0.96 cm。输出包括[路径、损失和优化后的动作](../benchmark_results/mimic/native/demo.json)。

## G1 模型与单步求导

[导入器](../src/nablaengine/g1.jl)针对 mjlab 1.6.2 的 `g1_29dof_rev_1_0`。先为本次实验创建输出目录，以下命令都在同一个终端中运行。

```sh
mkdir -p runs
OUT=$(mktemp -d "$PWD/runs/nabla.XXXXXXXX")
```

已有模型时，用 `export G1_XML=/实际路径/g1.xml` 指向该文件，可跳过下面的下载步骤。原生仿真无需视觉网格。若还没有模型，可用 Linux 和 Python 3.12 解包完整资产，下载过程不安装 mjlab。

```sh
python3 -m venv "$OUT/venv"
"$OUT/venv/bin/python" -m pip download --no-deps --only-binary=:all: -d "$OUT" mjlab==1.6.2
"$OUT/venv/bin/python" -m zipfile -e "$OUT/mjlab-1.6.2-py3-none-any.whl" "$OUT/assets"
export G1_XML="$OUT/assets/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
```

用原生引擎核验 G1 的控制步梯度。

```sh
julia -O0 --startup-file=no --project=. scripts/check_nabla_gradients.jl "$G1_XML"
```

在 `julia --project=.` 中可以直接调用以下接口。状态 `x` 的 71 个分量依次为根位置、四元数（wxyz）、29 个关节角、世界系根线速度与角速度、29 个关节速度。控制量 `u` 是弧度制的关节位置目标。下例计算下一步骨盆高度对状态和目标的梯度。

```julia
using MotionControl, Zygote
model = NablaEngine.load_g1(ENV["G1_XML"])
env = NablaEngine.Env(model)
x = Float64.(SuperMimic.state(env))
u = Float64.(model.task.neutral_position)
y = NablaEngine.transition(model, x, u)
bar = zeros(length(y))
bar[3] = 1
dx, du = NablaEngine.step_vjp(model, x, u, bar)
gx, gu = Zygote.gradient((a,b) -> NablaEngine.transition(model,a,b)[3], x, u)
@assert dx ≈ gx && du ≈ gu
```

`transition` 返回新的双精度状态。`Env` 以 XML 的根位姿、中立关节角和零速度初始化。它通过 `SuperMimic.reset!` 和 `SuperMimic.step!` 保存单精度状态及时间。多个流可共享只读 `model`，每个批次列需独立的导数流。梯度计算不会推进采集环境。

### 只用 Julia 和 XML 跑一次训练更新

下面的参考动作在内存中创建，目标为保持初始姿态。它用于验证梯度能更新策略。站立稳定性需要单独评测。

```julia
using MotionControl, Random

model = NablaEngine.load_g1(ENV["G1_XML"])
env = NablaEngine.Env(model)
pose = SuperMimic.state(env)
stand = SuperMimic.MotionLibrary([repeat(pose, 1, 51)])  # 50 Hz，1 秒
config = SuperMimic.TrainingConfig(wm_hidden=(8,), actor_hidden=(16,), critic_hidden=(8,),
    latent_dim=4, goal_frames=2, goal_stride=1, horizon=2, actor_batch=2,
    critic_epochs=1, critic_minibatches=1, replay_capacity=64)
tracker = Mimic.Tracker(Mimic.NablaMimic(), [env], stand; config, rng=MersenneTwister(221))
streams = [NablaEngine.Env(model) for _ in 1:config.actor_batch]
weights(t) = last(values(Mimic.deploy(t).base.parameters.decoder)).weight
before = weights(tracker)
result = Mimic.nabla_iteration!(tracker, streams; collect_steps=8)
change = maximum(abs, weights(tracker) - before)
@assert 0 < result.gradient_rms < Inf && 0 < change < Inf
@assert isfinite(result.critic_loss) && all(isfinite, result.losses)
@show model.task.joints pose[3] result change
```

用 Julia 1.12.6 运行上述代码，8 个采集步都有效，梯度 RMS 为 0.262397，策略输出层权重的最大变化为 0.00080049。

## 训练和回放 G1 手臂动作

[Julia 动作生成器](../scripts/nabla_references.jl)以 60 Hz 生成左臂和右臂训练动作，双臂动作只用来选检查点。`--long-tests` 另生成三个 `_slow` 测试片段。脚本写入每个文件后会重新读取并逐值核对。请为动作生成和训练指定尚不存在的输出目录。训练会保存 `report.json`、末轮 `policy.jls` 和验证集选出的 `best.jls`。只加载可信来源的 Julia 检查点。

```sh
C="$OUT/clips"
julia -O0 --startup-file=no --project=. scripts/nabla_references.jl "$G1_XML" "$C" --long-tests
julia -O0 --startup-file=no --project=. scripts/mimic.jl \
  --engine native --smoke --balance-clips --select-every 2 --validation "$C/both.npz" \
  nablamimic "$G1_XML" 60 3 "$OUT/native/nablamimic" "$C/left.npz" "$C/right.npz"
julia -O0 --startup-file=no --project=. scripts/nabla_trace.jl --engine native --fps 60 \
  "$G1_XML" "$OUT/right-trace.json" "$OUT/native/nablamimic/policy.jls" "$C/right.npz"
```

`--balance-clips` 让各训练片段获得相等的重置概率。这里没有传入控制器开关 `--g1-balance`。训练方法也接受 `deltamimic` 别名。[逐步回放](../scripts/nabla_trace.jl)记录根高度误差、倾角、全身质心、足部间隙、动作范围和终止原因，并与 `Mimic.evaluate!` 复核整段得分。

### 原生 NPZ 读写

[Julia 读写器](../src/nablaengine/motion.jl)在 `NablaEngine.Env` 上默认启用。下面将左臂动作另存为带关节名的压缩 NPZ。原文件保持不变。

```sh
julia --startup-file=no --project=. -e '
    using MotionControl
    env = NablaEngine.Env(NablaEngine.load_g1(ARGS[1]; dt=1f0/60))
    clip = SuperMimic.load_motion(ARGS[2], env)
    @assert size(clip) == (71, 46)
    NablaEngine.save_motion(ARGS[3], env, clip)
    @assert SuperMimic.load_motion(ARGS[3], env) == clip
' "$G1_XML" "$C/left.npz" "$OUT/left-copy.npz"
```

自备动作的 `fps` 须与控制频率匹配。归档中的 `joint_pos` 和 `joint_vel` 都是帧数 × 关节数，至少两帧。加载器先校验形状，再按 `joint_names` 重排。根状态可以直接给出 `root_pos_w`、`root_quat_w`、`root_lin_vel_w`、`root_ang_vel_w`，也可以给出对应的 `body_*` 数组并将浮动根放在第一个刚体。四元数按 wxyz 排列，速度使用世界坐标。读入 Julia 后得到状态维数 × 帧数的 `Float32` 矩阵。无名称的旧文件可传 `joint_order=源列名向量`，只有源列顺序与 XML 完全一致时才可在命令行使用 `--model-order`。

### 可选的报告与格式核验

[训练报告核验器](../scripts/verify_mimic_runs.py)只用 Python 标准库。它检查引擎、梯度方法、求解器设置、更新次数、回放与选优记录，同时计算输入和检查点哈希。这个核验器面向 60 Hz、至少三轮的 `--smoke` 或 `--pilot` 实验，要求各训练动作的前 25 步均成功。

```sh
python3 scripts/verify_mimic_runs.py --native-only "$OUT/native" "$G1_XML" "$C/left.npz" \
  --extra-motion "$C/right.npz" --extra-motion "$C/both.npz"
```

历史实验使用 [NumPy 动作生成器](../scripts/mimic_references.py)。两个生成器输出的六段动作读入 `Float32` 后的状态逐位相同，归档的压缩方式、字段类型与文件哈希可能不同。若需比较解码结果，可显式指定 `SuperMimic.load_motion(path, env; python=ENV["PYTHON"])`，或运行[兼容性测试](../test/nablaengine/motion_npz.jl)。

```sh
test -x "$OUT/venv/bin/python" || python3 -m venv "$OUT/venv"
export PYTHON="$OUT/venv/bin/python"
"$PYTHON" -m pip install numpy==1.26.4
julia -O0 --startup-file=no --project=. test/nablaengine/motion_npz.jl
```

### 可选的 MuJoCo 对照

以下步骤需要包含网格的完整 G1 资产。若之前只有 XML，请按前面的下载步骤获取完整目录并更新 `G1_XML`。

```sh
test -x "$OUT/venv/bin/python" || python3 -m venv "$OUT/venv"
export PYTHON="$OUT/venv/bin/python"
"$PYTHON" -m pip install -r requirements-mujoco.txt
export MUJOCO_LIBRARY=$("$PYTHON" -c 'import mujoco, pathlib; print(next(pathlib.Path(mujoco.__file__).parent.glob("libmujoco.so.*")))')
julia -O0 --startup-file=no --project=. scripts/check_nabla_physics.jl "$G1_XML"
julia -O0 --startup-file=no --project=. scripts/check_nabla_centroidal.jl "$G1_XML"
JULIA_NUM_THREADS=4 julia -O0 --startup-file=no --project=. scripts/mimic.jl \
  --engine mujoco --smoke --balance-clips --select-every 2 --validation "$C/both.npz" \
  nablamimic "$G1_XML" 60 3 "$OUT/mujoco/nablamimic" "$C/left.npz" "$C/right.npz"
julia -O0 --startup-file=no --project=. scripts/compare_nabla.jl "$G1_XML" "$OUT/transfer.json" \
  "$OUT/mujoco/nablamimic/policy.jls" "$OUT/native/nablamimic/policy.jls" \
  "$C/left.npz" "$C/right.npz" "$C/both.npz" --fps 60
```

[跨引擎回放](../scripts/compare_nabla.jl)的两个策略参数依次来自 MuJoCo 和原生 Julia 训练。脚本核对关节顺序、任务参数及首帧状态，再让每个策略使用当前引擎的观测闭环控制。每个策略还会重新加载并复测。每条动作从第一帧开始，提前终止的剩余步收益记零，归一化后按片段等权平均。

## 求解器与可微范围

- [刚体动力学](../src/nablaengine/dynamics.jl)支持一个浮动根、固定子体和单铰链子体。复合刚体算法构造质量矩阵，递归牛顿欧拉法计算重力和速度偏置。电机转子惯量计入关节对角项。G1 有 30 个刚体、29 个铰链、35 维广义速度，总质量 33.341142 kg。
- [积分器](../src/nablaengine/integrator.jl)每个物理子步重新计算 PD 力矩并限幅。先更新速度，再用新速度更新位置。世界系角速度对应的四元数增量从左侧相乘。物理限位用关节全范围，跟踪任务的软限位用中间 90%。
- [地面和关节约束](../src/nablaengine/contact.jl)默认迭代 8 轮投影 Gauss–Seidel。检测已接触或按自由速度预计下一子步穿地的点，法向冲量非负，切向累计冲量投影到库仑摩擦圆盘。默认水平地面高度为 0 m，摩擦系数 0.8，穿透修正比例 0.2，法向柔度 0.002。可以把自定义 `NablaEngine.ContactConfig` 传给 `load_g1`。
- [离散伴随](../src/nablaengine/adjoint.jl)保留各子步输入，按相反顺序回传余切。局部用 ForwardDiff 分块求标量内积的梯度，逆质量矩阵的导数利用 `dB = -B * dM * B`。同一目标贯穿所有子步，目标梯度是各子步贡献之和。Zygote 对批内各流独立回传。原生训练不做数值差分，`epsilon` 只影响外部模拟器适配器。

导入范围限于自包含的 G1 MJCF，要求显式惯性参数、四元数姿态和弧度制关节范围。忽略视觉网格。电机参数沿用 SuperMimic 的 G1 配置。31 个胶囊各取两个端点，另有两个球心，共 64 个样点，其中每只脚 14 个。半径参与间隙计算，冲量施加于样点。当前实现只计算水平地面接触，不处理自碰撞、复杂地形或通用 MJCF 的全部物理选项。

梯度以模型参数固定为前提，针对实际执行的有限次迭代计算。接触建立、摩擦切换、关节或力矩饱和处可能没有唯一导数。选定分支的一侧导数不能保证跨分支扰动也成立。此路径没有移植上游 GPU 内核，也未评测真实机器人。

## 数值核验

[梯度脚本](../scripts/check_nabla_gradients.jl)在腾空、落地和滑动三个场景中，各取两个输出余切、六个输入方向、两个中心差分步长（10⁻⁶ 和 10⁻⁷），检查整个控制步。正负扰动和原轨迹必须经过相同的接触分支。误差须小于等于 `1e-7 + 1e-5 × max(|AD|, |差分|)`。加 `--details` 可输出逐项数据。下表按上述命令使用 `-O0`，采用 50 Hz 控制、每步 4 个子步。手臂动作训练采用 60 Hz，同样每步 4 个子步。

| 场景 | 通过数 | 最大绝对误差 | 最大相对误差 |
| --- | ---: | ---: | ---: |
| 腾空 | 24/24 | 3.27 × 10⁻⁹ | 1.24 × 10⁻⁸ |
| 落地 | 24/24 | 1.05 × 10⁻⁶ | 7.03 × 10⁻⁶ |
| 滑动 | 24/24 | 7.21 × 10⁻⁸ | 2.76 × 10⁻⁷ |

[梯度记录](../benchmark_results/mimic/native/gradients.json)检验的是原生前向计算与原生反向传播的一致性。改用 Julia 默认编译设置，在只有 XML 的目录中复测，72 项也全部通过，最大相对误差为 4.36 × 10⁻⁶。浮点舍入会影响差分结果。另用[独立动力学对照](../scripts/check_nabla_physics.jl)检查物理计算。[MuJoCo 参考程序](../scripts/nabla_mujoco_reference.py)独立设置转子惯量，并将根角速度基底转到世界系。对 32 个状态和 960 个刚体局部点，质量矩阵、偏置力、点位置雅可比的最大绝对误差分别为 9.84 × 10⁻⁸、4.51 × 10⁻⁶、1.01 × 10⁻⁸。

[连续 10 步开环对照](../benchmark_results/mimic/native/physics.json)在相同初态和目标序列下运行，中间不重置。下表列出整个过程中各分量的最大绝对误差。两套接触求解器不同，脚本只对无约束动力学和自由飞行设置通过阈值。落地数据用于显示接触近似带来的差异。

| 初态 | 根位置（m） | 关节角（rad） | 关节速度（rad/s） |
| --- | ---: | ---: | ---: |
| 腾空 | 2.38 × 10⁻⁷ | 5.96 × 10⁻⁸ | 6.03 × 10⁻⁷ |
| 最低点距地 5 mm | 0.00144 | 0.0213 | 2.91 |

## NablaMimic 历史基线（未开启平衡反馈）

三轮小网络实验采用种子 1、批量 4、每个窗口 3 步、每步 4 个物理子步。每轮做 4 次固定动作目标回归，目标位移 RMS 为 0.02 rad。[原生训练报告](../benchmark_results/mimic/native/training.json)中三轮动作梯度 RMS 分别为 0.11919、0.11514、0.10992，世界模型更新次数为 0。2 线程和 4 线程生成的末轮及最佳检查点分别逐字节相同。

[末轮策略交换引擎回放](../benchmark_results/mimic/native/transfer.json)的三片段等权平均归一化回报如下。左臂、右臂、双臂分别请求 45、105、75 步。每个组合均完成左臂和双臂动作，右臂均在第 80 步提前终止。重新加载后四组结果逐项相同。

| 训练后端 | 在 MuJoCo 回放 | 在原生 Julia 回放 |
| --- | ---: | ---: |
| MuJoCo 中心差分 | 0.730745 | 0.731119 |
| Julia 离散伴随 | 0.732671 | 0.732894 |

两个后端的双臂验证分数在第 0、2、3 轮中都以第 0 轮最高。原生策略的双臂回报从 0.73485 降至 0.72159。上表使用末轮策略以检验参数更新后的迁移表现。三段均为合成轨迹，且双臂已用于选优，均不能作为独立泛化评估。

### 延长训练与慢速动作测试

下面沿用相同种子和小网络，在两个后端各训练 30 轮，每三轮用双臂动作选优。完整复测需先配置上面的 MuJoCo 环境。慢速左臂、右臂和双臂分别要求连续跟踪 120、150 和 180 步。它们与训练、验证动作具有相同的关节路径，改变了持续时间和目标速度，均未参与更新或选优。

```sh
export JULIA_NUM_THREADS=2
D="$OUT/long"
for engine in native mujoco; do
  julia -O0 --startup-file=no --project=. scripts/mimic.jl \
    --engine "$engine" --smoke --balance-clips --select-every 3 --validation "$C/both.npz" \
    nablamimic "$G1_XML" 60 30 "$D/$engine/nablamimic" "$C/left.npz" "$C/right.npz"
done
for checkpoint in policy best; do
  julia -O0 --startup-file=no --project=. scripts/compare_nabla.jl \
    "$G1_XML" "$D/$checkpoint-slow.json" "$D/mujoco/nablamimic/$checkpoint.jls" \
    "$D/native/nablamimic/$checkpoint.jls" "$C/left_slow.npz" "$C/right_slow.npz" "$C/both_slow.npz"
done
```

[30 轮结果](../benchmark_results/mimic/native/extended.json)中，两套训练各预热 48 条转移，随后采集 480 条，均未丢弃。每一轮最后一次回归的损失都低于第一次，但整段动作得分下降。双臂验证得分在原生训练中从 0.73485 降至 0.61101，在 MuJoCo 训练中从 0.73421 降至 0.62403。两次选优都保留了预热后的第 0 轮。

| 策略 | 原速三段 · MuJoCo 回放 | 原速三段 · Julia 回放 | 慢速三段 · MuJoCo 回放 | 慢速三段 · Julia 回放 |
| --- | ---: | ---: | ---: | ---: |
| Julia 第 30 轮 | 0.62281 | 0.61938 | 0.34222 | 0.34428 |
| Julia 选优第 0 轮 | 0.73844 | 0.73875 | 0.41097 | 0.41128 |
| MuJoCo 第 30 轮 | 0.64199 | 0.64015 | 0.35833 | 0.36059 |
| MuJoCo 选优第 0 轮 | 0.73838 | 0.73878 | 0.41102 | 0.41135 |

要复核表中原速两列，将上面回放命令的三个文件换回 `left.npz`、`right.npz`、`both.npz`，输出另存为 `"$D/$checkpoint-short.json"`。四个策略在两种引擎上都完成了原速左臂和双臂，右臂均在第 79 或 80 步终止。慢速片段的 24 次回放全部在第 80 或 81 步提前终止。这组单种子、小网络、短窗口实验验证了端到端接入与复测能力，尚未实现稳定的长时跟踪。
