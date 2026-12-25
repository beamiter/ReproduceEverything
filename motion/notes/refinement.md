# G1 长动作跟踪与闭环微调

[上一轮实验](multiclip.md)里，学生策略对教师的关节目标拟合得很接近，却在右臂动作第 80 步摔倒。这里把三种干预分开测量。重置课程改变训练起点，DAgger 改变教师标注的状态分布，交叉熵方法（CEM）直接用整段仿真回报微调策略。另有一个独立的 XSoma 速度控制实验。

本页的历史数据均来自 MuJoCo，未使用 G1 站立控制器。后续新增的[站立控制实验](balance.md)单独比较参考动作、网络残差和控制器的贡献。下文保留原来的复现命令，并给出一条可选的纯 Julia 微调路径。

## 复现实验

以下命令从 `motion/` 执行。按[环境与 G1 资产说明](multiclip.md#用-29-关节-g1-复现)安装 Julia 项目依赖并设置 `PYTHON`、`MUJOCO_LIBRARY`、`G1_XML`。本次使用 Julia 1.12.6、MuJoCo 3.3.7、NumPy 1.26.4、mjlab 1.6.2 的 29 关节 G1。只从可信来源加载 Julia 序列化文件。所有策略仅用于 CPU 仿真。

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
mkdir -p runs
OUT=$(mktemp -d runs/refine.XXXXXXXX)
C="$OUT/clips"
export JULIA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
"$PYTHON" scripts/mimic_references.py --long-tests "$G1_XML" "$C"
for method in instanttrack blinkmimic xmimic nablamimic; do
    julia -O0 --startup-file=no --project=. scripts/mimic.jl --smoke \
        --balance-clips --select-every 2 --validation "$C/both.npz" \
        "$method" "$G1_XML" 60 3 "$OUT/$method" "$C/left.npz" "$C/right.npz"
done
export JULIA_NUM_THREADS=1
julia -O0 --startup-file=no --project=. scripts/mimic_distill.jl \
    --dagger-rounds 3 --dagger-epochs 5 "$G1_XML" 60 20 "$OUT/dagger" \
    "$OUT/instanttrack/policy.jls" "$C/left.npz" \
    "$OUT/xmimic/policy.jls" "$C/right.npz"
```

[动作生成器](../scripts/mimic_references.py)以 60 Hz 生成 6 个片段。每个片段的第一帧用于重置。45 步左臂和 105 步右臂用于训练。75 步双臂用于跟踪器选优，本次蒸馏与微调都从末轮策略出发。三个新片段沿用同样的肩肘动作曲线，把周期分别延长到 120、150 和 180 步，相应降低参考关节速度。这些测试衡量同类合成动作在不同持续时间下的表现。它们没有覆盖真实动捕、地形变化或外力扰动。

### 可选的纯 Julia 微调

先按[站立抬臂示例](mimic.md#用-julia-训练-g1-站立抬臂)生成六段参考并训练 ∇Mimic，在同一终端沿用 `G1_XML` 和 `ARM`。以下命令从末轮策略出发，搜索时只回放两个训练片段，结束后再评测三个慢速片段。双臂短片已用于验证选优。

```sh
julia -O0 --startup-file=no --project=. scripts/mimic_refine.jl \
    --engine native --seed 215 \
    --test "$ARM/clips/left_slow.npz" --test "$ARM/clips/right_slow.npz" \
    --test "$ARM/clips/both_slow.npz" \
    "$G1_XML" 60 8 "$ARM/refined" "$ARM/nablamimic/policy.jls" \
    "$ARM/clips/left.npz" "$ARM/clips/right.npz"
```

[`mimic_refine.jl`](../scripts/mimic_refine.jl) 默认使用 MuJoCo。`--engine native` 让 Julia 直接读取 G1 XML 和 [NPZ 动作](mimic.md#npz-参考动作)，并用同一后端完成搜索、测试和保存后的复核。片段须与模型的关节和控制频率匹配。无关节名且已按模型顺序排列的文件可加 `--model-order`。训练和测试应使用不同动作。即使文件散列不同，解码后完全相同的片段也会被拒绝。

训练时的 `--g1-balance` 由 `mimic.jl` 处理。微调时直接沿用输入检查点中的控制器，CEM 只搜索网络末层偏置。原生微调报告用 `engine` 和 `balance` 记录仿真后端和控制器状态。多种子核验须使用相同的后端、控制器和起始策略。`mimic_distill.jl` 从文件执行蒸馏与 DAgger 时仍需 MuJoCo 和 NumPy。

## 用整段仿真回报优化输出偏置

下面回到历史实验，沿用复现命令中的 `OUT` 和 `C`，以离线学生作为起点。用 DAgger 的输出做同样的实验时，将输入换成 `$OUT/dagger/policy.jls` 并另选输出目录。四个跟踪器的 `policy.jls` 也可以直接使用。

```sh
for seed in 215 216 217; do
    julia -O0 --startup-file=no --project=. scripts/mimic_refine.jl --seed "$seed" \
        --test "$C/both.npz" --test "$C/left_slow.npz" \
        --test "$C/right_slow.npz" --test "$C/both_slow.npz" \
        "$G1_XML" 60 8 "$OUT/student-$seed" "$OUT/dagger/offline.jls" \
        "$C/left.npz" "$C/right.npz"
done
python3 scripts/verify_refinements.py "$OUT/dagger/offline.jls" \
    "$OUT/student-215" "$OUT/student-216" "$OUT/student-217" > "$OUT/student.json"
```

[微调器](../src/mimic/cem.jl)仅修改解码器末层的 29 个偏置。给定以弧度表示的偏移量 δ，候选偏置等于原偏置加上 δ 除以各关节的动作尺度。策略原有的动作裁剪仍然生效。不同输入下网络的反馈路径仍由原权重计算，偏移量在整段回放中保持不变。

1. 从零均值、每轴标准差 0.025 rad 的对角高斯分布出发。每代采 16 组偏移量，每个分量限制在 ±0.08 rad。所有偏移量都相对同一份初始策略。
2. 在两个训练片段各从第一帧独立回放。沿用[原来的排序规则](../src/mimic/selection.jl)，先看完整成功的片段数，再比较等权平均回报、最低回报和平均完成比例。提前终止仍按整段请求步数归一化。
3. 用排名前 4 的样本更新均值。各轴方差取旧方差和入选样本总体方差的平均值，标准差下限为初始值的十分之一。再回放一次新均值。
4. 保留初始策略和历代已评测策略中排名最高的一份，并列时保留较早的策略。每次 8 代搜索共评测 137 组参数，两个训练片段共 274 次回放。测试集只在搜索结束后评分。

[命令行入口](../scripts/mimic_refine.jl)保存策略并重新加载，核对每段回放结果。[多种子核验器](../scripts/verify_refinements.py)只读取 JSON 和文件散列，检查策略、种子、训练进展、回放统计和各组的起始条件。它允许测试成绩下降。更改种群大小等参数可以直接调用 Julia 接口。

```julia
using MotionControl, Random
fit = Mimic.cem_refine!(env, policy, training_library; generations=8,
    population=16, elites=4, sigma=0.025, limit=0.08, rng=MersenneTwister(215))
@show fit.before.mean_return fit.after.mean_return fit.offset
held_out = Mimic.evaluate_library!(env, fit.policy, test_library)
```

### 三次搜索的结果

三次搜索共用同一个离线学生，只改变 CEM 随机种子。表中为实际步数，括号表示发生了摔倒。原策略的四个长动作都在第 80 步摔倒。

| 动作 | 请求步数 | 微调前 | 种子 215 | 种子 216 | 种子 217 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 左臂，训练 | 45 | 45 | 45 | 45 | 45 |
| 右臂，训练 | 105 | (80) | 105 | 105 | 105 |
| 双臂 | 75 | 75 | 75 | 75 | 75 |
| 慢速左臂 | 120 | (80) | 120 | 120 | 120 |
| 慢速右臂 | 150 | (80) | 150 | (125) | (147) |
| 慢速双臂 | 180 | (80) | (137) | (120) | (131) |

[逐片段结果和检查点散列](../benchmark_results/mimic/refinement/student.json)显示，右臂训练回报从 0.570760 提升至 0.88899–0.94092。短左臂回报从 0.912026 降至 0.90806–0.91056。三条慢速动作共九次测试，其中四次完成。每个种子仅代表一次偏置搜索，三次搜索共用相同的基础网络。

### 从其他策略出发

[其他五组搜索](../benchmark_results/mimic/refinement/controllers.json)也使用种子 215，各自从四种均衡重置跟踪器的末轮策略或 DAgger 学生出发。训练片段、测试片段和搜索预算相同。下表括号内的步数表示发生了摔倒。每组都完成了短左臂 45 步和双臂 75 步。

| 初始策略 | 右臂训练，微调前 | 右臂训练，微调后 | 慢速左臂 120 步 | 慢速右臂 150 步 | 慢速双臂 180 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| InstantTrack | (79) | 105 | 120 | (150) | (133) |
| BlinkMimic | (80) | 105 | 120 | (146) | (158) |
| XMimic | (80) | 105 | 120 | 150 | (133) |
| ∇Mimic | (80) | 105 | 120 | (131) | (122) |
| DAgger 学生 | (80) | 105 | 120 | 150 | (133) |

InstantTrack 在慢速右臂动作最后一步触发摔倒判定。判断成功要检查 `failed` 字段，单独比较步数会多算一次成功。各策略只有一个共同的搜索种子，无法据此判断哪种跟踪算法更好。

另对全部八组搜索做逐步复核。每组分别在六个动作上回放原策略和微调后的策略，共 96 次回放、8,497 个控制步。独立重建参考窗口、关节目标和终止判断后，步数与终止标志全部一致，以 Float64 累积的归一化回报与原报告相差最多 3.89 × 10⁻⁷。每组恢复末层偏置后，序列化策略与起始策略逐字节相同。

## 在学生访问的状态上做 DAgger

[DAgger](../src/mimic/dagger.jl)从离线蒸馏出的策略开始。每轮由学生独立控制模拟器，各片段的教师用自己的参考窗口和归一化参数标注动作前的实测状态。学生提前摔倒时，最后一个动作前的有效观测仍有标签。模拟器丢弃不稳定步时，标签数可以比有效步数多一。教师的参考窗口仍取自原片段，避免把摔倒前的最后一帧误当成参考动作的终点。

每轮合并原始样本和历轮标签，继续使用同一份 Adam 状态。每条动作的总权重相同，网络的输入归一化统计保持冻结。可直接调用 `Mimic.dagger_policy(env, student, library, teachers; rounds=3, epochs=5)`。命令行省略 `--dagger-rounds` 时，仅执行原先的离线训练。

[训练记录](../benchmark_results/mimic/refinement/dagger.json)中，离线训练 20 轮，随后 3 轮 DAgger 分别增加 125、124 和 125 个标签。两个片段的总样本数从 150 增至 524。[独立逐步回放](../benchmark_results/mimic/refinement/dagger-replay.json)使用相同的教师和评分方式。

| 评估项 | 离线学生 | DAgger 学生 |
| --- | ---: | ---: |
| 原始参考状态关节目标 RMSE（rad） | 0.000398 | 0.000728 |
| 首轮访问的同一批状态 RMSE（rad） | 0.005649 | 0.001617 |
| 左臂回报，均完成 45 步 | 0.912026 | 0.912795 |
| 右臂回报，均在第 80 步失败 | 0.570760 | 0.571568 |
| 双臂回报，均完成 75 步 | 0.731967 | 0.735671 |

首轮的 125 个状态参与了聚合训练，其误差降幅 71.4% 反映了对这批样本的拟合。最终学生重新执行时，在自己访问的状态上测得误差 0.001775 rad。原始参考状态误差增大，右臂的摔倒时间也未推迟。

## 按困难程度分配训练起点

```sh
for method in instanttrack blinkmimic xmimic nablamimic; do
    nthreads=1
    if [ "$method" = xmimic ]; then nthreads=4; fi
    JULIA_NUM_THREADS="$nthreads" julia -O0 --startup-file=no --project=. scripts/mimic.jl \
        --smoke --adapt-every 1 --uniform-share 0.2 --select-every 2 \
        --validation "$C/both.npz" "$method" "$G1_XML" 60 3 \
        "$OUT/adaptive/$method" "$C/left.npz" "$C/right.npz"
done
```

`--adapt-every N` 自动启用分片段采样。预热后和每 N 轮训练后，在还有后续训练时调用 [`Mimic.refresh_curriculum!`](../src/mimic/curriculum.jl)。单独的模拟器只回放训练库。验证集仍然只用于检查点选择。已在运行的采集流保持当前状态，新的概率从下次重置生效。

若整段归一化回报为 R，难度为 `1 − clamp(R, 0, 1) + I(失败)`。即使最后一步才摔倒，也计一次失败。K 个片段各保留 α/K 的重置概率，剩余概率按难度比例分配。默认 α 为 0.2，全部难度为零时均匀抽取。选中片段后，继续使用[片段内分箱](../src/mimic/sampling.jl)。只给 `--balance-clips` 时保留原先的均匀片段选择。

预热后的左右臂回报分别为 0.91262 和 0.56831。右臂发生摔倒，其目标重置概率从 50% 调至 85.40%。三轮训练中每种方法都只触发了一次重置，四次都抽到右臂。这么少的重置无法检验长期采样频率。下表使用末轮策略在双臂验证动作上的回报，最后一列采用自适应模式下的右臂训练动作。

| 方法 | 均衡重置 | 自适应重置 | 右臂步数 |
| --- | ---: | ---: | ---: |
| InstantTrack | 0.734941 | 0.732865 | 79/105 |
| BlinkMimic | 0.736266 | 0.730555 | 79/105 |
| XMimic | 0.737182 | 0.737244 | 80/105 |
| ∇Mimic | 0.716538 | 0.711432 | 79/105 |

[课程与选优记录](../benchmark_results/mimic/refinement/curricula.json)与[均衡重置基线](../benchmark_results/mimic/multiclip/summary.json)使用同一对训练动作。只有 XMimic 的末轮验证回报略有提高。改变起点分布本身未解决长动作上的提前终止。另将 XMimic 用 1 个 Julia 线程重新训练，同 4 线程运行相比，除线程数外报告字段一致，末轮策略和选优策略分别逐字节一致。

## XSoma 渐进速度指令

```sh
for n in 3 20; do
    julia -O0 --startup-file=no --project=. scripts/xsoma.jl --smoke \
        --command-profile "$G1_XML" "$n" "$OUT/baseline-$n"
    julia -O0 --startup-file=no --project=. scripts/xsoma.jl --smoke \
        --command-profile --curriculum "$G1_XML" "$n" "$OUT/progressive-$n"
done
```

[指令课程](../src/xsoma/commands.jl)默认关闭。启用后，新指令的每个分量在当前上下限之间均匀采样。前向和侧向速度以 m/s 计，偏航角速度以 rad/s 计。上限从 0.2 线性升到 1，负下限同步变化。每次有 20% 概率切换到站立。计时包括预热，重置时继续累积。通常用 5,000 个控制步升至全速，每 32 步重采样。快速测试把这两个数缩短至 24 和 8。

[采集和想象训练](../src/xsoma/training.jl)按相同的回合内步数安排切换。更换指令时保留模拟器状态、上一步动作、步频和连续推进的相位。半批想象起点重抽速度，每个窗口的采样上限固定在采集结束时的值。每次更新前生成完整指令序列。提前终止后的想象回报权重为零，预排的切换次数可能多于实际执行次数。

三轮实验共采集 56 次转移，其中 12 次是站立，回合中重抽了 6 次指令。6 次策略更新共预排 139 次切换。训练前后的连续评估均沿用[五段指令和摔倒判据](multiclip.md#xsoma-在同一回合内换速和转弯)。

| 训练轮次 | 指令采样 | 执行步数 | 平面速度误差 (m/s) | 偏航角速度误差 (rad/s) |
| --- | --- | ---: | ---: | ---: |
| 3 | 默认 | 70/500 | 0.42974 | 0.01557 |
| 3 | 渐进 | 70/500 | 0.43218 | 0.01894 |
| 20 | 默认 | 71/500 | 0.44500 | 0.04883 |
| 20 | 渐进 | 71/500 | 0.44953 | 0.04926 |

四组都在前进阶段摔倒，没有进入转弯阶段。误差只统计到终止步，偏航角速度的目标始终为零。每组各用种子 42，20 轮实验的前 3 轮和对应的短实验相同。渐进指令在这两个训练时长下都没有延长存活时间。完整的 500 步转向、侧移和停步仍待验证。

## 核对训练记录

前面的命令完成后，可以把四个自适应跟踪器和三轮渐进指令实验放到同一目录下，用[核验脚本](../scripts/verify_mimic_runs.py)检查训练集采样概率、实际重置次数、检查点排名、指令范围和切换次数。下面的软链接使用绝对路径，以便从核验目录访问同一个实验。

```sh
ln -s "$PWD/$OUT/progressive-3" "$OUT/adaptive/xsoma"
python3 scripts/verify_mimic_runs.py "$OUT/adaptive" "$G1_XML" "$C/left.npz" \
    --extra-motion "$C/right.npz" --extra-motion "$C/both.npz" > "$OUT/training.json"
```

无需机器人文件的回归测试涵盖[自适应采样](../test/mimic/adaptive.jl)、[DAgger](../test/mimic/dagger.jl)、[偏置搜索](../test/mimic/cem.jl)、[指令课程](../test/mimic/xsoma_curriculum.jl)和[报告核验](../test/mimic/test_verification.py)。

```sh
JULIA_NUM_THREADS=4 julia -O0 --startup-file=no --project=. ../scripts/test_entry.jl test/runtests.jl
python3 test/mimic/test_verification.py
```
