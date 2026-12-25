# G1 站立抬臂的平衡反馈与对照实验

把原有 NablaMimic 三轮策略的网络和归一化统计固定，只改变关节目标的生成方式。**加入站立控制器后，在 Julia 和 MuJoCo 上都从完成 2 段提高到完成全部 6 段。** 把网络残差置零后，控制器单独运行的平均回报还略高。当前实验支持使用反馈稳定站立，尚未证明神经网络能进一步改善这组动作。

## 复现同一组权重的四种回放

在 `motion/` 目录使用 Julia 1.12.6。将 `G1_XML` 设为 [mjlab 1.6.2 的 G1 XML 路径](nablaengine.md)。装好锁定依赖后，只需要这个 XML 即可生成动作、训练、回放和微调，原生路径不调用 Python 或 MuJoCo。下文各段 Bash 命令在同一个终端执行。

```bash
export JULIA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
mkdir -p runs
OUT=$(mktemp -d "$PWD/runs/standing.XXXXXXXX")
C="$OUT/clips"
J=(julia -O0 --startup-file=no --project=.)
"${J[@]}" scripts/nabla_references.jl "$G1_XML" "$C" --long-tests
CLIPS=("$C"/{left,right,both,left_slow,right_slow,both_slow}.npz)
train_arms() {
    local engine=$1 name=$2 rounds=$3 interval=$4
    shift 4
    "${J[@]}" scripts/mimic.jl --engine "$engine" --smoke --balance-clips \
        --select-every "$interval" --validation "$C/both.npz" "$@" \
        nablamimic "$G1_XML" 60 "$rounds" "$OUT/$name/nablamimic" \
        "$C/left.npz" "$C/right.npz"
}
train_arms native plain3 3 2
P="$OUT/plain3/nablamimic/policy.jls"
"${J[@]}" scripts/nabla_ablation.jl "$G1_XML" "$P" "$OUT/ablation" "${CLIPS[@]}"
for head in plain balanced; do
    "${J[@]}" scripts/nabla_trace.jl "$G1_XML" "$OUT/$head.json" \
        "$OUT/ablation/$head.jls" "$C/right.npz"
done
```

[生成器](../scripts/nabla_references.jl)固定骨盆参考高度 0.758 m，按余弦曲线改变肩、肘角度，提供解析速度。左右臂分别训练 45 和 105 步，双臂的 75 步用于选优，另三个片段把相同轨迹放慢至 120、150、180 步。仿真中的骨盆是浮动的。六个文件共 681 帧，含六个初始帧。在本机将 Julia 和 NumPy 生成的文件分别交叉解码，48,351 个 Float32 状态值逐位相同。

[消融脚本](../scripts/nabla_ablation.jl)从同一个检查点生成 `plain.jls` 和 `balanced.jls`，重新加载两份再核对原生回放。另两组在深拷贝中把解码器末层的权重和偏置清零，保留动作缩放与限幅。每个动作从第一帧独立开始。累计奖励除以 `5 × dt × 请求步数`，提前停止的剩余步计零。各段等权，最后一步触发终止也算失败。

| [四组结果](../benchmark_results/mimic/balance/ablation.json) | Julia 完成数 | Julia 平均回报 | MuJoCo 完成数 | MuJoCo 平均回报 |
| --- | ---: | ---: | ---: | ---: |
| 参考关节角 `reference` | 2/6 | 0.580167 | 2/6 | 0.579704 |
| 参考角加旧策略残差 `plain` | 2/6 | 0.571706 | 2/6 | 0.571607 |
| 参考角加控制器 `controller` | 6/6 | 0.988808 | 6/6 | 0.988812 |
| 控制器加同一残差 `balanced` | 6/6 | 0.986628 | 6/6 | 0.986641 |

只加载可信的 Julia 检查点。已有 `residual_v1` 的 `:nablamimic` 策略可以直接替换上面的 `P`。必须沿用训练时的 XML、关节顺序和 60 Hz 控制频率，旧格式没有记录完整的关节名。也可以在 Julia 中用 `Mimic.with_balance(policy, env.task, env.joint_names)` 复制并启用控制器，加 `enabled=false` 关闭。新头以 `g1_balance_v1` 格式保存。原策略对象保持不变。

已有 XML 时，可直接运行 `julia -O0 --startup-file=no --project=. test/nablaengine/standing.jl "$G1_XML"`。[这项可选集成测试](../test/nablaengine/standing.jl)用零残差策略，从头生成动作并核对控制器增益、回放、终止及扰动恢复，无需现成权重。

## 右臂动作为什么在第 80 步中止

[逐步跟踪](../scripts/nabla_trace.jl)对齐每步动作、步后状态与对应参考帧，并要求总分、步数和失败标志与常规评测完全一致。[原生回放摘要](../benchmark_results/mimic/balance/right_arm.json)显示原策略的骨盆高度从第 79 步的 0.5118 m 降到第 80 步的 0.4863 m。高度误差达到 0.2717 m，越过 0.25 m 的终止阈值。此时倾角 63.57°，对直立参考仍未越过朝上分量误差 0.8 对应的 78.46°。

加入反馈后完成了 105 步，最大高度误差 2.45 mm，最大倾角 0.92°。在共同的前 80 步，29 个关节的整体角度 RMSE 从 0.09863 降至 0.01688 rad。第 80 步质心相对双踝坐标系原点中点的前向偏移从 56.00 cm 降至 4.34 cm。这个中点只提供几何参考，不能解释为足底压力中心。

[质心接口](../src/nablaengine/centroidal.jl) `NablaEngine.centroidal(model,x)` 返回质量、世界系质心位置与速度、雅可比、线动量、绕质心的角动量和动量矩阵。已有 `d = NablaEngine.dynamics(model,x)` 时可用 `NablaEngine.centroidal(d,v)` 复用质量矩阵，额外计算量随广义速度维度线性增长。速度顺序为世界系根线速度、世界系根角速度、关节速度。在默认静止姿态和 31 个随机状态上与 MuJoCo 的子树接口[逐分量对照](../benchmark_results/mimic/balance/centroidal.json)，质心位置最大绝对误差约为 3.06 × 10⁻⁹ m。该检查不涉及接触积分。

## 控制器的来源与适用范围

[G1Balance](../src/mimic/balance.jl)在第一帧目标上加入静态重力补偿、肩部运动引起的负载变化、目标速度前馈及姿态反馈。合计修正量逐关节限制在 ±0.4 rad，之后按任务缩放、叠加网络残差并执行策略限幅。采集、求导窗口、回归和部署共用同一个头。原生梯度由 NablaEngine 的离散伴随计算。

- 假设两脚均分体重，在中立姿态和单臂抬起姿态估算关节力矩，再按比例增益换算为目标角偏移。
- 在双脚固定的矢状面简化模型上，用骨盆、髋、膝、腰的角度和角速度求解离散 LQR。侧向用横滚与横向速度反馈。代价权重、对称性、侧向增益、半步前馈调整及限幅含经验选择。
- [增益复算](../scripts/check_g1_balance.jl)经 314 次 Riccati 迭代得到闭环谱半径 0.94865。该值只适用于线性化模型。固化反馈系数与复算值的最大差为 0.00043，[六项误差检查](../benchmark_results/mimic/balance/design.json)均通过。

```bash
"${J[@]}" scripts/check_g1_balance.jl "$G1_XML" > "$OUT/design.json"
julia --startup-file=no --project=. scripts/nabla_recovery.jl "$G1_XML" "$P" "$OUT/recovery.json"
```

[站立测试](../scripts/nabla_recovery.jl)仅在起始时给世界系根速度，后续目标一直静止。每组含一个零速基线及沿 ±x、±y 的 0.10、0.25、0.50 m/s 三档初速。恢复要求跑完 6 秒，且最后 30 个步后样本的水平速度、倾角和高度误差分别严格小于 0.05 m/s、5°、0.05 m。不要求回到原点，恢复组中最大末态水平漂移为 6.30 cm。

[52 次回放](../benchmark_results/mimic/balance/recovery.json)中，未加反馈的两个引擎各恢复 0/13，加反馈后 Julia 恢复 6/13，MuJoCo 恢复 7/13。两者均通过零速与全部 0.10 m/s 条件，0.25 m/s 仅 Julia 的 −x 和 MuJoCo 的 ±x 通过，0.50 m/s 全部失败。该试验未施加持续外力。

## 带反馈训练和偏置微调

下列结果保留原先的策略目标，显式传入 `--actor-objective bootstrap` 即可复现。当前 `--g1-balance` 默认使用有限窗口回报，完整对照和末轮验收见[30 轮训练稳定性](stability.md)。前文的四组回放固定的是未开反馈训练的网络，训练方式没有改变。

```bash
train_arms native balance3 3 2 --g1-balance --actor-objective bootstrap
train_arms native balance30 30 3 --g1-balance --actor-objective bootstrap
P30="$OUT/balance30/nablamimic/policy.jls"
for seed in 215 216 217; do
    julia --startup-file=no --project=. scripts/mimic_refine.jl \
        --engine native --seed "$seed" "$G1_XML" 60 4 "$OUT/cem-$seed" "$P30" \
        "$C/left.npz" "$C/right.npz" --test "$C/both.npz" \
        --test "$C/left_slow.npz" --test "$C/right_slow.npz" --test "$C/both_slow.npz"
done
```

`--g1-balance` 为 NablaMimic 启用站立控制。`--balance-clips` 只影响采集时不同动作的起点采样。训练脚本默认仍使用 MuJoCo，原生后端需显式指定 `--engine native`。下表采用同一个训练种子 1，使用 `--smoke` 配置、每控制步 4 个物理子步。原生训练用单线程读 Julia 生成的 NPZ、双线程读 NumPy 生成的 NPZ 各跑一次，3 轮和 30 轮的两类检查点均逐字节相同，报告仅线程数字段不同。

| [带反馈训练结果](../benchmark_results/mimic/balance/training.json) | 验证回报 | Julia 六段均值 | MuJoCo 六段均值 | 两边各完成 |
| --- | ---: | ---: | ---: | ---: |
| Julia 第 3 轮 | 0.984542 | 0.986899 | 0.986922 | 6/6 |
| Julia 第 30 轮 | 0.886135 | 0.830353 | 0.809440 | 4/6 |
| Julia 选优，第 0 轮 | 0.986961 | 0.988852 | 0.988844 | 6/6 |
| MuJoCo 第 3 轮 | 0.984375 | 0.986356 | 0.986532 | 6/6 |
| MuJoCo 第 30 轮 | 0.848471 | 0.808849 | 0.783453 | 4/6 |
| MuJoCo 选优，第 0 轮 | 0.986891 | 0.988840 | 0.988836 | 6/6 |

`best.jls` 在这四次带反馈训练中均选中预采集后的第 0 轮，尚未做策略更新。`policy.jls` 保存末轮。不要把选优结果归因于多轮训练。六段均值包含训练和验证片段，三个慢速片段也只改变同一动作的时长。

[原生 CEM 微调](../scripts/mimic_refine.jl)从 Julia 第 30 轮末态出发，固定反馈头和网络权重矩阵，只搜索末层输出偏置。每代 16 个样本、4 个精英，初始标准差 0.025 rad，上限 ±0.08 rad。只有左右臂训练片段参与搜索。[三组结果](../benchmark_results/mimic/balance/refinement.json)在 Julia 上的六段均值依次为 0.944319、0.911531、0.908267，迁移到 MuJoCo 后为 0.944483、0.906178、0.904651。两边均完成 6、5、6 段。第 216 号种子仍在慢速双臂动作上失败。三个种子仅改变微调搜索，未重复训练三次。

## 可选的跨引擎核验

准备[完整 G1 资产与 MuJoCo 3.3.7](nablaengine.md)，设置 `PYTHON` 与 `MUJOCO_LIBRARY`。沿用上面的变量，保持 `G1_XML` 指向同一版本模型。核验时两个仿真器各自推进状态，独立计算策略输入。

```bash
"${J[@]}" scripts/check_nabla_centroidal.jl "$G1_XML" > "$OUT/centroidal.json"
"${J[@]}" scripts/nabla_ablation.jl --mujoco "$G1_XML" "$P" "$OUT/paired" "${CLIPS[@]}"
julia --startup-file=no --project=. scripts/nabla_recovery.jl --mujoco \
    "$G1_XML" "$P" "$OUT/recovery-paired.json"
train_arms mujoco mujoco3 3 2 --g1-balance --actor-objective bootstrap
train_arms mujoco mujoco30 30 3 --g1-balance --actor-objective bootstrap
for pair in 3-policy 30-policy 30-best; do
    n=${pair%-*}
    kind=${pair#*-}
    "${J[@]}" scripts/compare_nabla.jl "$G1_XML" "$OUT/$pair.json" \
        "$OUT/mujoco$n/nablamimic/$kind.jls" "$OUT/balance$n/nablamimic/$kind.jls" "${CLIPS[@]}"
done
```

这些是 CPU 上合成站立动作的数值实验。先前的[原生引擎验证](nablaengine.md)说明了点接触、关节限位和梯度的近似范围。尚未验证行走、复杂地形、硬件部署或大规模 GPU 训练。
