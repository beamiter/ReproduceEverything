# NablaMimic 训练 60 轮后，部署哪份权重

延续[第 30 轮稳定性实验](stability.md)，用相同的 Julia 原生离散伴随和 MuJoCo 中心差分各训练 3 个种子。每次连续更新 60 轮，同时保存在线权重和衰减系数为 0.95 的指数移动平均权重。两者共享采集数据、网络更新、输入统计和 G1 站立反馈。全程没有按验证分数回滚参数。

每 3 轮验证一次。左臂、右臂用于训练，双臂用于验证。另用 7 段未参与训练和选优的动作检查跟踪表现，包括 3 个慢速片段和 4 个 6 秒片段。每个片段的归一化回报按完整请求时长计算，各片段等权。所有数据均来自 60 Hz CPU 仿真、固定骨盆的合成站立抬臂参考和 `--smoke` 小网络。

**在这组任务中，建议保留两份权重，并在部署前加入长动作验证。** 第 60 轮的平均策略完成全部 120 次回放，在线策略完成 116 次。平均策略降低了相邻验证点的分数波动，代价是两套引擎上的双臂末轮验证均值都略低于在线策略。该选项默认关闭。

- 第 30 轮在训练引擎上测试时，平均策略在 6 组实验中的留出动作均值都高于在线策略。原生 Julia 种子 3 的双臂验证也恢复到初始化以上，MuJoCo 种子 3 仍低于初始化约 0.0004。
- 第 60 轮在训练引擎上测试时，6 组中有 5 组的留出动作均值更高。例外是 Julia 种子 1，在线策略为 0.992683，平均策略为 0.992395。两套引擎的留出均值在第 60 轮都比第 30 轮低，平均策略仍有退化。
- [逐轮验证和回放摘要](../benchmark_results/mimic/averaging.json)记录了首末和第 30 轮的权重哈希、分数、衰减系数对照与失败诊断。六次训练的初始权重及第 30 轮在线权重均与上轮实验逐字节相同，前 30 轮的训练历史和验证结果逐项一致。离线重建核对了 360 份平均权重。
- 以上结果仅覆盖固定模型和合成站立抬臂动作。验证任务与留出任务使用相近的动作生成方法，不能据此推断行走、真实机器人或更长训练的效果。

[后续实验](selection.md)将 6 秒重复抬臂纳入验证，并用三条新的 8 至 12 秒轨迹独立测试重新选出的策略。

## 第 30 轮与第 60 轮的原始结果

表中列出各训练引擎上双臂验证的归一化回报。每个种子的两种策略来自同一次训练。第 30 和 60 轮使用对应轮次的权重，选优的 `best.jls` 不参与回放。

| 训练引擎 | 种子 | 初始 | 30 在线 | 30 平均 | 60 在线 | 60 平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Julia | 1 | 0.986961 | 0.990865 | 0.991053 | 0.991250 | 0.991270 |
| Julia | 2 | 0.986737 | 0.989432 | 0.987642 | 0.994677 | 0.993272 |
| Julia | 3 | 0.986839 | 0.986461 | 0.987748 | 0.991542 | 0.989587 |
| Julia | 均值 | 0.986846 | 0.988919 | 0.988814 | 0.992490 | 0.991376 |
| MuJoCo | 1 | 0.986891 | 0.990404 | 0.990926 | 0.991990 | 0.991527 |
| MuJoCo | 2 | 0.986674 | 0.988694 | 0.987630 | 0.991978 | 0.992343 |
| MuJoCo | 3 | 0.986781 | 0.984268 | 0.986379 | 0.990870 | 0.988784 |
| MuJoCo | 均值 | 0.986782 | 0.987789 | 0.988312 | 0.991613 | 0.990885 |

下表只统计未参与训练和选优的 7 段动作，在训练引擎中回放。每个数是 3 个种子各 7 段的算术平均，提前终止的片段同样计入，未执行的步按零回报计算。

| 训练引擎 | 初始 | 30 在线 | 30 平均 | 60 在线 | 60 平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Julia | 0.995497 | 0.994464 | 0.997245 | 0.989154 | 0.993988 |
| MuJoCo | 0.994617 | 0.994419 | 0.996673 | 0.959529 | 0.992569 |

把全部 10 段动作放到两套引擎分别回放，各项完成数的分母为 3 个种子 × 10 段 × 2 套引擎。两套引擎分别读取自己的模拟状态。重载后重复的验证回放不重复计数。

| 训练引擎 | 初始 | 30 在线 | 30 平均 | 60 在线 | 60 平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Julia | 60/60 | 60/60 | 60/60 | 60/60 | 60/60 |
| MuJoCo | 60/60 | 60/60 | 60/60 | 56/60 | 60/60 |

每次验证相隔三轮。取相邻两次双臂分数之差的绝对值，先对 20 个间隔取平均，再对 3 个种子取平均。
Julia 的平均变化幅度从在线策略的 0.000755 变为平均策略的 0.000303。
MuJoCo 的平均变化幅度从在线策略的 0.000833 变为平均策略的 0.000327。
这项指标衡量分数波动，不代表整段动作的完成能力。

## 衰减系数对结果的影响

另用相同在线快照计算不同衰减系数下的部署策略，仅在双臂验证段回放。下表对 3 个种子取平均。主实验固定使用 0.95，未在这组结果中挑选各轮最优系数。

| 训练引擎 | 轮次 | 0（在线） | 0.80 | 0.90 | 0.95 | 0.99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Julia | 30 | 0.988919 | 0.989096 | 0.989112 | 0.988814 | 0.987705 |
| Julia | 60 | 0.992490 | 0.992224 | 0.991871 | 0.991376 | 0.989231 |
| MuJoCo | 30 | 0.987789 | 0.987916 | 0.988234 | 0.988312 | 0.987566 |
| MuJoCo | 60 | 0.991613 | 0.991385 | 0.991316 | 0.990885 | 0.988947 |

## 为什么要测长动作

MuJoCo 种子 2 的在线策略在 75 步双臂验证中的回报从第 30 轮的 0.988694 升到第 60 轮的 0.991978。但在同一台模拟器上，第 60 轮的交替、重复和错峰抬臂分别在第 354、307 和 296 步提前结束，均触发骨盆高度偏差 0.25 米的终止条件。平均策略在三段中均完成了 360 步。该种子末轮 7 段留出动作的平均回报从在线的 0.894393 提高到平均策略的 0.987981。

为检查更换仿真器后的表现，取同一训练产生的权重，分别在两套引擎上回放重复抬臂。下表的倾角是整个动作中骨盆相对竖直方向的最大偏角，包含失败步。末步高度是终止时的骨盆高度，参考值为 0.758 米。

| 轮次与策略 | Julia 步数 | 最大倾角 | 末步高度 | MuJoCo 步数 | 最大倾角 | 末步高度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 在线 | 360 | 0.81° | 0.7563 m | 360 | 0.83° | 0.7556 m |
| 30 平均 | 360 | 0.72° | 0.7562 m | 360 | 0.70° | 0.7559 m |
| 60 在线 | 343 | 53.93° | 0.4965 m | 307 | 67.21° | 0.5058 m |
| 60 平均 | 360 | 2.35° | 0.7559 m | 360 | 3.59° | 0.7544 m |

这个例子来自看到失败后的[逐步诊断](../scripts/nabla_trace.jl)。触发终止的量可以直接测量，不能仅由这些现象推断某个关节或某一次更新导致了失稳。

## 如何使用部署权重平均

[训练入口](../scripts/mimic.jl)新增两个只用于 NablaMimic 的选项，可独立使用。默认都关闭。

| 选项 | 行为 |
| --- | --- |
| `--policy-ema D` | 指数移动平均（EMA）的衰减系数，取值范围为 `0 ≤ D < 1`。0 保持原有权重和报告格式。 |
| `--save-every N` | 每 N 轮在 `snapshots/轮次/` 保存推理权重。只保存早于末轮的正整数倍，末轮仍保存在输出根目录。 |

令第 t 轮四次动作回归结束后的在线参数为 θₜ。第 1 轮直接复制 θ₁，从第 2 轮起按 `平均参数ₜ = D × 平均参数ₜ₋₁ + (1 − D) × θₜ` 更新。只平均编码器和解码器的参数。两份策略都使用本轮最新的输入归一化统计和同一个固定反馈控制器。启用 EMA 后，`policy.jls` 保存当前平均策略，`online.jls` 保存当前在线策略。这些文件只用于推理，不含优化器、回放缓存或随机数状态。

策略采集、仿真求导和目标回归一直使用在线参数。即使另加 `--adapt-every`，NablaMimic 也按在线策略的训练片段回报更新采样概率。记录验证时，`selection.candidates` 是部署策略的候选，`online.candidates` 按相同时间和片段记录在线策略的对照分数。只有前者参与 `best.jls` 选优。关闭选优时，末轮的两份策略仍会保存并重载验证。

从 Julia API 使用时，传入 `Mimic.NablaMimic(; decay=0.95f0)`。在同一次更新后，分别调用 `Mimic.deploy(tracker)` 和 `Mimic.deploy(tracker; online=true)` 获取独立快照。

## 复现实验

使用 Julia 1.12.6、单线程 CPU 和同一份 [G1 XML](nablaengine.md)。在 `motion/` 目录运行 Bash。请仅加载可信的 Julia 序列化文件。

```bash
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
J=(julia -O0 --startup-file=no --project=.)
"${J[@]}" -e 'using Pkg; Pkg.instantiate()'
mkdir -p runs
D=$(mktemp -d "$PWD/runs/nabla60.XXXXXXXX")
C="$D/clips"
"${J[@]}" scripts/nabla_references.jl "$G1_XML" "$C" --long-tests --sustained
CLIPS=("$C"/{left,right,both,left_slow,right_slow,both_slow,stand,alternating,repeated,staggered}.npz)
train_pair() {
    local engine=$1 seed=$2
    local root="$D/$engine/seed$seed"
    "${J[@]}" scripts/mimic.jl --engine "$engine" --g1-balance \
        --smoke --balance-clips --seed "$seed" --policy-ema 0.95 --save-every 1 \
        --select-every 3 --validation "$C/both.npz" \
        nablamimic "$G1_XML" 60 60 "$root/nablamimic" "$C/left.npz" "$C/right.npz"
    "${J[@]}" scripts/nabla_average.jl "$root/nablamimic" 0.95 "$root/rebuilt.jls"
    cmp "$root/rebuilt.jls" "$root/nablamimic/policy.jls"
}
for seed in 1 2 3; do train_pair native "$seed"; done
```

[离线重建工具](../scripts/nabla_average.jl)从第 1 轮开始，按顺序读取每轮的在线权重。启用 EMA 时读取 `online.jls`，否则读取 `policy.jls`。如果指定的系数与训练时启用的 EMA 相同，工具还会逐轮检查已保存的平均参数、控制器和归一化统计。修改系数无需重新训练，但要有 `--save-every 1` 保存的连续权重。可在命令末尾指定停止轮次。

下面在第 30 轮重建平均策略、回放两个策略并检查训练报告。最后一条命令只需 Python 标准库，不会加载 Julia 权重。

```bash
P="$D/native/seed3/nablamimic"
"${J[@]}" scripts/nabla_average.jl "$P" 0.95 "$D/round30.jls" 30
cmp "$D/round30.jls" "$P/snapshots/30/policy.jls"
"${J[@]}" scripts/nabla_drift.jl "$G1_XML" "$D/paired30.json" \
    "$P/snapshots/30/online.jls" "$D/round30.jls" "${CLIPS[@]}"
python3 -B scripts/verify_mimic_runs.py "$D/native/seed3" "$G1_XML" \
    "$C/left.npz" --extra-motion "$C/right.npz" --extra-motion "$C/both.npz" \
    --native-only --g1-balance > "$D/check.json"
```

## 在两套引擎上回放

额外准备 [MuJoCo 3.3.7、Python 和完整 G1 资产](nablaengine.md)，设置 `PYTHON` 与 `MUJOCO_LIBRARY`，在同一终端继续运行。每份权重分别用两套引擎独立模拟，重载后重复回放。检查脚本要求分数和终止步数逐项相同。

```bash
for seed in 1 2 3; do
    train_pair mujoco "$seed"
    for path in initial snapshots/30/online snapshots/30/policy online policy; do
        "${J[@]}" scripts/compare_nabla.jl "$G1_XML" "$D/seed$seed-$path.json" \
            "$D/mujoco/seed$seed/nablamimic/$path.jls" \
            "$D/native/seed$seed/nablamimic/$path.jls" "${CLIPS[@]}"
    done
done
```

如要复查上面的失败案例，在已完成两套训练的终端运行以下命令。JSON 的 `trace` 记录每步关节误差、质心、骨盆运动和回报，`stop` 给出终止原因与时刻。

```bash
for engine in native mujoco; do
    for role in online policy; do
        "${J[@]}" scripts/nabla_trace.jl --engine "$engine" --fps 60 \
            "$G1_XML" "$D/repeated-$engine-$role.json" \
            "$D/mujoco/seed2/nablamimic/$role.jls" "$C/repeated.npz"
    done
done
```
