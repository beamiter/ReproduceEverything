# NablaMimic 第 30 轮策略验收

本实验检查训练 30 轮后直接保存的 `policy.jls`。用 [G1 站立反馈](balance.md)固定平衡控制器，比较两种更新目标。左臂、右臂用于训练，双臂用于每三轮一次的验证，三个慢速片段仅在训练结束后评测。程序分别保存第 0 轮的 `initial.jls`、验证集选出的 `best.jls` 和末轮的 `policy.jls`。以下末轮得分均不使用选优文件。

[后续实验](averaging.md)将同样的三组种子延伸至 60 轮，比较同一时刻的在线策略和指数移动平均策略，并复测下文的四段 6 秒动作。

## 第 30 轮的回放结果

两套引擎共训练了 6 份使用新目标的策略。每份末轮策略在两套引擎上分别回放 6 段，**72 次回放均完成**。换引擎时重新生成观测，不共享仿真状态。旧目标用种子 1 做配对基线。另两个种子用于观察新目标的波动。

| 训练引擎 | 目标与种子 | 双臂验证 0 → 30 | 最佳轮次 | Julia 六段均值 | MuJoCo 六段均值 | 两边各完成 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Julia | 旧目标 1 | 0.986961 → 0.886135 | 0 | 0.830353 | 0.809440 | 4/6 |
| Julia | 有限窗口 1 | 0.986961 → 0.990865 | 18 | 0.990954 | 0.990525 | 6/6 |
| Julia | 有限窗口 2 | 0.986737 → 0.989432 | 27 | 0.987825 | 0.988256 | 6/6 |
| Julia | 有限窗口 3 | 0.986839 → 0.986461 | 12 | 0.988420 | 0.987523 | 6/6 |
| MuJoCo | 旧目标 1 | 0.986891 → 0.848471 | 0 | 0.808849 | 0.783453 | 4/6 |
| MuJoCo | 有限窗口 1 | 0.986891 → 0.990404 | 18 | 0.990817 | 0.990271 | 6/6 |
| MuJoCo | 有限窗口 2 | 0.986674 → 0.988694 | 27 | 0.988111 | 0.988339 | 6/6 |
| MuJoCo | 有限窗口 3 | 0.986781 → 0.984268 | 12 | 0.988944 | 0.988779 | 6/6 |

[逐次验证和回放摘要](../benchmark_results/mimic/stability/training.json)给出了每个检查点的哈希和测量值。每段的分母都包含提前终止后未执行的步，最后一步失败也算失败。六段均值等权，包含训练段与验证段，不能当作独立测试集表现。三个慢速段只改变同一类合成抬臂动作的时长。

- 新目标下三个种子的双臂末轮均值，Julia 从 0.986846 变为 0.988919，MuJoCo 从 0.986782 变为 0.987789。两边的种子 3 都略低于初始化。原生种子 2 的六段均值也比初始化低约 0.0011。训练仍有波动，建议继续保留选优。
- 用同样的 675 个参考状态，按每个检查点自身的归一化统计重算神经残差，乘以逐关节动作比例换算到弧度。原生种子 1 的末轮残差 RMS 从旧目标的 0.05234 降到 0.01237 rad，初始化为 0.00279 rad。固定的重力补偿和姿态反馈没有计入残差。首末策略的编码器、解码器参数均有变化，控制器系数完全相同。
- 原生种子 1 的 30 轮一共 360 个候选回归样本，片尾截断移除了其中 3 个。训练未使用慢速动作、验证分数或末轮回放结果更新参数，也没有在训练中回滚到最佳轮次。

## 退化从哪里来

在上轮原生训练中，将初始网络换成末轮网络，同时保持初始输入归一化统计不变，六段平均回报从 0.988852 降至 0.818537。只换归一化统计则得到 0.988961。完整的末轮策略为 0.830353。这组[交叉替换实验](../benchmark_results/mimic/stability/diagnostics.json)表明，在这次训练中，单独改变输入统计不能复现主要降幅。

为分离末端价值与片尾截断的影响，先在旧代码上只去掉策略目标的末端价值。保留原来的末帧填充、探索噪声、目标步长、价值训练和种子 1。下面是第 30 轮双臂验证回报。

| 训练后端 | 旧目标 | 只去掉末端价值 | 再截断片尾 |
| --- | ---: | ---: | ---: |
| Julia | 0.886135 | 0.990823 | 0.990865 |
| MuJoCo | 0.848471 | 0.990303 | 0.990404 |

在 MuJoCo 的旧训练过程中，第 30 轮的窗口目标值 1.982323 由 0.236131 的实际奖励和 1.746192 的末端项组成。数值占比本身不能证明梯度方向。为此，在第 1 轮和后续每 3 轮，保持模拟器、起点、网络和观测相同，分别计算有无末端项的关节目标梯度。11 次比较中有 8 次余弦相似度为负，中位数为 −0.0978。去掉末端项的对照仍在每轮计算价值网络损失。

另外三组探索性实验也沿用末帧填充，均只用 MuJoCo 和种子 1。在去掉末端价值的基础上，把目标步长改为 0.002 rad，末轮验证得 0.990701。再关掉采集噪声为 0.989625。保留噪声、将回归目标与控制器目标按 2∶1 混合为 0.987033。正式对照保留旧步长与噪声，以便比较目标函数本身。

## 额外回放与边界

[附加评测](../benchmark_results/mimic/stability/additional.json)使用原生 Julia 仿真，检查两种情况。

1. **每段延长至 6 秒**。每段 360 步，分别为静止站立、左右臂交替 4 次、双臂同步重复 3 次、左右臂错峰运动。轨迹沿用合成器的关节幅度和余弦曲线，JSON 中的每组三元组给出手臂、起始步和时长。旧目标种子 1 的末轮只得 0.350356，4 段均失败。新目标三个种子均完成 4 段，均值依次为 0.994634、0.994823、0.993964。种子 1 预采集后的初始策略也能完成全部 4 段，平均回报 0.997925 高于该种子末轮。
2. **关闭站立反馈**。沿用相同的原生训练设置，种子 1 不传 `--g1-balance`，显式传入 `--actor-objective window`。相同初始化下六段平均回报为 0.575018，旧目标第 30 轮降为 0.481828，新目标第 30 轮升至 0.637340，但三者均只完成 2 段。有限窗口可以改善这组回报，单独使用它仍不足以稳定站立。

这些结果来自 CPU 上的小网络和合成动作。测试未覆盖行走、真实运动捕捉、域随机化、硬件或 GPU 大规模训练。

## 复现

使用 Julia 1.12.6，在 `motion/` 目录运行 Bash。将 `G1_XML` 设为 [mjlab 1.6.2 的 G1 XML 路径](nablaengine.md)。安装锁定依赖后，下面的原生训练与验收只需要该 XML。只加载可信的 Julia 序列化文件。

```bash
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
mkdir -p runs
D=$(mktemp -d "$PWD/runs/nabla30.XXXXXXXX")
C="$D/clips"
J=(julia -O0 --startup-file=no --project=.)
"${J[@]}" scripts/nabla_references.jl "$G1_XML" "$C" --long-tests
CLIPS=("$C"/{left,right,both,left_slow,right_slow,both_slow}.npz)
train_g1() {
    local engine=$1 name=$2 seed=$3
    shift 3
    "${J[@]}" scripts/mimic.jl --engine "$engine" --g1-balance \
        --smoke --balance-clips --seed "$seed" --select-every 3 \
        --validation "$C/both.npz" "$@" nablamimic "$G1_XML" 60 30 \
        "$D/$engine/$name/nablamimic" "$C/left.npz" "$C/right.npz"
}
train_g1 native legacy 1 --actor-objective bootstrap
for seed in 1 2 3; do
    train_g1 native "seed$seed" "$seed"
done
"${J[@]}" test/nablaengine/learning.jl "$G1_XML" "$C" "$D/native" "$D/drift"
```

[末轮回放测试](../test/nablaengine/learning.jl)先核对六条输入轨迹，再加载首末两份策略，独立仿真并逐条核对训练和验证日志。每个新策略都须完成 6 段，六段均值至少 0.98，相对各自初始化下降不超过 0.01。种子 1 与旧配置须有相同的初始权重和回放结果，末轮均值须提高超过 0.05。该阈值针对这里的合成动作与小网络。

只想检查一组结果时，可以单独运行[残差诊断](../scripts/nabla_drift.jl)。下例复用前面的变量。

```bash
P="$D/native/seed1/nablamimic"
"${J[@]}" scripts/nabla_drift.jl "$G1_XML" "$D/seed1.json" \
    "$P/initial.jls" "$P/policy.jls" "${CLIPS[@]}"
```

## 训练目标与片段边界

每个批次取 4 个回放起点，展开 3 个控制步。令每一步的仿真奖励为 `rₜ`，软终止值为 `dₜ`，权重从 1 开始，按 `wₜ₊₁ = wₜ γ (1 − dₜ)` 更新，γ 为 0.99。报告按起点取均值。

| [策略目标](../src/mimic/nabla.jl) | `window_return` | 超过当前片段末帧时 |
| --- | --- | --- |
| `bootstrap`，普通残差策略的默认值 | 累计折扣奖励加末端状态的折扣价值估计，价值有上限 | 继续以末帧为目标，保留历史复现方式 |
| `window`，`--g1-balance` 的默认值 | 实际仿真步的累计折扣奖励 | 最后一个目标帧仍计算一次奖励，然后停止该列 |

冻结价值网络参数时，价值对输入状态的导数仍能沿模拟器回传。短窗口只有很少的真实奖励，未训练充分的末端估值可能改变更新方向。`window` 直接从策略目标中移除末端估值。两种模式都用 TD(λ) 更新价值网络。新模式在真正的片尾将续接权重置零，在长动作中间结束窗口时，价值网络自己的训练仍能利用下一状态。

- 每列独立判断剩余步数。已结束的列停止仿真与求导，不参与梯度范数的中位数、动作回归或价值回归。否则当超过半数的列结束时，零梯度会把其余列的裁剪上限也压到零。
- `reward_return` 和 `bootstrap_return` 分别记录真实奖励和末端项，二者相加得到 `window_return`。`samples` 是本轮进入回归的有效步数。这些数值和整段动作的归一化回报使用不同的分母。
- `--target-rms` 控制梯度回归目标相对当前关节目标的 RMS 位移，默认 0.02 rad。`--exploration` 控制采集时归一化动作的高斯噪声标准差，默认 0.1。两组保持相同设置，采用四次 Adam 回归。控制频率 60 Hz，每步 4 个物理子步。验证和末轮回放均关闭探索。
- 可通过 `Mimic.nabla_iteration!(tracker, streams; objective=:window, delta=0.02f0)` 显式选择新目标。原有 `residual_v1`、`g1_balance_v1` 的加载方式和部署计算未变。

## 梯度核验

```bash
"${J[@]}" scripts/check_nabla_window.jl "$G1_XML" > "$D/gradients.json"
```

[三步检查](../scripts/check_nabla_window.jl)对两个腾空起点、一个落地起点和一个滑动起点分别检验两种目标。每次在三个时刻之一对 29 个关节目标加入方向扰动，独立前向回放求中心差分，检查所有接触求解分支是否保持一致。批量为 1 时不会触发跨样本梯度裁剪。这里使用已知系数的仿射价值函数和无网络残差的 G1 反馈，检验的是反向求导实现。[24 个方向导数](../benchmark_results/mimic/stability/gradients.json)全部通过，最大绝对误差 2.50 × 10⁻⁹。加入固定价值项后，12 个扰动方向有 4 个导数改变符号。此项检查与上面的训练网络测量各自独立。

## 可选的交叉检查

用 Python 标准库运行[稳定性核验器](../scripts/verify_nabla_stability.py)，不加载权重。它检查每轮回报分解、有效样本数、梯度回归、验证日程、首末权重哈希和同种子对照，要求每个修复组的双臂末轮回报至少 0.98，种子 1 超过旧组 0.05 以上。核验器读取 `legacy/`、`seed1/`、`seed2/` 及其余 `seedN/` 目录。

```bash
python3 -B scripts/verify_nabla_stability.py "$D/native" > "$D/native.json"
```

若已准备[完整资产、Python 和 MuJoCo 3.3.7](nablaengine.md)，设置 `PYTHON`、`MUJOCO_LIBRARY`，在同一终端执行下列命令。[双引擎回放](../scripts/compare_nabla.jl)在两套仿真器上各自推进状态，重载后重复检查。

```bash
train_g1 mujoco legacy 1 --actor-objective bootstrap
for seed in 1 2 3; do
    train_g1 mujoco "seed$seed" "$seed"
done
python3 -B scripts/verify_nabla_stability.py "$D/mujoco" > "$D/mujoco.json"
for name in legacy seed1 seed2 seed3; do
    for stage in initial policy; do
        "${J[@]}" scripts/compare_nabla.jl "$G1_XML" "$D/$name-$stage.json" \
            "$D/mujoco/$name/nablamimic/$stage.jls" \
            "$D/native/$name/nablamimic/$stage.jls" "${CLIPS[@]}"
    done
done
```
