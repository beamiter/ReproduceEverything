# 用 Julia 从零训练双臂交接

这项实验有两个目标。其一是在 CPU 上从随机初始化开始，训练一个能完成 TransferCube 的小模型。其二是打通原尺寸 ACT 从图像到动作的全网络反向传播，核对梯度并验证断点续训。**下文的交接成功率来自第一个模型。**

## 先运行一次

在 Linux x86_64、Julia 1.12.6、MuJoCo 3.3.7 和 Mesa EGL 下验证。命令均在 `act/` 执行。编译相机接口需要 C 编译器和 EGL，Debian 可安装 `build-essential libegl1 libegl-mesa0 libgl1-mesa-dri`。

```sh
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/setup.jl --physics-only
julia --project=. -O1 -e 'using BimanualACT; World() do env
    @show rollout(env,load_handoff(),1001).summary
end'
```

`--physics-only` 只准备仿真资源和场景。仓库里的 [policy.zip](results/handoff/policy.zip) 是本次训练导出的推理权重，包含网络结构、Float32 参数与归一化统计。推理无需 Python、公开 ACT 权重或任何演示。若已使用配套的 Linux 仿真包，可跳过 `setup.jl`。

```julia
using BimanualACT
p = load_handoff()
World() do env
    reset!(env, 1001)
    rgb = camera(env)                 # 3 × 640 × 480
    targets = plan(p, rgb)            # 14 × 300
    for action in eachcol(targets)
        step!(env, action)
    end
    @show left_holds(env)
end
```

## 从空目录开始训练

训练脚本不依赖 `assets/`、`results/` 或 Python。重新训练并评测时，用新目录保存输出，避免覆盖自己已有的检查点。后四条命令需要前面安装的仿真资源，生成网页时还需要仓库保存的基线轨迹和场景网格。

```sh
julia --project=. -O1 scripts/train.jl runs/handoff
julia --project=. -O1 scripts/evaluate_handoff.jl runs/handoff 1000 100
julia --project=. -O1 scripts/verify_handoff.jl runs/handoff
julia --project=. -O1 scripts/ablate.jl runs/handoff
julia --project=. -O1 scripts/handoff_report.jl runs/handoff
```

评测的后两个参数依次是起始种子和回合数。评测先检查权重摘要，每个初态执行全部 300 步，再写入 `evaluation.json` 和 `trajectories.zip`。打开 `runs/handoff/Handoff.html` 可查看训练曲线、逐步接触奖励与方块高度，旋转两台相机并筛选交接结果。与 LeRobot 对照的网页仅支持有基线记录的种子 1000–1099。直接从仓库数据生成网页可用 `julia --project=. scripts/handoff_report.jl`，输出为 `runs/Handoff.html`。

若需分段训练，先指定总轮数和暂停轮数，再以相同总轮数恢复。检查点包含网络、Adam 一二阶矩、随机数状态、训练设置和演示摘要。恢复后训练使用原学习率日程。请只加载可信来源的 Julia `.jls` 检查点。

```sh
julia --project=. -O1 scripts/train.jl runs/continued 120 40
julia --project=. -O1 scripts/train.jl runs/continued 120 --resume
```

本次在空目录复制 `Project.toml`、`Manifest-v1.12.toml`、`src/` 和 `scripts/train.jl`，完成第 40 轮后重新加载检查点，在相同 Julia 版本、CPU 和单线程 BLAS 上运行至第 120 轮。权重包与训练记录都和连续运行逐字节相同。其他硬件、编译选项和 BLAS 配置可能引入浮点差异。

### 动作如何学出来

1. [解析示范](src/expert.jl)在标准出生区域内取 14 × 14 个位置。逆运动学生成右臂靠近、下探、抓取、抬升和递交的目标。右手侧向夹持，左手上下夹持。左手在交接中心偏左 25 毫米处接收，先闭合，右手再于第 276–280 步松开。平滑插值得到每条 6 秒、50 Hz 的关节目标序列。训练集为 196 条合成示范，另用 64 个随机位置验证。
2. [紧凑 ACT](src/learner.jl)从随机参数开始。输入为归一化桌面坐标、乘积与两项二阶特征。训练时坐标来自示范，部署时由[确定性视觉定位器](src/localize.jl)根据重置时刻的单张顶视 RGB、已知标定和红色方块边缘测得。推理函数不接收种子、仿真状态或后续图像，也不调用逆运动学。定位器在种子 3000–3199 的平均平面误差为 0.238 毫米，最大 0.404 毫米。
3. 每个时间步、每条控制通道的均值和标准差仅由训练集计算。网络宽度 32，使用两个注意力头、四维潜变量和十个解码位置，每个位置预测连续 30 步。训练使用 MSE + 0.001 × KL，支持填充掩码，潜变量输入幅度逐步退火至零。训练种子为 7，批量为 32，120 轮共 840 次 Adam 更新。
4. 以固定零潜变量重新计算训练集的解码器隐藏特征，用岭回归拟合动作残差，正则系数为 `1e-5`。读出层使用拼接后的十个隐藏向量及截距，未启用从输入到动作的线性跳接。含读出层共 1,406,792 个参数。校准点在 [training.json](results/handoff/training.json) 中标为 121，用于放在曲线末端，实际优化仍为 120 轮。

验证集上，按原始关节角和夹爪开度混合计算的平均绝对误差从 `0.035473` 降至 `0.002149`，拟合读出层后为 `0.00001505`。这里给模型输入准确的示范坐标。下面的实际交接成绩包含相机定位误差。

## 如何判断交接成功

- **官方达标**沿用 gym-aloha 的奖励。左手指定夹指接触方块且方块不在桌面，即可得 4 分。右手此时仍可能接触方块。
- **末段独持**要求执行至第 300 步，最后连续至少 10 步内左手两个夹指都接触方块，右手两个夹指及桌面均未接触，且方块中心高于 10 厘米。这个附加指标不参与奖励或训练。

在[同一批 100 个初态](results/handoff/evaluation.json)中，紧凑模型全部在第 271 步达到 4 分，最后 23 步均满足独持条件。末帧方块中心高约 23.4 厘米。相同初态下，LeRobot 和原 ACT 公开模型分别有 55 和 52 次达标，两者在首次达标时停止。三个模型的训练数据、观测处理与规划频率不同，差值不能单独归因于某种网络结构。

### 训练的贡献

在另外 32 个初态上逐一比较四种策略。每个初态重置四次，程序检查初始关节和方块位姿完全相同。各策略共用相同的动作归一化统计，均执行 300 步。[逐回合消融记录](results/handoff/ablation.json)使用种子 4000–4031。

| 策略 | 官方达标 | 末段独持 |
| --- | ---: | ---: |
| 只执行训练集的平均动作 | 4/32 | 1/32 |
| 随机初始化 | 0/32 | 0/32 |
| Adam 训练 120 轮 | 32/32 | 27/32 |
| 再拟合解码器读出层 | 32/32 | 32/32 |

仅看是否达到过 4 分，会漏掉 5 次末段失稳。校准前种子 4000、4004、4013 的末帧未满足独持条件，4025 和 4029 分别仅在最后 6 步和 8 步连续独持。校准后这 5 次均通过持续 10 步的检查。

### 冻结随机特征，只拟合读出层

如果跳过 Adam，单靠残差读出层能学会交接吗？在种子 12000–12019 的 20 个新初态上，随机初始化的网络独持 **0/20**。固定这些随机参数，用同一批 196 条合成示范拟合读出层后，独持 **20/20**。这里的“零轮”指 Adam 更新次数为零。模型仍使用了示范、动作归一化统计、五维位置特征和一次有监督的岭回归拟合。

残差读出层包含 4,200 × 321 = 1,348,200 个系数，占整个模型 1,406,792 个参数的 95.8%。这一对照说明在本批标准初态上，固定随机特征配合大容量读出层也能完成交接。不能据此推断不同场景或扰动下两种方法同样可靠。

[缩小训练网格](DEMO_COVERAGE.md)后可观察示范覆盖的影响。该对照按整批训练固定更新次数，不能把它的第 120 次更新等同于下文 120 轮小批量训练的终点。

在 `act/` 下指定新目录，第一条命令只需要 Julia 和项目依赖。评测与复放需要前文的 MuJoCo 和 EGL 环境。

```sh
julia --project=. -O1 scripts/train.jl runs/readout-only 0
julia --project=. -O1 scripts/evaluate_handoff.jl runs/readout-only 12000 20
julia --project=. -O1 scripts/verify_handoff.jl runs/readout-only
```

此模式输出 `policy.zip` 和 `training.json`，不写优化器检查点，不支持暂停或 `--resume`。记录中的第 0 点为随机网络，第 1 点为读出层拟合结果，`adam` 为空。

### 逐个检查点对照

[学习曲线脚本](scripts/learning_curve.jl)从随机初始化出发，沿同一条 120 轮学习率日程分段训练。在第 0、1、10、40、120 轮分别复制模型，固定潜变量为零，在副本上用系数 `1e-5` 拟合残差读出层。每个阶段沿用相同的 196 条训练示范和 64 个独立验证位置。验证 MAE 使用准确坐标，实际交接使用重置时的 RGB 图像。

[本次实测摘要](results/handoff/learning_curve.json)覆盖 5 个阶段 × 2 种读出方式 × 20 个相同初态。每格从左到右依次为拟合前和拟合后。每次完整执行 300 步。

| Adam 轮次 | 更新次数 | 验证动作 MAE | 官方达标 | 末段独持 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.035473 → 0.00002654 | 0 → 20 | 0 → 20 |
| 1 | 7 | 0.030309 → 0.00001326 | 0 → 20 | 0 → 20 |
| 10 | 70 | 0.016584 → 0.00001544 | 1 → 20 | 1 → 20 |
| 40 | 280 | 0.002273 → 0.00001635 | 20 → 20 | 19 → 20 |
| 120 | 840 | 0.002149 → 0.00001505 | 20 → 20 | 17 → 20 |

拟合前，从第 40 轮到第 120 轮，验证误差下降，独持却从 19 次降到 17 次。第 40 轮未能独持的种子 12009 后来通过了，种子 12002、12006、12014 则变为未通过，末尾分别只连续独持 2、2、4 步。拟合后，五个阶段全部达到第 271 步首次得 4 分、末尾连续独持 23 步。这个小样本在拟合后已无法区分各阶段的成功率。它没有检验改动相机、扰动物体或减少示范时，随机特征能否保持同样表现。

```sh
# 只跑小样本训练与断点回归，无需仿真
julia --project=. -O0 test/learning_curve.jl

# 使用未占用的输出目录。后三个参数依次是正轮次列表、起始种子、回合数
julia --project=. -O1 scripts/learning_curve.jl runs/curve 1,10,40,120 12000 20
julia --project=. -O1 scripts/learning_curve.jl --replay runs/curve
```

最大轮次决定学习率日程。脚本自动补入第 0 轮。`train/` 保存完整训练的推理权重、训练记录和末次 Adam 检查点，`random-readout.zip` 保存零轮读出模型。`curve.json` 的 `gained` 和 `lost` 分别表示同一轮次中拟合后新增和失去的通过数。每个 `epoch-*/raw/` 和 `epoch-*/readout/` 各有逐回合记录与动作轨迹。`--replay` 复放这些动作，逐步核对单精度位姿和奖励，并复核首次达标、末尾独持和配对统计。它不加载训练检查点，也不重算验证 MAE。

用[报告脚本](scripts/curve_report.jl)读取上述目录并生成单文件网页。生成后可离线打开 `runs/curve/Curve.html`。选第 120 轮、初态 12002，拟合前第 269 步先达到 4 分，但末段只独持 2 步。拟合后第 271 步达到 4 分，末段独持 23 步。拖动高度图下方的滑块看每步奖励，切换判据后可导出全部配对或当前初态的两条轨迹。

```sh
julia --project=. -O1 scripts/curve_report.jl runs/curve
```

导出时会校验重置位姿、初始奖励、首次达标、末段独持帧的高度和奖励、汇总计数和训练步数。姿态记录无法单独证明双指接触，需用前面的 `--replay` 核实。逐步 CSV 第 0 行是初始帧，奖励留空，后续步号从 1 开始。

### 追加 100 对初态

看到上述 20 对结果后，再用初态 13000–13099 评测两个已经拟合读出层的模型。两者均在 100 个回合的第 271 步首次达到 4 分，末尾全部连续独持 23 步。[逐初态明细](results/handoff/readout_pairs.csv)中 `random` 表示固定随机特征，`adam` 表示经过 120 轮更新。尽管通过率相同，平均累计奖励分别为 384.75 和 384.34，逐对末帧高度最大绝对差为 0.3352 毫米。两者使用相同分布的一批新初态，未做多组独立训练。

要复核首次达标、累计奖励与末段独持，完成前述零轮训练和学习曲线实验后在新目录里运行以下命令，保留既有评测文件。

```sh
work=$(mktemp -d)
for model in readout-only curve/train
do
    mkdir -p "$work/$model"
    cp "runs/$model/policy.zip" "runs/$model/training.json" "$work/$model/"
    julia --project=. -O1 scripts/evaluate_handoff.jl "$work/$model" 13000 100
done
```

### 扩大评测范围

用 120 轮且拟合过读出层的权重追加种子 10000–10499，在相同的重置分布下独立运行 500 个回合，再用 Python 核对 150,000 步。官方达标 **500/500**，末段独持 **500/500**。[核验汇总](results/handoff/generalization.json)包含种子范围、未通过的初态以及结果文件摘要。下面的命令可以重建这组轨迹，避免改写前面 100 个回合的文件。

```sh
mkdir -p runs/generalization
cp results/handoff/policy.zip results/handoff/training.json runs/generalization/
julia --project=. -O1 scripts/evaluate_handoff.jl runs/generalization 10000 500
python validation/check_handoff.py runs/generalization
```


模型依赖固定相机标定、已知方块尺寸、颜色和重置姿态。它不会根据接触反馈重新抓取。上述结果只衡量默认场景内的位置变化，不能说明对外部扰动、相机偏移、其他物体或实机同样有效。

### 逐步复核

[Julia 核验脚本](scripts/verify_handoff.jl)和 [Python 独立核验脚本](validation/check_handoff.py)都验证了 100 回合共 30,000 步。Python 直接调用 gym-aloha，按轨迹中的 14 维控制重放并比对每步奖励、Float32 位姿、首次成功时间和最终独持时长。它不参与模型训练或预测。[核验汇总](results/handoff/verified.json)与[轨迹](results/handoff/trajectories.zip)均已保存。

```sh
julia --project=. scripts/verify_handoff.jl
ACT_VISION_SAMPLES=200 julia --project=. test/localize.jl
# 可选，在独立的 Python 3.12 环境核验并生成对比视频
python -m pip install -r validation/requirements.txt
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl
python validation/check_handoff.py
python validation/movie.py --handoff
```

视频保存在 `runs/Handoff.mp4`，另需 FFmpeg 和 Noto Sans CJK 字体。两个示例使用初态 1001 和 1004，画面由各自实测位姿渲染。

## 原尺寸 ACT 的从零训练

[训练脚本](scripts/train_full.jl)从 `random_policy(17)` 创建随机网络。它使用原尺寸 ResNet-18、CVAE、Transformer 和动作头。冻结批归一化，关闭 dropout，未读取预训练权重或公开模型的归一化统计。每条示范在仿真中采集三张 640 × 480 顶视 RGB 和对应关节状态，配对三个 100 步目标。以下命令先训练一轮，再从断点恢复至第二轮。第二个数字为每轮示范数。

```sh
julia --project=. -O1 scripts/train_full.jl runs/full 1 1
julia --project=. -O1 scripts/train_full.jl runs/full 2 1 --resume
```

`full_gradient` 对单个片段求带掩码的 L1 重建损失和加权 KL 的梯度，`apply_gradient!` 执行梯度裁剪和 AdamW。可独立设置骨干学习率。每个整轮后写入 `full.jls`，恢复时检查物理版本、示范摘要、配置及轮次。两个训练流程的检查点不能互换。

[本次短训练记录](results/handoff/full.json)包含一条示范（初态 6000）、两轮共六次更新，覆盖 153 个可训练张量、51,613,582 个参数。训练时 KL 系数为 0.01，学习率为 `3e-6`。用完全相同的观察、目标和潜变量噪声分别测量每次更新前后的损失，六次都下降。第一次由 1.59661 降到 1.25811，第六次由 0.57757 降到 0.53031。不同更新对应的片段和噪声可能不同。这个短实验验证了参数更新和恢复流程，不足以评估策略的交接能力。

### 扩展至 30 个完整网络更新

`--normalized` 模式用 10 条训练示范（初态 6000–6009）建立 30 个动作片段的缓存，打乱所有片段再用 AdamW 更新。动作和关节状态的逐通道均值、标准差只用训练示范计算，标准差下限为 0.02。网络结构与原版相同，视觉骨干、Transformer、CVAE 和动作头都从随机初始化开始。学习率为 `1e-5`，KL 系数为 0.001。

```sh
julia --project=. -O1 scripts/train_full.jl runs/normalized 1 10 --normalized
julia --project=. -O1 scripts/calibrate_full.jl runs/normalized
julia --project=. -O1 scripts/evaluate_full.jl runs/normalized 9000 12
python validation/check_handoff.py runs/normalized --model full
# 单独核对归一化、训练配置和演示摘要
julia --project=. -O0 test/training_protocol.jl
```

每轮结束时，在另外三条示范（初态 7000–7002）的真实图像和专家关节状态上，用零潜变量测量动作预测误差。然后固定解码器，在训练示范的隐藏向量上用岭回归拟合原有的 512 → 14 线性动作头和偏置，100 个查询共享一套参数。按三条验证示范的平均绝对误差选择正则系数。该验证集参与了系数选择，独立闭环评测使用另外 12 个初态。

| 阶段 | 验证集动作 MAE |
| --- | ---: |
| 随机初始化 | 0.27656 |
| 30 次 AdamW 更新 | 0.189481 |
| 重新拟合动作头 | 0.139113 |

训练检查点 `full.jls` 保留 AdamW 状态。校准脚本单独导出约 198 MiB 的 `policy.zip` 并核对回读结果。导出文件只包含结构清单、权重和归一化统计，不含优化器或 Julia 序列化对象。可用以下方式单独运行。

```julia
using BimanualACT
policy = load_full_policy("runs/normalized/policy.zip")
World() do env
    r = rollout(env,policy,9000;stop_on_success=false)
    @show r.summary
end
```

[训练记录](results/normalized/full.json) · [动作头拟合](results/normalized/readout.json) · [闭环结果](results/normalized/evaluation.json) · [独立核验](results/normalized/verified.json)

在[追加闭环实验](READOUTS.md)中，前 30 次更新的训练记录与此处存档逐字节一致。随后继续到第 90 次更新，分别测试原始动作头、共享拟合、逐位置拟合、按阶段拟合和平均动作。

实际执行时每 100 步重新拍摄 RGB 并读取当前关节状态，推理不使用解析定位器或专家动作。初态 9000–9011 的官方达标为 **0/12**，末段独持为 **0/12**。12 次都未触发指定夹指的接触奖励。 验证误差下降仍未带来成功交接。 此处的结果只对应一轮小样本实验。

### 分开拟合每个动作位置

作为对照，保留同一个视觉骨干和解码器，对 100 个动作位置分别拟合线性映射，每个映射使用 30 个训练片段在该位置的隐藏向量。这会把输出层参数量从 7,182 增加到 718,200。实验从同一份导出的 `policy.zip` 取特征，另行拟合，不改动主模型。

验证集动作 MAE 降到 **0.038667**。在第 100 步，右臂六个关节的目标角度与示范相比，最大绝对偏差仍达 0.377 弧度。该数值取自 3 个验证初态。此实验在观察到共享输出层的失败后追加，沿用同一组 12 个评测初态做配对诊断。

| 读出方式 | 至少得到 1 分 | 至少得到 2 分 | 官方交接达标 | 末段独持 |
| --- | ---: | ---: | ---: | ---: |
| 共享输出层 | 0/12 | 0/12 | 0/12 | 0/12 |
| 分位置拟合 | 4/12 | 2/12 | 0/12 | 0/12 |

2 分只表示某一步右手指定夹指接触方块、方块与桌面没有接触。进一步检查第 101–300 步的实测高度，方块中心高于 10 厘米的有 0/12 次。此结果与使用位置特征的紧凑模型分开统计。

```sh
julia --project=. -O1 scripts/query_ablation.jl runs/normalized
python validation/check_handoff.py runs/normalized/query --model query
```

[分位置拟合记录](results/normalized/query/readout.json) · [逐回合结果](results/normalized/query/evaluation.json) · [独立核验](results/normalized/query/verified.json)

### 复核所有可训练张量

完整对照测试另需下载两套公开权重。以下命令先运行所有 Julia 测试，最后一行可选，用安装了上文依赖的 Python 环境重新生成 `runs/full_gradient.json`。

```sh
julia --project=. scripts/setup.jl --reference
ACT_REQUIRE_FULL=1 julia --project=. -e 'using Pkg; Pkg.test()'
python validation/full_gradient.py
```

[PyTorch 对照数据](test/full_gradient.json)使用 LeRobot 权重、初态 1001 的固定图像、固定噪声、前 83 步有效的目标和 KL 系数 10。Julia 和 PyTorch 分别计算 153 个可训练张量的梯度范数，以及 PyTorch 梯度中绝对值最大位置的有符号分量。这次测得范数的最大相对差约 0.0088%。此对照只用于验证反向传播，未向两条从零训练流程提供参数。

要定位极值之外的梯度偏差，可用 `python validation/full_gradient.py --compare` [逐分量核对三种掩码和两套模型](GRADIENTS.md)。另有连续训练和断点恢复的逐项比较步骤。
