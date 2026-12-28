# PushT.jl

[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) 的 Push‑T 低维 Transformer 复现。圆形推杆只能通过碰撞移动 T 形物体。策略需要先选接触位置，再边推边调角度，使物体和目标区域重合。每个回合最多 300 步，即 30 秒。

![从实测轨迹选出的最早达标、最接近阈值和最低分回合](results/preview.png)

Julia 负责读取原始 PyTorch 检查点、构建观测、执行网络和 DDPM 采样、控制推杆、计算面积以及读取演示。物理求解调用 Pymunk 6.2.1 随附的 Chipmunk2D C 库。部署不需要 Python、PyTorch、Gym 或模型格式转换。这里复现的是关键点策略，未训练完整网络，也未实现 RGB 图像版或实机控制。

## 先看离线回放

以下命令在 `pusht/` 目录使用 Julia 1.12.6 运行。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/report.jl
```

打开 `runs/PushT.html`，选择任意初态，拖动时间轴查看每一步的接触、推杆轨迹和覆盖率。切到「拆解去噪过程」可查看初态 100000 第一次规划的初始噪声和全部 100 个采样结果。页面生成后无需联网。

报告默认读取 `runs/evaluation.json` 和同目录的轨迹。若没有自己的评测，会使用仓库内的 [50 条 Julia 轨迹](results/trajectories.zip)、[去噪过程](results/denoising.json)和[上游对照](results/python.json)。这些轨迹由策略独立闭环运行产生，没有事后修正物体位姿。

## 逐种子对照与覆盖率复算

以下命令在 `pusht/` 目录运行，只需要 Python 3.10 或更高版本的标准库。第一条打印逐回合结果，第二条另带完整的 Julia 轨迹。

```sh
python3 ../examples/policy_audit.py --pusht-pairs
python3 ../examples/policy_audit.py --pusht-pairs --json > pusht-pairs.json
```

在浏览器打开[逐回合对照页](../docs/pusht_viewer.html)，载入 `pusht-pairs.json`。顶部计数按达标结果筛选，点击种子可查看同一初态下的两个回合。默认按绝对分差降序排列。拖动滑杆或点击曲线查看某一步，点「首个峰值」回到最高覆盖率首次出现的位置。「保存独立网页」打包全部 50 对记录，重新打开时恢复默认排序和视图。

| 种子 | 观察方法 | 结果 |
| --- | --- | --- |
| 100039 | 查看默认首行 | Julia 得分 0.9737163，Python 得分 0.9999704，双方均未达标。分差 −0.026254161，绝对值为全组最大。 |
| 100030 | 筛选「双方未达标」，按「距 95% 最近」排序 | Julia 第 236 步达到 94.7004%，仍差约 0.2996 个百分点。 |
| 100003 | 筛选「双方达标」，按「Julia 步数」排序 | Julia 在第 50 步首次超过 95%，当步终止。 |
| 100043 | 搜索种子后点击「首个峰值」 | 全程覆盖率为零，首次峰值记为第 1 步。 |

[审计脚本](../examples/policy_audit.py)按种子配对 [Julia 评测](results/evaluation.json)和 [Python 摘要](results/python.json)，核对[汇总结果](results/comparison.json)。两边同时达标 14 回合，同时未达标 36 回合，另两种情况均为 0。两边在每个种子上步数相同，接触过程仍可能不同。

- 对[存档轨迹](results/trajectories.zip)，从位姿独立计算世界坐标中的矩形交面积，逐步与记录的覆盖率核对，绝对误差上限为 `1e-12`。13,420 步中实测最大误差约为 `4.55e-15`。以核对过的覆盖率原值检查严格阈值、首次达标终止、最高覆盖率和得分，避免重新计算引入的舍入误差改变临界判定。恰等于 95% 时得分为 1，仍未达标。
- 报告格式为 `pusht-pairs/v1`。每项 `pairs` 记录的 `score_delta`、`step_delta` 均按 Julia 减 Python 计算。`julia.peak_step` 从 1 开始计数。第 `t` 步执行 `targets[t-1]` 后，对应 `poses[t]` 和 `overlaps[t-1]`。`poses[0]` 是初态，不计入得分。
- Python 只公布每回合的种子、步数、得分和达标标记，故 `python_frames` 为 `false`。脚本检查这些值的范围和相互约束，不能复算 Python 的逐步覆盖率或定位两条轨迹从哪一步开始分离。几何复算不运行接触模拟，也不验证模型产生了记录中的动作。需要验证动作与位姿的关系时可运行下文的 `compare.jl`。

### 首次触及与连续保持

在 `pusht/` 下运行以下命令，或将上面的配对 JSON 直接载入[逐回合对照页](../docs/pusht_viewer.html)。分析仅读取已核对的 Julia 控制步，原始成功判定和两边得分保持不变。

```sh
python3 ../examples/policy_audit.py --pusht-pairs --overlap 0.9 --hold-steps 10
python3 ../examples/policy_audit.py --pusht-pairs --overlap 0.9 --hold-steps 10 --json > pusht-hold.json
```

`--overlap` 是 0 到 1 的覆盖率比例，`--hold-steps` 是 1 到 300 的整数。传入任一项即启用分析，另一项默认取 0.9 或 10。两项均省略时，命令行保持原输出，页面用 0.9 和 10 起步。

**触及**指至少一步覆盖率严格大于门槛。**曾保持**要求某个连续 K 步窗口内每一步都超过门槛。**末段保持**只看最后 K 步。表内数字是 50 个回合中观测到相应事件的回合数，三列逐级包含。

| 覆盖率门槛 | K 步 | 触及 | 曾保持 | 末段保持 |
| ---: | ---: | ---: | ---: | ---: |
| > 85% | 10 | 44 | 35 | 14 |
| > 90% | 10 | 36 | 18 | 6 |
| > 90% | 30 | 36 | 6 | 2 |
| > 95% | 1 | 14 | 14 | 14 |
| > 95% | 10 | 14 | 0 | 0 |

**提前终止会截短观测。** 原评测首次超过 95% 即停，14 条成功轨迹都在第 300 步前结束。因而没有一条记录能展示连续两步超过 95%。停止后能否保持无法判断。种子 100003 从第 44 步到第 50 步连续 7 步超过 90%，随后记录结束。当前数据只能确认这 7 步。筛选「满 300 步」会排除全部提前成功的轨迹，改变样本构成。

在页面点击矩阵切换门槛与 K，或输入精确值后点「应用」。原判定、保持分组、轨迹长度和种子搜索可叠加筛选。矩阵和上方计数始终统计全体，CSV 仅导出列表中的行，保留当前排序。网页副本保留全部记录和已应用的参数。

试选 > 90%、10 步，筛选「仅先前保持」和「提前终止」。种子 100015 第 102 步首次触及，第 209 步首次连续满 10 步。最长连续 36 步，记录末尾只连续 2 步。点击「最佳窗」可跳到第 222 步，其后至第 231 步的最低覆盖率为 92.6012%，高于最后 10 步的最低值 89.0310%。

- JSON 的 `hold.episodes` 按种子列出首次触及步 `first_hit`、首次满窗的**结束步** `first_hold`、最长连续长度 `longest`、末段连续长度 `tail`、是否提前结束 `early_stop`。步号从 1 开始。未观测到的事件为 `null`，在 CSV 中为空。
- 对每个完整窗口取最低覆盖率，再取其中最大值 `best_floor`，并列时取最早起点 `best_start`。末窗最低值为 `last_floor`。门槛须严格小于对应值才满足保持条件。页面显示值经过舍入，判断使用原值。
- `hold.groups` 的五组互斥。轨迹不足 K 步时优先归入 `short`，窗口字段留空，已观测的触及仍计入 `reached`。其余分为末段保持 `tail`、仅先前保持 `earlier`、只触及过 `brief`、从未触及 `missed`。这些分组仅描述记录范围。

## 复跑模型

在 Linux x86_64 上验证。源码安装需要 C 编译器，读取演示还需要系统库 `libblosc.so.1`（Debian 软件包 `libblosc1`）。下载器按 SHA‑256 校验约 138 MiB 的原始检查点、Pymunk 源码和可选的 30 MiB 演示文件。已带资源的 Linux 压缩包可直接运行测试。更换系统后可以重新编译物理库。

```sh
julia --project=. scripts/setup.jl --demos
PUSHT_REQUIRE_FULL=1 julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. scripts/evaluate.jl 1 runs/single 100003
julia --project=. scripts/report.jl runs/single
```

`setup.jl` 不带参数时只准备模型和物理库。加 `--physics-only` 只编译物理库。无资源时，测试仅覆盖随机数、解析几何和文件校验。设置 `PUSHT_REQUIRE_FULL=1` 会要求全部资源就绪。

完整评测有大量小矩阵乘法，普通 CPU 上可能需要数十分钟。评测脚本使用单线程 BLAS，每个 Julia 线程可以处理一组独立回合。下面的脚本接受可选输出目录，`evaluate.jl` 的三个参数依次是测试个数、输出目录和起始种子。

```sh
julia --project=. -t3 scripts/evaluate.jl 50 runs 100000
julia --project=. scripts/denoising.jl
julia --project=. scripts/replay.jl
julia --project=. scripts/compare.jl
julia --project=. scripts/archive.jl
julia --project=. scripts/report.jl
```

`compare.jl` 从原始初态重新执行存档里的每个动作，逐帧检查物体位姿和覆盖率，并复算回合得分。若目录包含同一批初态的 `python.json`，还会比较两次独立闭环的结果。`archive.jl` 只打包测量的数值轨迹。

## Julia 接口

```julia
using PushT, LinearAlgebra
BLAS.set_num_threads(1)
policy = load_policy()
episode = rollout(policy, 100003)
@show episode.steps episode.score episode.best episode.success

Table(100000) do env
    first = observe(env)
    history = hcat(first, first)
    trace = plan_trace(policy, history, noise_stream(1100000))
    @show length(trace.snapshots)  # 含初始噪声，共 101 帧
    for target in eachcol(trace.actions[:,2:9])
        result = step!(env, target)
        result.done && break
    end
    @show state(env) coverage(env)
end
```

- `state` 返回推杆的 x、y 和物体的 x、y、角度。桌面为 512 × 512 像素，向右为 x 正向，向下为 y 正向。角度单位为弧度。
- `observe` 返回九个物体关键点和推杆中心组成的 20 维向量。两帧观测按时间先后放在 20 × 2 矩阵的两列。回合开始时重复第一帧。
- `plan` 使用八层、四头、隐藏维度 256 的因果 Transformer，返回 2 × 10 的目标坐标。执行第 2 至 9 列后重新规划。批量接口 `rollouts` 在注意力计算中隔离不同回合。
- `step!` 用十个 10 ms 的 PD 子步追踪一个绝对目标。增益为 100 和 20。形状、惯量、质心及初始位姿赋值顺序保留了上游的实现细节，包含历史版本先平移后旋转的行为。
- `coverage` 把两个 T 形分别拆成内部互不重叠的两个矩形，计算四对矩形的交面积之和，除以目标面积 6,300。无需像素栅格近似。

## 如何解读结果

**回合得分**为 `min(最高覆盖率 / 0.95, 1)`。**成功**要求至少一步的覆盖率严格大于 0.95，首次成功就结束。得分 0.97 只需要约 92.15% 的重叠。表中平均分和成功回合数分开统计。

| 运行 | 初态范围 | 平均分 | 成功回合 |
| --- | --- | ---: | ---: |
| [Julia 独立闭环](results/evaluation.json) | 100000–100049 | 0.91361 | 14 / 50 |
| [上游 Python 独立闭环](results/python.json) | 100000–100049 | 0.91451 | 14 / 50 |

50 个 Julia 回合中，36 个的最高覆盖率超过 90%，其中 22 个没有超过 95%。初态 100003 用 50 步达标，初态 100030 达到 94.7004%，得分接近 1 但未达标。初态 100043 把物体推向边墙，整段覆盖率为 0。视频展示这三个回合。

[逐回合复核](results/comparison.json)重新执行了 13,420 个 Julia 控制步。两边使用相同初态和按回合生成的高斯噪声，各自接收自己的物理反馈。逐种子得分的平均绝对差为 0.00094，有 0 个回合的达标判断不同。浮点计算和接触顺序的细小差异会在多次重规划后放大。

[训练日志](results/published.json)在第 850 轮报告 0.967122 的平均分，50 个分数中有 20 个等于 1。该轮日志键对应 4300000–4300049，和[下载配置](https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/pusht/diffusion_policy_transformer/config.yaml)中的 100000 起始值不同。这里按下载配置做同初态对照，没有把日志平均分当作本次实测值。若需要同一组历史初态，可在两个运行脚本中改用 4300000。历史采样的随机数状态并未公开。

### 分层核对

- 完整测试通过 **220 项**，其中几何和输入 36 项、物理一致性 132 项、网络与采样 28 项、演示及去噪损失 24 项。
- 在初态 100000 的四次规划上，使用上游记录的同一观测及噪声，在 99、50、0 三个时间步的网络噪声预测最大绝对误差为 `2.15e-6`。完成 100 步反向采样后，32 个可执行目标的最大坐标误差为 `0.000153` 像素。固定目标再单测物理，前 32 步位姿与 Pymunk 逐帧一致。
- [206 段演示](results/replay.json)共 25,650 帧。按演示编号从种子 0 开始重置并重放原始动作，记录位姿与仿真结果的最大位置偏差为 `1.53e-5` 像素，最短角差为 `2.39e-7` 弧度以内。由记录位姿重建的关键点与数据集中的关键点最大相差 2.052 像素。演示平均得分为 0.94657，7 段超过当前成功阈值。演示与策略测试使用不同初态。
- `sequence` 按原训练窗口截取十帧并复制边界帧。`noise_loss` 实现前向加噪、噪声均方误差和输出投影层梯度。使用 EMA 参数、关闭 dropout，在三组示例中与 PyTorch 的最大损失差为 `2.99e-7`，输出权重梯度最大绝对差为 `9.54e-7`。该检查不包含全网络反向传播。

## 来源与独立验证

- [论文与项目](https://diffusion-policy.cs.columbia.edu/) · [原始代码](https://github.com/real-stanford/diffusion_policy/tree/5ba07ac6661db573af695b419a7947ecb704690f) · [检查点目录](https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/pusht/diffusion_policy_transformer/train_0/checkpoints/) · [演示数据](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip)
- 原始文件是 `epoch=0850-test_mean_score=0.967.ckpt`。Julia 先校验文件哈希，再按固定布局读取 ZIP 内的 EMA Float32 存储，不执行 pickle。该读取器只支持这一份检查点。
- [Python 参考脚本](validation/reference.py)使用上游策略、环境、Pymunk 和 diffusers 0.11.1，替换随机噪声来源以便逐项核对。初态由 NumPy RandomState(seed) 生成，扩散噪声使用独立的 RandomState(seed + 1000000)。Julia 实现了相同的 MT19937、整数拒绝采样和极坐标高斯采样。PyTorch 批量计算与 Julia 分组计算的浮点结果可能不同。

可选的参考环境使用 Python 3.12。先按 [版本列表](validation/requirements.txt) 安装依赖并将上游仓库检出到固定提交。以下命令在本目录执行，`UPSTREAM` 指向上游仓库根目录。验证输出写入 `runs/`，不会覆盖测试夹具。

```sh
export PYTHONPATH="$UPSTREAM"
export SDL_VIDEODRIVER=dummy
python validation/reference.py --count 50 --start-seed 100000
python validation/geometry.py
python validation/objective.py
julia --project=. scripts/compare.jl
```

如仅生成短时对照，把 `--count` 设为 0。可选的 `python validation/render.py` 读取 Julia 轨迹生成三回合对照视频，依赖 Pillow、Noto Sans CJK 和 FFmpeg。它选取最快成功、最接近阈值的未成功、最低分三个回合，保留所有失败帧，不补动作。许可与来源见 [NOTICE](NOTICE)。
