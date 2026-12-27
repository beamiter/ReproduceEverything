# 抓取前重新观察

初始图像正确时，一次规划 300 步的[紧凑 ACT](TRAINING.md)可以在标准场景中稳定交接。如果机械臂已开始运动，方块又换了位置，原计划可能仍然碰到方块，甚至短暂得到 4 分。要验证右手松开后的交接质量，还需要看最后 10 步的双指接触。

![同一初态下重新观察与沿用原计划的对照回放](results/recovery/preview.png)

## 两侧的区别

两次仿真从完全相同的初态开始，使用同一份从零训练的[推理权重](results/handoff/policy.zip)，前 30 步执行相同动作。第 30 步记录完成后，实验脚本沿桌面将方块平移 3 厘米，保持高度、朝向和速度不变。偶数种子沿 X 轴、奇数沿 Y 轴，朝工作区中心移动。干预只发生一次，所有位置都在原训练范围内。

- 仅看首帧时，模型仍会伸向方块原来的位置。
- 重新观察时，控制器在第 31 步前再拍一张顶视 RGB，估计方块位置并重新预测动作。第 31–60 步按平滑曲线切换到同一时刻的新目标，随后执行新计划。再观察的时间固定，控制器看不到干预的方向、距离或真实位姿。

相机定位针对落桌后的方块修正了深度。接近中的夹指有时会遮住轮廓，定位器先寻找外缘仍然对齐的多条扫描线，外缘不可见时再尝试相对的另一边。若额外帧无法可靠定位，或位置明显超出训练区域，控制器保留最初的动作并报告 `replanned=false`。

## 实测结果

在 MuJoCo 3.3.7 和 gym-aloha 0.1.5 下，种子 8000–8049 各运行一对完整的 300 步轨迹。每步为 0.02 秒。

| 控制方式 | 官方达标 | 最后 10 步左手独持 |
| --- | ---: | ---: |
| 仅看首帧 | 11/50 | 0/50 |
| 重新观察 | 50/50 | 50/50 |

官方达标要求方块离开桌面且碰到左手指定夹指，右手可能仍在接触。独持要求最后连续至少 10 步左手两个夹指都接触方块、右手两个夹指和桌面都不接触方块，且方块中心高于 10 厘米。

分方向看，仅看首帧时，沿 X 轴负方向移动的 11 个回合都得到了 4 分，但没有保持独持。沿 X 轴正方向移动的 14 个回合最高均为 2 分。沿 Y 轴正、负方向的 14 和 11 个回合最高分别为 1 分和 0 分。位移方向由初始位置决定，这里只描述观测到的分组结果。

重新观察后，所有回合都在第 271 步首次得 4 分，右手松开后，左手连续独持了最后 23 步，约 0.46 秒。50 对轨迹在移动之后改变了控制目标。Python 使用 gym-aloha 独立重放 30,000 步，核对每对轨迹的相同前缀、逐步位姿、奖励、首次达标时间和末尾独持步数。另取 11000–11019 共 20 个初态，在方块无位移时启用重新观察，20 次达标，20 次末段独持。该对照组仅在 Julia 中评测。

[逐回合记录](results/recovery/evaluation.json) · [压缩轨迹](results/recovery/trajectories.zip) · [独立核验](results/recovery/verified.json) · [无位移对照](results/recovery/undisturbed.json)

这项实验检验固定时刻、固定大小的平移，尚未验证随机干预时刻、方块旋转、抓取中的外力、完全遮挡或实机控制。实验只改变了仿真中的方块位置，没有模拟冲量。

## 得过 4 分，方块就交稳了吗

在本地浏览器中打开[得分与独持对照页](../docs/act_recovery.html)，选择[逐步事件参考文件](test/recovery_events.json)。
选择「曾得 4 分」，在第 270 步和 271 步之间来回切换。然后选择「连续独持 10 步」，
比较第 286 步和 287 步。每对数字左侧是只看首帧，右侧是重新观察，分母均为 50。

| 截止步 | 曾得 4 分 | 当步 4 分 | 当步左手独持 | 截至当步连续独持至少 10 步 |
| ---: | ---: | ---: | ---: | ---: |
| 270 | 11 / 0 | 10 / 0 | 0 / 0 | 0 / 0 |
| 271 | 11 / 50 | 9 / 50 | 0 / 0 | 0 / 0 |
| 278 | 11 / 50 | 0 / 50 | 0 / 50 | 0 / 0 |
| 286 | 11 / 50 | 2 / 50 | 2 / 50 | 0 / 0 |
| 287 | 11 / 50 | 1 / 50 | 1 / 50 | 0 / 50 |
| 300 | 11 / 50 | 4 / 50 | 4 / 50 | 0 / 50 |

只看首帧时有 10 个回合出现过左手独持，最长一次仅 6 步。选择种子 8018，
将截止步调到 295，能看到第 290–295 步连续独持。再前进一步就会中断。
连续计数始终从当前时刻向前看。重新观察时，第 271 步官方达标，第 278 步开始独持，
到第 287 步才满 10 步。表中的中途截断是在同一次完整回放上重新计数，没有
提前终止仿真，也没有改变控制器。

可按位移方向筛选，点击表中任一行或时间条，导出当前配对 CSV 或保存带数据和设置的
独立页面。CSV 的 `first_4` 为空表示到截止步未曾达标，`hold_steps` 为当前连续
独持步数，`last_10` 为是否连续独持至少 10 步。浏览器只核对格式、时间和计数。

### 用独立物理回放复核事件

在仓库根目录运行。前两条命令只需要 Python 标准库，读取仓库中的事件、权重和
轨迹，核对种子、前缀、首次动作差异、平移方向和大小、逐步得分、独持所需高度、
轨迹摘要及终点记录。生成的 JSON 也可在对照页打开。

```sh
python3 examples/policy_audit.py --act-pairs --deadline 295
python3 examples/policy_audit.py --act-pairs --json > pairs.json
```

轨迹文件没有保存夹指接触位。事件文件中的每条记录为
`[起始步, 当步得分, 是否左手独持]`，从该步起生效，直到下一条记录或回合结束。
独持标记来自 gym-aloha 的接触几何体和未舍入高度。要独立重算这些标记，
在已安装下节物理回放依赖的 Python 3.12 环境中执行以下命令。输出事件文件须为新路径。

```sh
MUJOCO_GL=egl EGL_PLATFORM=surfaceless LP_NUM_THREADS=1 python3 act/validation/check_recovery.py act/results/recovery --events replay.json
python3 examples/policy_audit.py --act-pairs replay.json
```

第二条命令还会按种子比对事件参考文件，能识别不影响终点结果的中途独持变化。
50 对轨迹共核对 30,000 步，压缩为 1,045 条事件。轨迹摘要按种子升序、每个种子
先 `once` 后 `reobserve` 的顺序计算，使用解压后的原始 Float32 文件字节。
回放使用归档动作，不需要重新训练或在 Python 中重新识别图像。

## 复跑

在 `act/` 下执行。前两条命令仅生成离线回放，不需要仿真资源。打开 `runs/Recovery.html`，用「移动前」「移动后」「抓取」查看同一初态两侧的动作和方块高度。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/recovery_report.jl

# 在 Linux x86_64 上重新评测，系统依赖见训练指南
julia --project=. scripts/setup.jl --physics-only
LP_NUM_THREADS=1 julia --project=. -O1 scripts/recovery_bench.jl runs/recovery
julia --project=. scripts/recovery_report.jl runs/recovery

# 可选，在 Python 3.12 环境独立核验
python -m pip install -r validation/requirements.txt
MUJOCO_GL=egl EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl python validation/check_recovery.py runs/recovery
```

```julia
using BimanualACT
p = load_handoff()
World() do env
    for recover in (false,true)
        r = recover_rollout(env,p,2003; offset=(-0.03,0.0),recover)
        @show r.replanned r.summary.success r.summary.left_hold
    end
end
```
