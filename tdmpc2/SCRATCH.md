# 双足从零训练

**训练、选模和执行都不需要官方权重或仿真前瞻。** 这条路线复用 TDMPC2.jl 的 Control Suite 环境，专门为平面双足增加分阶段控制。起身使用 CMA-ES，步行使用带对称约束的残差 PPO。也可以将步态迁移至紧凑 TD-MPC2，部署时只用 TD-MPC2 策略和起身参数。此前的紧凑 TD-MPC2 在线训练、官方策略推理和前瞻基线仍可单独运行，见 [TRAINING.md](TRAINING.md)。

![相同初态和相同物理环境下的初始化与训练后对照](results/scratch/preview.png)

## 结果与判据

按[原行走评测](validation/walking.py)的阈值，前 3 秒用于起身。之后连续 5 帧躯干低于 0.8 米或直立余弦低于 0.5 记为一次倒地。合格回合要求零倒地、最后一帧稳定，并在起身后 22 秒和末 5 秒两个窗口分别满足以下要求。

* 躯干至少 1 米高且直立余弦至少 0.75 的采样点占比不低于 95%。
* 净前进速度至少 0.5 米/秒。
* 平均每秒至少一次前脚交换，以脚中心前后相差至少 10 厘米为准。

| 控制器 | 初态 | 原任务均分 / 1000 | 走稳 | 倒地 | 平均速度（米/秒） |
|---|---|---:|---:|---:|---:|
| 初始化 | 原 20 个 | 35.48 | 0/20 | 20 | −0.01 |
| CMA-ES 起身 + 残差 PPO | 原 20 个 | 900.17 | 20/20 | 0 | 1.38 |
| CMA-ES 起身 + TD-MPC2 迁移 | 原 20 个 | 896.90 | 20/20 | 0 | 1.25 |
| CMA-ES 起身 + 残差 PPO | 新 100 个 | 904.34 | 100/100 | 0 | 1.38 |
| CMA-ES 起身 + TD-MPC2 迁移 | 新 100 个 | 900.72 | 100/100 | 0 | 1.25 |

原 20 个初态为 1–5、501–515，新增 100 个为 601–700。见残差 PPO [原 20 个](results/scratch/primary.csv)和[新 100 个](results/scratch/fresh.csv)，以及 TD-MPC2 迁移的[原 20 个](results/scratch/td/primary.csv)和[新 100 个](results/scratch/td/fresh.csv)。原任务回报包括起身时间，运动指标从第 61 次决策开始计。表中每种策略只报告一组训练随机种子，测试种子表示不同物理初态，不能当作独立训练重复。

**固定起身动作的消融**

初始化文件使用零起身参数和随机步态网络。为分离起身和步态学习的效果，[另两组对照](results/scratch/ablation.csv)保留训练好的起身控制器并逐步核对切换前的动作和观测。原 20 个初态下，纯 PD 均分 48.06，换成未训练的随机残差均分 46.67，均为 0/20 走稳。相同起身和 PD 参考加上训练后的网络达到 20/20。

**接触与限制**

原 20 个初态的残差 PPO 在起身后平均前进 30.32 米，平均交换前脚 62.2 次。在每 25 毫秒采样的 17,600 个接触记录中，1,358 个没有触地，1,612 个同时出现小腿和同侧脚接地。此处的“走稳”允许短暂腾空和小腿接触，不能解释成始终单脚或双脚贴地。模型只在固定平地、固定动力学和固定控制频率下验证。没有验证外力推搡、地面摩擦变化、传感器噪声或实机安全性。

## 走得更快，得分就更高吗？

原 20 对和新 100 对初态中，残差 PPO 的起身后净速与末 5 秒净速逐对都高于迁移版 TD-MPC2。但在种子 **3、515、610、652、653、682** 上，TD 的原任务得分反而更高。原任务得分包含起身阶段，步行净速只看第 60 至第 500 次决策之间的净位移。逐回合指标不能分解每一步奖励，也不能单独说明得分差的成因。

在仓库根目录用 Python 标准库复算。用浏览器打开[离线对照页](../docs/walker_viewer.html)，选择最后一条命令生成的 JSON。

```sh
python3 examples/policy_audit.py --walker-pairs
python3 examples/policy_audit.py --walker-pairs --min-speed 1.25
python3 examples/policy_audit.py --walker-pairs --min-speed 1.25 --json > walker-pairs.json
```

1. 选择「新 100 个」和种子 610。PPO 得分 895.067，TD 得分 895.939。TD 起身后净速为 1.2641 米/秒，末 5 秒只有 1.2437 米/秒。下限设为 1.25 时，仅 PPO 通过。点「原判据」，两者都通过。
2. 点「只看排名相反」，按「得分差从高到低」排序。种子 682 的 TD 得分高约 1.900 分，净速低约 0.101 米/秒。切换到「原 20 个」可查看另两例。图中点位可能重叠，可直接按种子选择。
3. 「导出筛选结果 CSV」按列表顺序保留未舍入的差值、两侧原指标、速度下限和本次筛查结果。「保存离线副本」包含两组数据与当前选择，再次打开无须载入 JSON。

下表差值均为 TD 减 PPO。**排名相反**要求得分差和起身后 22 秒净速差严格异号，平局不计。筛选只改变可见记录，汇总始终按所选初态整组计算。

| 初态组 | 平均得分差 | 平均净速差（米/秒） | 排名相反 | 原判据双方通过 | 1.25 米/秒双方通过 | 1.25 米/秒仅 PPO 通过 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 20 个 | −3.269 | −0.1250 | 2 | 20 | 11 | 9 |
| 新 100 个 | −3.622 | −0.1307 | 4 | 100 | 41 | 59 |

`--min-speed` 是探索性筛查，取不低于 0.5 的有限值，单位为米/秒。起身后 22 秒与末 5 秒必须同时达到下限，等于下限也算通过。其余走稳条件不变。CSV 中 `ppo_walk_success` 和 `td_walk_success` 保留原判据，`ppo_pass` 和 `td_pass` 反映本次筛查。`score_delta` 与 `speed_delta_m_s` 不随下限变化。

[复核程序](../examples/policy_audit.py)核对归档中的检查点、起身参数、评测设置、种子集合、误差上限及分组汇总，用位移重算净速并复查走稳标签。配对使用同组的相同评测种子，排除初始化对照和用于 TD 选模的 101–116。归档仅有逐回合指标，不能在此复核两份逐帧初始姿态或重放仿真。120 对记录来自不同物理初态，每种控制器仅有一组训练结果。运行 `python3 examples/test_policy_audit.py` 可复核配对顺序、平局和速度边界。

## 复跑与训练

在 `tdmpc2/` 下使用 Linux x86_64、Julia 1.12 和单线程 BLAS。首次设置只需要 Julia 依赖、MuJoCo 和场景。下列评测直接读取仓库中从零训练的参数文件。

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/setup.jl --sim-only
julia -O1 --project=. scripts/scratch_walk.jl eval
julia -O1 --project=. scripts/scratch_walk.jl ablate
julia -O1 --project=. scripts/scratch_walk.jl eval results/scratch runs/scratch-fresh fresh
```

重新训练可以在没有任何策略文件的目录开始。训练命令按顺序接收输出目录、迭代次数和 PPO 随机种子。CMA-ES 默认随机种子为 123。每次训练会重新初始化并写入指定目录，建议为新实验使用空目录。

```sh
julia -O1 --threads=2 --project=. scripts/scratch_walk.jl train runs/new 420 42
julia -O1 --project=. scripts/scratch_walk.jl eval runs/new runs/new-primary primary
julia -O1 --project=. scripts/scratch_walk.jl ablate runs/new runs/new-primary
```

输出包括初始化的 `initial.walk`、按开发集选中的 `trained.walk`、候选模型和每 10 轮的 `history.jsonl`。改变迭代次数也会改变探索噪声的退火进度。实测使用 Julia 1.12.6，BLAS、处理器和数值库的差异可能通过接触切换放大，其他平台的训练轨迹可能不同。

## 逐步推理

```julia
using TDMPC2
p = ScratchWalk.load_policy("results/scratch/trained.walk")
controller = ScratchWalk.Controller(p)
a = zeros(6)
w = World(ControlTask("walker-walk"); seed=1)
try
    local obs = observe(w)
    for t in 0:499
        ScratchWalk.action!(a,controller,obs,t)
        obs, reward = step!(w,a)
    end
finally
    close(w)
end
```

每个并行环境各用一个控制器和一个动作向量。控制器可以共享只读权重。串行启动下一回合时，传入 `t=0` 会重置起身状态。函数返回传入的 `a`，保存动作历史时请用 `copy(a)`。原有的 `ScratchWalk.action!(state,p,obs,t)` 仍返回独立向量。

决策函数只读当前 24 维观测、零起点计数器及本回合已锁定的起身类别和起始时刻。它没有环境句柄，不读取初态种子。每个动作执行两个 25 毫秒的环境步，合计 500 次决策。不会中途重置、挑选分支、改写奖励或修改评测物理。文件保存 66 个 Float64 起身参数和 6467 个 Float32 步态网络参数，使用小端编码和 SHA-256 校验。

要使用迁移后的 TD-MPC2，在相同的循环前改用以下初始化。只需加载起身参数和残差模型。

```julia
using TDMPC2, JSON3
rise = ScratchWalk.Rise.Policy(JSON3.read(read("results/scratch/td/rise.json")))
td = load_policy("results/scratch/td/gait.tdm")
controller = ScratchWalk.Controller(rise,td)
a = zeros(6)
```

### 推理基准

```sh
julia -O1 --project=. scripts/benchmark_walk.jl 1 20
```

[基准脚本](scripts/benchmark_walk.jl)先用种子 1 为两个控制器各生成 500 步真实轨迹，逐项核对参考接口、缓冲接口与轨迹中的六路动作。随后在相同观测上预热，测量每步 Julia 堆分配的平均字节数，以及 9 组计时的每步耗时中位数。每组重复 20 次完整轨迹。计时包含起身判断、网络和关节反馈，排除模型加载、创建缓冲区、物理步进和保存轨迹。可用第一个参数改变初态种子，第二个参数改变每组重复次数。

在 Julia 1.12.6、`-O1`、单线程 BLAS、`znver4` 处理器上运行上述命令，两种策略的动作各有 500/500 步完全一致。下表的耗时来自共享机器的一次运行，其他任务负载和编译优化级别都会影响测量结果。

| 控制器 | 参考接口（字节/步） | 缓冲接口（字节/步） | 参考接口（微秒/步） | 缓冲接口（微秒/步） |
|---|---:|---:|---:|---:|
| 残差 PPO | 1,943.90 | 419.52 | 22.41 | 16.61 |
| 迁移 TD-MPC2 | 2,531.23 | 699.20 | 36.95 | 17.44 |

[动作复验脚本](validation/scratch_actions.jl)也会用两种接口分别重算每一步，与保存的动作逐项比较。此项复验仅读取轨迹和自训参数，无需仿真器。

## 如何学会站起和迈步

1. [起身](src/scratch_rise.jl)先让两腿收拢，依据躯干朝向区分平躺、翻转、低蹲和前倾。四个动作序列从零均值分别优化，使用环境种子 1100、1101、1232、1200。每个候选都从标准初态开始一个短回合，执行完动作后按躯干姿态、速度、关节状态和高度评分。45 代 × 18 个候选 × 4 个姿态，共 3,240 个短回合、168,480 次决策。
2. [步态学习](src/scratch_ppo.jl)单独从随机弯腿、带前进速度的近直立姿态开始。16 个并行环境各自维护随机流，步态初相位随机。两个腿共享一个 32→64→64→3 的网络，输入交换左右腿时相位相差半周期。设定周期为 14 个决策，固定的正弦关节参考和 PD 反馈提供基础动作。随机初始化的网络学习六路力矩修正。训练奖励结合实际任务奖励、足间距、前进速度、姿态和转速。GAE 在训练回合结束时停止，在采样块边界保留自举。每轮采样 16 × 64 次决策，420 轮共 430,080 次。
3. [切换与选模](scripts/scratch_walk.jl)在普通随机初态上完成。控制器依据躯干角度和当前速度判断收腿动作是否已稳定，再锁定相应的起身序列。不同类别有各自的最迟起身时刻、过渡步数和迈步相位。相同固定规则也用于初始化对照。每 50 轮和最后一轮在 101–116 上选模，先比较严格走稳回合数，同分再比较原任务平均回报。另用 201–280 排查切换时机。两组测试初态都没有参加本轮训练和选模。第 200 轮以 16/16 走稳、均分 905.52 入选。

共 598,560 次训练决策，另有 9 次选模评测合计 72,000 次决策。这些是默认命令的一次完整运行，不包括探索算法和调试控制器的其他试验。[训练记录](results/scratch/history.jsonl) 的 `decisions` 仅统计 PPO 采样，`mean_reward` 为训练中的塑形奖励，`dev.score` 为完整回合原任务回报。

## 把步态迁移给紧凑 TD-MPC2

[迁移脚本](scripts/scratch_td.jl)复用同一套起身动作和关节 PD 反馈。部署时读取 [gait.tdm](results/scratch/td/gait.tdm) 和 [rise.json](results/scratch/td/rise.json)，直接调用 TD-MPC2 编码器和策略均值，无需加载 PPO 网络或运行任何规划器。`gait.tdm` 学的是力矩修正，不能当作原始观测到执行器的通用模型交给 `scripts/assess.jl`。

```sh
julia -O1 --project=. scripts/scratch_td.jl train runs/new/trained.walk runs/new-td
julia -O1 --project=. scripts/scratch_td.jl eval results/scratch/td runs/scratch-td
julia -O1 --project=. scripts/scratch_td.jl eval results/scratch/td runs/scratch-td-fresh fresh
julia -O1 --project=. validation/scratch_actions.jl --td results/scratch/td runs/scratch-td
python validation/walking.py --group td=runs/scratch-td --replay --json runs/metrics-td.json
python validation/walking.py --group td=runs/scratch-td-fresh --replay --json runs/metrics-td-fresh.json
```

迁移的训练数据完全来自上一步自训的策略，需要该策略提供示范。96 个标准初态回合采集起身后的前 22 步，48 个移动初态回合采集最多 64 步。过低或倾斜时提前截断。每次只对实际执行的力矩修正增加探索噪声，回放中存储 4,553 条转移及原任务奖励。输入用步态时钟的正余弦替换双脚的两个方向余弦，再缩放速度和高度。

TD-MPC2 模型随机初始化，使用 64 维隐藏层、32 维潜状态和双 Q 网络，批量 32、跨度 3，联合训练动力学、奖励、价值和带行为克隆项的策略。参数见脚本。开发集选出的第 500 次更新走稳 16/16，均分 900.64。第 1,000 次更新走稳 11/16，均分 644.02，尽管末批行为克隆损失更低。[候选权重摘要和逐回合成绩](results/scratch/td/selection.json)记录了这次回退。该实验验证了自生成数据辅助训练的 TD-MPC2 策略，不能据此推断纯在线 TD-MPC2 单靠环境奖励能学会同样的动作。

## 独立检查

以下命令在运行上方的两组评测及消融对照后执行。Python 依赖见 [validation/requirements.txt](validation/requirements.txt)。动作复算只需要 Julia 和记录的观测，物理重放使用 Python 的 dm_control。生成视频还需 FFmpeg 和 EGL。

```sh
for split in primary fresh; do
    dir=runs/scratch-$split
    julia -O1 --project=. validation/scratch_actions.jl results/scratch "$dir"
    python validation/scratch.py "$dir" results/scratch/initial.walk results/scratch/trained.walk --split "$split" --replay --json "$dir/audit.json" --csv "$dir/audit.csv"
done
dir=runs/scratch-primary
python validation/walking.py --group pd="$dir/pd" --group random="$dir/random" --group trained="$dir/trained" --json "$dir/ablation.json" --csv "$dir/ablation.csv"
python validation/walk_report.py --group 随机初始化="$dir/initial" --group 从零训练="$dir/trained" --output "$dir/compare.html"
MUJOCO_GL=egl LP_NUM_THREADS=1 python validation/walk_movie.py --scratch --directory "$dir" --seed 1
```

复算按时间顺序把记录的观测传给策略，逐项核对六个执行器命令。审计脚本检查初态配对、文件摘要、完整种子集合、动作预算声明及回报，并在独立环境里重放真实 Float64 命令，核对每次决策的观测和几何位置。每 25 毫秒额外统计一次接触，接触点不代表测得了支撑力。

本轮对初始化、残差 PPO 和迁移版 TD-MPC2 各 120 个标准回合做了动作复算和独立物理重放。共 180,000 次决策，全部动作复算一致，观测与几何位置逐项一致。两种已训练策略的整回合回报误差为 0，初始化对照组的整回合回报最大绝对误差约为 1.42 × 10⁻¹⁴。单次奖励最大绝对误差不超过 4.45 × 10⁻¹⁶。汇总见 [PPO 原初态](results/scratch/primary.json)、[PPO 新初态](results/scratch/fresh.json)、[TD-MPC2 原初态](results/scratch/td/primary.json)及 [TD-MPC2 新初态](results/scratch/td/fresh.json)。
