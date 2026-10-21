# TOPP 辅助函数审计（2026-10-21）

> 历史记录：本文针对原main基线16404ed及本地交付39e798b；master后续已有模块迁移，当前路径与验证范围以[master整合说明](MASTER_INTEGRATION.md)为准。

基线提交：`16404ed96283379f67693bb27411867f05fcdb49`。运行时：已有 Julia 1.12.6，未安装或升级用户软件。

## 核实用途与实施范围

`topico.jl` 和 `topico_test.jl` 都是 Pluto 轨迹生成实验笔记本；后者并非可独立运行的自动化测试。两者重复定义运动状态变换、移动目标外推和分段常 jerk 辅助函数。此次将其中五个辅助函数抽到标准库即可运行的 `src/trajectory.jl`，并保留两个 notebook 的 cell ID、函数名和委派入口。

`TrajectoryHelpers` 导出 `compensate_global`、`evolve_waypoints`、`rotate_state`、`simplify_setp`、`construct_setp_struct`。

## 确定缺陷及修复

| 原实现与可执行复现 | 修复行为 |
| --- | --- |
| `rotate_state(pi/2, [1.0, 2.0])` 返回 `[2.0, -1.9999999999999998]`，应为 `[2.0, -1.0]`；原因是 `output = input` 后先写第一轴，再以已改写的第一轴计算第二轴。 | 读原始两轴计算到新数组；支持向量和多列坐标，保范数、反向旋转可恢复输入。非法轴数抛 `DimensionMismatch`。 |
| `compensate_global` 的 `State_out = State_in` 会改写调用方的初始加速度；连续调用会重复累加。 | 返回独立结果，接受每轴向量或列向量，保留允许无限加速度界限的现有用途。列向量在本地 Julia 中可赋给列切片，**未将该形状本身列为旧版错误**。 |
| `evolve_waypoints` 改写输入；文档形状 `axes × 5 × targets` 在基线上抛 `BoundsError`。 | 支持二维单目标和三维多目标，按每轴/每目标时间计算 `p + v*t + a*t²/2`、`v + a*t`，保留其余列且不改输入。 |
| `topico.jl` 中 `simplify_setp([1.0, 2.0], [1.0, 1.0])` 由于数组标量比较抛 `MethodError`，后面另有 `t1` 未定义与维度错误。另一 notebook 的相同代码使用 NaN 标记合并，整数时长不可用。 | 单次遍历过滤零/容差时长、合并相邻同 jerk；接受向量/行/列，返回向量。不使用 NaN 哨兵，保留全零 profile 的 `[0], [0]` 约定。 |
| `topico.jl` 的 `construct_setp_struct` 不填充或返回构造结果；`topico_test.jl` 对多段输入执行 `cat(0, cumsum(vector), dims=2)`，Julia 1.12.6 上直接 `DimensionMismatch`，且把 jerk 水平错误地当作增量累加。 | 返回 `1 × axes` named tuple 数组：`time` 是 `[0; cumsum(duration)]` 列；`signals.values` 是各段真实 jerk 后接终止零的行。这与现存 `destruct_setp_struct` 读取方向一致。 |

输入错误在计算前抛明确异常：非有限状态/时间/jerk、维度不符、明显负时长、非法容差。时长在 `[-t_tol, t_tol]` 内按原容差意图删除，默认 `t_tol=1e-7`。

## 执行验证

在仓库根目录运行：

```sh
JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia \
/home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia --startup-file=no \
-e 'using Test; include("src/trajectory.jl"); using .TrajectoryHelpers; include("test/test_trajectory.jl")'
```

结果：`Trajectory helpers | 99 Pass / 99 Total`。用例包含：原始旋转反例、旋转逆变换与范数、整数/Float32 数值、所有支持的形状、多目标独立外推、重复调用输入保护、jerk 合并前后的时长和积分保持、named tuple 与原有消费者布局往返、空/全零 profile 和错误输入。

基线缺陷通过从上述 SHA 的 Git 对象抽取相同纯函数、在独立 Julia module 中执行确认；未运行 notebook 顶层演示或触发依赖下载。

## 未覆盖与风险

- `correct_feasibility`、`synchronize_trajectory`、`evaluate_to_time` 等完整求解器仍含 TODO/占位实现；本次没有把 notebook 宣称为完整可用的最优轨迹求解器。
- 不改变 jerk/加速度上下界的历史 hack，不声称完整规划的最优性或可行性。
- notebook 顶层训练/绘图、Pluto 浏览器交互未执行；这里只执行纯数值核心与委派入口的加载验证。
- 新接口明确返回独立数组，纠正了旧版未以 `!` 命名却隐式修改输入的行为；依赖该意外副作用的外部代码需改为显式接收返回值。
- 未对这些辅助函数宣称性能提升；本次目标是正确性、可测性与消除重复实现。
