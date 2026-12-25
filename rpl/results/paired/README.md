# 逐回合配对数据

本目录保留从 `5de678b` 到 `c716b96` 的历史实验。最新踏石结果见[踏石回归](../stones/README.md)。

使用 Julia 1.12.6、MuJoCo 3.3.7、Linux x86-64、1 个 Julia 线程和 1 个 BLAS 线程。固定地形难度 0.2，启用随机化，使用官方 4 路教师的均值动作。每回合从首次重置后开始，记录到首次终止或 500 步。每轮地形顺序为踏石、坡道、上楼、下楼，种子逐回合加 1。

| 文件 | 种子 | 模型与接触设置 |
| --- | --- | --- |
| baseline.json | 1–32 | 旧版 5de678b |
| default-contact.json | 1–32 | `c716b96` 的训练机器人和重置逻辑，MuJoCo 默认接触 |
| scene-contact.json | 1–32 | `c716b96` 的训练机器人和重置逻辑，地面使用演示场景的 solref 和 solimp |
| current.json | 1–32 | `c716b96` 的椭圆摩擦锥和 10 ms 接触时间 |
| baseline-holdout.json | 33–48 | 旧版 5de678b |
| current-holdout.json | 33–48 | `c716b96` 最终设置 |

三个接触设置保留同一组摩擦随机化参数。中间实验仅用于选取接触模型，未用于调整策略权重。相同初始地形、运动片段、起始相位和指令用 `scripts/assess.jl --compare` 核对。初始速度扰动、后续随机数流和仿真动力学在基线与 `c716b96` 间不同。

- `gravity` 表示重力方向的水平投影分量超过阈值。
- `low_height` 表示骨盆离地高度低于 0.30 米。
- `motion_end` 表示动作片段到尾，`timeout` 表示达到设定的回合步数。
- `survived` 统计后两类，`early_falls` 统计前 50 步内的跌倒。短动作结束不表示到达地形终点。
