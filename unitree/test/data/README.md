# 独立参考数据

参考来自 Unitree RL Gym [提交 276801e](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) 的 `deploy/deploy_mujoco/deploy_mujoco.py`。采集环境为 Linux x86-64、Python 3.12、PyTorch 2.8.0+cpu、NumPy 2.5.5、MuJoCo 3.3.7，PyTorch 使用 1 个计算线程。Julia 测试只读取预存结果。

## 采集方法

1. 每款机器人分别使用原 YAML、XML、网格和 TorchScript 策略。在 CPU 上用 `torch.jit.load` 载入原文件，启用 `torch.inference_mode()`。每条序列从全新的策略和 MuJoCo 数据开始。
2. 保留部署脚本的重力投影、PD、常量初始化及每个物理步的运算，去掉图形窗口、墙钟限时和睡眠。以固定步数推进。10 个物理步后记录首个策略帧，后续同样间隔 10 步。
3. 对 [reference.zip](reference.zip)，用 [四段指令](../../examples/commands.json) 依次替换 `cmd`，每段 40 帧，段间保留历史。每次推理后保存 MuJoCo 状态、当次观测、原始动作、新目标与 LSTM 缓冲区。以新目标和刚记录的状态额外调用一次官方 `pd_control`，记录下一物理步的力矩，不推进仿真。
4. 对 [upstream.json](upstream.json)，重新初始化，保持 YAML 的 `cmd_init`，各自执行 30,000 个物理步。在第 1、10、100、500、3,000 个策略帧记录位置、最低高度、原始状态和动作。Julia 闭环独立推进，未向其回填这些参考值。

## 归档格式

`reference.zip` 为普通 ZIP，每款机器人一个目录。每个条目含 160 帧按时间排列的小端原始数值，帧内连续存储各维分量。Julia 按「特征数 × 160」重排。设关节数为 n。

| 文件 | 每帧长度 | 类型 |
| --- | ---: | --- |
| qpos / qvel | 7+n / 6+n | Float64 |
| cmd / obs | 3 / 11+3n | Float32 |
| action / target | n / n | Float32 |
| hidden / cell | 64 / 64 | Float32 |
| tau | n | Float64 |

`scripts/verify.jl` 分开比较三条路径。第一条直接用官方观测，检查连续网络前向和内部记忆。第二条给定官方物理状态和上一动作，分别验证观测、目标和力矩。第三条给定官方物理状态，由 Julia 反馈自己的上一动作，字段以 `feedback_` 开头，`target` 是该路径的关节目标。这里的动作反馈与循线实验的偏航控制互相独立。
