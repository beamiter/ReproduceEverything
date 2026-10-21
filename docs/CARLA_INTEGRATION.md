# CARLA 图像策略闭环接入（真实运行尚阻塞）

## 当前结论

主路线已切换为**官方CARLA Python API → 独立Python sidecar → Julia CNN策略 → CARLA执行器**。代码、协议和失败测试可运行；**没有CARLA服务器、没有收到真实CARLA相机帧、没有CARLA训练/闭环成功率或录像**。测试fixture与此前轻量道路原型不能替代这些结论。

独立分支`codex/e2e-visual-loop-20261021`，基线及开始时最新master均为`c481e513572b24a908e0a225d5cfa13fe72dcc92`。本轮不发布，不重复触发已有账单阻塞的CI。

## 硬件、版本与获取阻塞

实际只读核对：Ubuntu22.04.5、Python3.10.12、i9-14900K（32逻辑核），内存125GiB、当时available约93GiB；任务磁盘剩余约94GiB，已用95%。

受限执行环境的`nvidia-smi`失败，**不能据此断言宿主驱动损坏**。在允许读取宿主设备的执行环境复核，RTX4090D正常可见：显存24564MiB、当时free22237MiB，驱动570.153.02；Vulkan枚举到同一NVIDIA离散GPU。没有修改驱动、设备权限、网络、系统设置或重启程序。

选择[CARLA0.9.16官方UE4发行版](https://github.com/carla-simulator/carla/releases/tag/0.9.16)，而非不确定的latest/nightly。官方[0.9.16安装说明](https://carla.readthedocs.io/en/0.9.16/start_quickstart/)覆盖Ubuntu22.04和Python3.10；该页部分命令仍举0.9.15例子，因此下载链接与wheel以实际0.9.16发布元数据为准。

匹配的[官方PyPI wheel](https://pypi.org/project/carla/0.9.16/)为`carla-0.9.16-cp310-cp310-manylinux_2_31_x86_64.whl`，34,199,760字节，SHA256为`52b1f2fafb0655e25954f9f6d1e97c211a4da404217fd1d0094b4b7350737c95`。已在任务外部依赖目录`../carla-client`安装，未改系统/用户Python；真实加载报告client0.9.16、NumPy1.21.5。

服务器包官方地址：`https://downloads.carlasim.com/Linux/CARLA_0.9.16.tar.gz`。仅HEAD查询即返回**403 Forbidden**，未下载大包、未尝试镜像或其他方式绕过。当次只保存了HTTP错误文本，没有响应头/响应体，不能判断403来自源站、代理还是权限层；也没有“只限制HEAD”的证据，未改GET、User-Agent或重试该动作。文档估计安装约20GB，不是0.9.16压缩包/解压峰值的精确测量；当前无法核验Content-Length和实际展开体积，不能给出伪精确磁盘预算。没有下载额外地图。

官方客户端对`127.0.0.1:2000`的真实只读RPC预检在2000ms超时；宿主2000/2001端口没有监听。这是实际缺失服务的证据，不是mock结果。

**最小解除步骤**：提供可读取的官方0.9.16包本地路径或已经解压的`CarlaUE4.sh`目录；核验大小/展开预算后，在能访问宿主GPU的执行环境启动专用CARLA服务。无需改驱动。包来源/权限问题解决前不继续大型下载。

## 为什么使用sidecar

PythonCall可以从Julia调用Python，但本机没有可用PythonCall/PyCall包缓存，且PythonCall默认可能创建Conda环境。本方案不需要它：Julia使用标准子进程stdio，Python只依赖官方carla wheel与已有NumPy。模型、训练和推理仍是Julia/Flux；进程边界隔离Python ABI、相机回调和Julia自动微分。

主策略输入是`VisualObservation(image,speed)`：原生RGB `[64,40,3]`、Float32 `[0,1]`和明确声明的标量速度。没有位姿、地图、车道线坐标、障碍坐标、ID、时间、种子或teacher控制。CNN是3层卷积+Dense动作头，全部参数可训练，不使用此前几何残差策略。当前任务仅沿当前车道行驶；没有目的地导航命令/路口决策能力。

Python侧地图只用于spawn，Traffic Manager只用于采集teacher；推理显式关闭autopilot。`carla_observation`不转发frame ID、事件和teacher元数据。checkpoint必须标记`backend="carla"`，入口拒绝旧toy checkpoint。

## 同步、动作和清理合同

- `start_carla`要求调用方声明专用服务`exclusive=true`；若服务器已有同步客户端、车辆或sensor，拒绝接管。不会自动重载地图、杀其他进程或清除其他actor。
- 固定0.05s步长、单前视RGB相机、FOV90°、安装位姿x=1.5m/z=1.6m；CARLA自身车辆动力学。相机启用真实渲染，no-rendering模式显式拒绝。off-screen仍需GPU渲染，不能拿空图像替代。
- `reset(seed,spawn_index,mode)`只重建本会话车辆和相机/碰撞/车道侵入sensor；`step`施加一次动作，tick一次，再读取同frame ID的相机。旧帧丢弃、未来帧/跳帧/时间倒退/包尺寸错误/截断数据/相机超时均失败。
- 原生控制是`steer[-1,1]`（CARLA符号）、`throttle[0,1]`、`brake[0,1]`，与旧自行车模块的弧度转角/加速度不同。当前包络steer绝对值0.7、steer变化率1.5/s、throttle最高0.6，brake优先于throttle；非有限动作拒绝，Python失效制动后退出并清理。
- Julia对响应有超时；必要时只终止自己创建的sidecar。Python在EOF/CLOSE/异常/SIGTERM时清理自己的actor并恢复原世界设置。只收到`CLOSED`才确认清理完成；RPC失败时必须报告清理未确认。
- teacher采集配对为`image[t],speed[t] -> 在t到t+1转移中执行的控制`，分别保存source/target frame；训练loader要求连续帧。teacher不进入推理输入；保留测试spawn禁止用于训练。
- 评测目前是60m速度积分里程生存任务，不能冒称路线完成。碰撞、车道侵入和超时分别计数；车道侵入不是精确道路边界判定。所有case保留，静止不会成功。真实CARLA验证后仍需完善地图/路线级场景。

## 运行入口

以下为实现好的入口，**真实服务启动、采集、训练、闭环和录像尚未验证**。原生64×40相机只是首个小模型的固定输入，不能用此分辨率结论外推高清感知。

客户端按匹配Python安装到任务目录（本机已完成，不需再次执行）：

```sh
python3 -m pip install --target ../carla-client --no-deps --require-hashes -r e2e/carla/requirements-client-cp310.txt
```

在专用GPU执行环境启动已解压服务；不要连接用户正在使用的其他服务：

```sh
cd /path/to/official/CARLA_0.9.16
./CarlaUE4.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000
```

从仓库根目录，一条命令执行真实API版本预检：

```sh
julia --project=e2e e2e/run_carla.jl --mode preflight --client-path ../carla-client
```

采集teacher数据、训练全部CNN参数，然后加载CARLA checkpoint执行图像闭环与三种消融：

```sh
julia --project=e2e e2e/run_carla.jl --mode collect --client-path ../carla-client --exclusive --map Town01 --split train --spawns 0,1,2,3 --output e2e/artifacts/carla-data
julia --project=e2e e2e/run_carla.jl --mode train --data e2e/artifacts/carla-data --output e2e/artifacts/carla-model
julia --project=e2e e2e/run_carla.jl --client-path ../carla-client --exclusive --map Town01 --checkpoint e2e/artifacts/carla-model/policy.jls --spawns 10,11,12,13 --output e2e/artifacts/carla-eval
```

这些spawn是候选模板，尚未在真实地图勘验，不是已验证基准。运行时核对map与索引，推理spawn与训练spawn必须分离；所有图像干预使用同样spawn和seed。输出真实相机PPM（不生成占位录像）、ffmpeg可用时MP4、逐case指标TOML和本地Julia checkpoint；加载checkpoint仅限可信同版本文件。

接口测试不需要CARLA服务器：

```sh
python3 -m unittest discover -s e2e/carla -p 'test_*.py'
julia --project=e2e e2e/carla_bridge_test.jl
julia --project=e2e e2e/visual_interface_test.jl
```

testsupport中的道路像素仅验证CNN梯度/控制影响新帧，不进入CARLA运行入口。此前轻量原型的训练与消融结果已移出交付主体；没有把其12/12成绩写成CARLA成绩。

## 实际验证记录

- 完整Julia `e2e/all_tests.jl`：**577/577**，包括原296、既有mask/模拟/合同238、新增CNN16和CARLA传输/数据27，退出0。
- Python `test_sidecar.py`：**9/9**，退出0；覆盖旧帧丢弃、未来帧拒绝、超时、控制包络、二进制RGB、清理失败下的恢复和独占声明。均为单元/codec测试。
- core数值与仓库语法/元数据：**473/473**，退出0。
- 官方wheel实际加载client0.9.16、NumPy1.21.5。Julia正式CLI确实调用官方Python客户端，真实RPC因没有服务器而超时并非零退出；失败输出不回显继承环境。
- 首轮旧E2E测试出现295/296：四场景仅训练8步、Dense/Embedding初始化未固定Task RNG，`follow_steer < lane_steer`不稳定。没有修改模型或降低断言：对该测试显式固定原SEED并给40步预算；未修改的c481基线独立验证同设置loss `0.7728693→0.060664754`、follow `0.12020193 < lane 0.13212441`，最终完整回归通过。

这些结果不包含真实CARLA服务器、传感器、动力学执行、训练数据、闭环、消融或录像验证。未产生新的远端CI运行。

官方依据：[CARLA Python API](https://carla.readthedocs.io/en/0.9.16/python_api/)、[同步与步长](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/)、[传感器](https://carla.readthedocs.io/en/0.9.16/core_sensors/)、[渲染模式](https://carla.readthedocs.io/en/0.9.16/adv_rendering_options/)、[PythonCall默认环境行为](https://juliapy.github.io/PythonCall.jl/stable/pythoncall/)。
