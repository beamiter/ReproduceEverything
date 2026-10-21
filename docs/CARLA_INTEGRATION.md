# CARLA 图像策略闭环接入

## 当前结论

主路线是**官方CARLA Python API → 独立Python sidecar → Julia CNN策略 → CARLA执行器**。已完成实际相机反馈、训练、验证与消融；结果和限制以[本轮证据](CARLA_RUNTIME_PROOF.md)为准。正常保留测试3/4，黑屏/冻结0/4、打乱3/4，不把低损失或零碰撞当成可靠驾驶。

独立分支`codex/e2e-visual-loop-20261021`，基线及开始时最新master均为`c481e513572b24a908e0a225d5cfa13fe72dcc92`。本轮不发布，不重复触发已有账单阻塞的CI。

## 接口批次的硬件与获取记录（历史）

实际只读核对：Ubuntu22.04.5、Python3.10.12、i9-14900K（32逻辑核），内存125GiB、当时available约93GiB；任务磁盘剩余约94GiB，已用95%。

受限执行环境的`nvidia-smi`失败，**不能据此断言宿主驱动损坏**。在允许读取宿主设备的执行环境复核，RTX4090D正常可见：显存24564MiB、当时free22237MiB，驱动570.153.02；Vulkan枚举到同一NVIDIA离散GPU。没有修改驱动、设备权限、网络、系统设置或重启程序。

选择[CARLA0.9.16官方UE4发行版](https://github.com/carla-simulator/carla/releases/tag/0.9.16)，而非不确定的latest/nightly。官方[0.9.16安装说明](https://carla.readthedocs.io/en/0.9.16/start_quickstart/)覆盖Ubuntu22.04和Python3.10；该页部分命令仍举0.9.15例子，因此下载链接与wheel以实际0.9.16发布元数据为准。

匹配的[官方PyPI wheel](https://pypi.org/project/carla/0.9.16/)为`carla-0.9.16-cp310-cp310-manylinux_2_31_x86_64.whl`，34,199,760字节，SHA256为`52b1f2fafb0655e25954f9f6d1e97c211a4da404217fd1d0094b4b7350737c95`。已在任务外部依赖目录`../carla-client`安装，未改系统/用户Python；真实加载报告client0.9.16、NumPy1.21.5。

服务器包官方地址：`https://downloads.carlasim.com/Linux/CARLA_0.9.16.tar.gz`。仅HEAD查询即返回**403 Forbidden**，未下载大包、未尝试镜像或其他方式绕过。当次只保存了HTTP错误文本，没有响应头/响应体，不能判断403来自源站、代理还是权限层；也没有“只限制HEAD”的证据，未改GET、User-Agent或重试该动作。文档估计安装约20GB，不是0.9.16压缩包/解压峰值的精确测量；当前无法核验Content-Length和实际展开体积，不能给出伪精确磁盘预算。没有下载额外地图。

官方客户端对`127.0.0.1:2000`的真实只读RPC预检在2000ms超时；宿主2000/2001端口没有监听。这是实际缺失服务的证据，不是mock结果。

后续已独立核实[官方0.9.16 Docker发行路线](https://carla.readthedocs.io/en/0.9.16/build_docker/)，并经用户批准使用固定digest镜像。它与上述tar HEAD拒绝分开记录；不重试或绕过tar的拒绝。运行器不会自动下载镜像、安装Docker或改权限。

## 为什么使用sidecar

PythonCall可以从Julia调用Python，但本机没有可用PythonCall/PyCall包缓存，且PythonCall默认可能创建Conda环境。本方案不需要它：Julia使用标准子进程stdio，Python只依赖官方carla wheel与已有NumPy。模型、训练和推理仍是Julia/Flux；进程边界隔离Python ABI、相机回调和Julia自动微分。

主策略输入是`VisualObservation(image,speed)`：原生RGB `[64,40,3]`、Float32 `[0,1]`和明确声明的标量速度。没有位姿、地图、车道线坐标、障碍坐标、ID、时间、种子或teacher控制。CNN是3层卷积+Dense动作头，全部参数可训练，不使用此前几何残差策略。当前任务仅沿当前车道行驶；没有目的地导航命令/路口决策能力。

Python侧地图用于场景spawn与训练端teacher；本轮teacher改为仅采集模式调用的纯追踪/速度控制器，不创建宿主Traffic Manager监听端口。推理不会调用teacher；所有模式仅新建手动控制车辆，从不注册autopilot。CARLA0.9.16连`set_autopilot(False)`也会构造Traffic Manager，因此不对未注册车辆调用它。`carla_observation`不转发frame ID、事件和teacher元数据。checkpoint必须标记`backend="carla"`，入口拒绝旧toy checkpoint。

## 同步、动作和清理合同

- `start_carla`要求调用方声明专用服务`exclusive=true`；若服务器已有同步客户端、车辆或sensor，拒绝接管。不会自动重载地图、杀其他进程或清除其他actor。
- 固定0.05s步长、单前视RGB相机、FOV90°、安装位姿x=1.5m/z=1.6m；CARLA自身车辆动力学。相机启用真实渲染，no-rendering模式显式拒绝。off-screen仍需GPU渲染，不能拿空图像替代。
- `reset(seed,spawn_index,mode)`只重建本会话车辆和相机/碰撞/车道侵入sensor；种子控制晴天光照，实验可显式启用初始横向/朝向扰动，均不转发给策略；`step`施加一次动作，tick一次，再读取同frame ID的相机。旧帧丢弃、未来帧/跳帧/时间倒退/包尺寸错误/截断数据/相机超时均失败。
- 原生控制是`steer[-1,1]`（CARLA符号）、`throttle[0,1]`、`brake[0,1]`，与旧自行车模块的弧度转角/加速度不同。当前包络steer绝对值0.7、steer变化率1.5/s、throttle最高0.6，brake优先于throttle；非有限动作拒绝，Python失效制动后退出并清理。
- Julia对响应有超时；必要时只终止自己创建的sidecar。Python在EOF/CLOSE/异常/SIGTERM时清理自己的actor并恢复原世界设置。只收到`CLOSED`才确认清理完成；RPC失败时必须报告清理未确认。
- teacher采集配对为`image[t],speed[t] -> 在t到t+1转移中执行的控制`，分别保存source/target frame；训练loader要求连续帧。teacher不进入推理输入；保留测试spawn禁止用于训练。
- 评测目前是60m速度积分里程生存任务，不能冒称路线完成。碰撞、车道侵入和超时分别计数；车道侵入不是精确道路边界判定。所有case保留，静止不会成功。真实CARLA验证后仍需完善地图/路线级场景。

## 单命令拥有服务器并运行

先使用已安装的Docker/NVIDIA运行时和匹配的官方client；不接管其他实例。固定镜像需显式下载：

```sh
docker pull carlasim/carla@sha256:aaf1df22702780ece072069e23d03c4879b002ae028c79744b09c4c7ddbae953
```

从仓库根目录，一条命令启动专用offscreen服务、运行真实相机/未训练CNN/执行器反馈演示并退出清理：

```sh
python3 e2e/carla/runtime.py --client-path ../carla-client --output e2e/artifacts/carla-server-proof -- \
  julia --project=e2e e2e/carla_loop_proof.jl --client-path ../carla-client --port 25200 --output e2e/artifacts/carla-first-loop
```

演示使用显式前进偏置的**未训练CNN**，仅证明相机反馈和执行器通路，不能算学会驾驶。实际验证是否完成以证据文档为准。

另一条命令进行有限规模真实数据采集、CNN训练、保留测试与图像消融；输出目录必须为空，避免覆盖已有实验：

```sh
python3 e2e/carla/runtime.py --client-path ../carla-client --output e2e/artifacts/carla-server-experiment -- \
  julia --project=e2e e2e/carla_experiment.jl --client-path ../carla-client --port 25200 --output e2e/artifacts/carla-experiment
```

专用运行器固定场景信号为绿灯，排除与episode长度相关的相位差；不评估交通规则遵守。运行器固定镜像digest、`--pull=never`，仅绑定loopback的25200/25201、GPU0、8CPU、24GiB内存、2GiB共享内存，无目录挂载或privileged。只在自己新建的空服务加载Town01，保存启动/清理日志；SIGTERM或异常会终止自己的客户端并清理自己的容器，不动其他服务。`carla_experiment.jl`固定训练/验证/测试spawn分离、种子分离、初始±0.35m/±4°扰动、相同60m/600步合同；正常、黑屏、打乱、冻结与未训练初始化基线配对，保留失败。

## 独立服务运行入口

以下入口已实际运行；当前完整实验启用多轮恢复采集和训练侧反射，结果见本轮证据。原生64×40相机只是首个小模型的固定输入，不能用此分辨率结论外推高清感知。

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

本轮已在Town01运行这些起点；它们是小规模起点/seed保留任务，道路可能重叠，不能当作跨地图泛化基准。运行时核对map与索引，推理spawn与训练spawn必须分离；所有图像干预使用同样spawn和seed。输出真实相机PPM（不生成占位录像）、ffmpeg可用时MP4、逐case指标TOML和本地Julia checkpoint；加载checkpoint仅限可信同版本文件。

接口测试不需要CARLA服务器：

```sh
python3 -m unittest discover -s e2e/carla -p 'test_*.py'
julia --project=e2e e2e/carla_bridge_test.jl
julia --project=e2e e2e/visual_interface_test.jl
```

testsupport中的道路像素仅验证CNN梯度/控制影响新帧，不进入CARLA运行入口。此前轻量原型的训练与消融结果已移出交付主体；没有把其12/12成绩写成CARLA成绩。

## 接口批次验证记录（历史）

- 完整Julia `e2e/all_tests.jl`：**577/577**，包括原296、既有mask/模拟/合同238、新增CNN16和CARLA传输/数据27，退出0。
- Python `test_sidecar.py`：**9/9**，退出0；覆盖旧帧丢弃、未来帧拒绝、超时、控制包络、二进制RGB、清理失败下的恢复和独占声明。均为单元/codec测试。
- core数值与仓库语法/元数据：**473/473**，退出0。
- 官方wheel实际加载client0.9.16、NumPy1.21.5。Julia正式CLI确实调用官方Python客户端，真实RPC因没有服务器而超时并非零退出；失败输出不回显继承环境。
- 首轮旧E2E测试出现295/296：四场景仅训练8步、Dense/Embedding初始化未固定Task RNG，`follow_steer < lane_steer`不稳定。没有修改模型或降低断言：对该测试显式固定原SEED并给40步预算；未修改的c481基线独立验证同设置loss `0.7728693→0.060664754`、follow `0.12020193 < lane 0.13212441`，最终完整回归通过。

上述接口批次记录不包含当时尚未进行的真实服务器验证；本轮完整实际结果、失败和录像见CARLA_RUNTIME_PROOF.md。未产生新的远端CI运行。

官方依据：[CARLA Python API](https://carla.readthedocs.io/en/0.9.16/python_api/)、[同步与步长](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/)、[传感器](https://carla.readthedocs.io/en/0.9.16/core_sensors/)、[渲染模式](https://carla.readthedocs.io/en/0.9.16/adv_rendering_options/)、[PythonCall默认环境行为](https://juliapy.github.io/PythonCall.jl/stable/pythoncall/)。
