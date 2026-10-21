# CARLA 图像策略实际闭环验证

历史批次说明：本页对应代码后来以`37e366c886635d55668650614e813be646de8f20`发布，文件树与本地`120c13d9…`相同。下文“本批只本地提交”为当时交付状态。后续严格路线实验见[新合同](CARLA_ROUTE_STAGE.md)，旧3/4不满足新路线标准。

本轮已在官方 CARLA0.9.16 / UE4.26.2 中执行 RGB → Julia CNN → VehicleControl → 车辆动力学 → 新 RGB 的闭环，并完成实际数据训练、验证、保留起点测试、图像干预与失效检查。它是单前视低分辨率车道生存研究原型；没有复刻Tesla模型，不能称为FSD能力对齐或真实道路验证。

基线是已发布的`3a5ef6d393f49798d0107e838f6c500dee70553d`，独立任务分支`codex/carla-runtime-20261021`。本批只做本地提交，未推送、未创建PR、未重新触发远端CI。

后续标签审计发现：本页历史采集代码在tick后读取`Vehicle.get_control()`客户端缓存，真实预检首条标签曾是前一帧warmup制动，无法保证与当前动作对齐。因此旧训练集、训练/验证损失不是干净的模仿学习基线；不以旧3/4作为新路线实验的学习性能基线。旧真实闭环录像、未训练通路、参数梯度更新及旧程序下实跑计数仍是历史事实。新路线实验全部重新采集，标签记录tick前提交的有界控制，测量取同frame snapshot；见新合同。

## 真实输入和控制路径

- 官方固定镜像：`carlasim/carla@sha256:aaf1df22702780ece072069e23d03c4879b002ae028c79744b09c4c7ddbae953`。下载后RepoDigests回读一致；压缩层8,642,319,304bytes，Docker报告镜像大小29,453,392,106bytes。
- 客户端为任务目录内官方CPython3.10 CARLA0.9.16 wheel，Julia1.12.6/Flux0.16.10。没有PythonCall/Conda依赖，Python只负责官方API和stdio传输，模型/梯度/训练/推理均在Julia。
- Town01，CARLA自身Model3车辆动力学，前视RGB、FOV90°、相机相对位姿x=1.5m/z=1.6m，原生64×40。MP4为便于查看放大到640×400；没有生成伪造相机张量或播放预录轨迹。
- 模型只读取当前RGB和明确声明的自车速度。位姿、地图、车道坐标、teacher、frame ID、时间、seed和spawn ID都不进入网络。地图纯追踪teacher只在collect模式使用；新车一直手动控制，从不注册autopilot。
- 固定0.05s步长、物理子步0.01s/最多10次。每次施加动作后tick，要求world/camera frame一致且连续；采集配对`image[t],speed[t] → 实际执行到frame[t+1]的控制`。
- 控制包络：原生steer绝对值≤0.7、变化率≤1.5/s、throttle≤0.6、brake优先。错误输入、旧/未来/缺失帧、非有限数据、尺寸错误或超时会失败，不静默补帧。

## 固定实验合同

所有指标均是600步内达到60m速度积分里程，且无碰撞/车道侵入。它不是沿路线完成度；lane-invasion传感器也不是精确道路边界。静止策略会超时，所有失败保留。

训练spawn0–7；验证8、9；保留测试10–13。训练seed基数19001、验证24001、测试29000，每例加episode索引。每次reset固定制动warmup，种子控制晴天光照与初始±0.35m/±4°扰动。训练/验证/测试起点和seed分开；都在Town01，物理道路可能重叠，不能当作跨地图/地理路线泛化。

自有空世界36个信号灯固定绿灯，以免不同episode长度改变配对画面的相位；没有NPC、交通规则/导航/停车/动态障碍评测。正常、黑屏、空间打乱、冻结首帧使用相同测试起点、seed、动力学和终止规则。干预录像记录的是策略实际输入，黑屏/冻结不是原生相机故障录像。

## 通路校验：实际运动而非出生点落地

先在相同seed/spawn制动60步，再运行带明确前进偏置的未训练CNN60步。

| 项目 | 实测 |
|---|---:|
| 制动对照末10步平均速度 | 0m/s |
| CNN末10步平均速度 | 5.13595m/s |
| CNN速度积分里程 | 8.82992m |
| CNN帧范围 | 3379→3439，60次连续反馈 |
| 最大时间步误差 | 约1e-9s |
| 碰撞 / 车道侵入 | 0 / 0 |

这个演示只证明通路，不能当作学会驾驶。两段共122个返回帧；保存60张策略RGB、逐步控制CSV、制动速度CSV及3秒MP4。

## 训练、验证与保留测试

首版：3200训练帧、800验证帧，teacher采集0失败，24epoch损失0.00524757→4.72935e-5，首卷积梯度范数0.227763、权重变化0.381565。但闭环验证0/2，分别17.54m和16.22m车道侵入。该模型/失败录像保留，未消费保留测试集。

第二版只用训练/验证迭代：每个训练spawn四轮独立seed，每轮120步，增加初始恢复阶段覆盖；32个真实采集episode中1个teacher失败，全部保留，共3749帧。训练batch可左右反射真实图像并反向steer标签，速度/drive不变；原始RGB文件未改写。这是训练增强，不是虚构新的相机数据。

第二版24epoch损失0.00304493→9.54329e-5，首卷积梯度0.230665、权重变化0.582760。验证2/2完成60m，无碰撞/侵入/超时；随后冻结模型，才运行保留测试，没有按测试结果继续调参。

| 保留测试模式 | 成功 | 碰撞例 | 车道侵入例 | 超时例 | 平均积分里程 |
|---|---:|---:|---:|---:|---:|
| 正常图像 | 3/4 | 0 | 1 | 0 | 48.95m |
| 黑屏 | 0/4 | 0 | 4 | 0 | 28.27m |
| 打乱像素 | 3/4 | 0 | 1 | 0 | 48.30m |
| 冻结首帧 | 0/4 | 0 | 4 | 0 | 33.73m |
| 未训练初始化 | 0/4 | 0 | 0 | 4 | 每例约0.085m |

正常图像失败例是spawn10/seed29001，在15.44m车道侵入。其余三例达到60m。打乱模式的失败例换为spawn12：正常成功而打乱12.91m侵入；反过来spawn10正常失败、打乱成功。成功数量相同，不能声称已证明可靠空间感知。黑屏/冻结明显恶化与严格输入边界支持策略依赖当前图像，但有效像素退化仍可能驶出车道，需要后续独立安全监督研究。

正常测试每例模型调用中位数0.154–0.552ms，p95为0.612–1.341ms，最大单次29.13ms。仅测Julia策略调用，不含IPC/渲染/执行器；不是端到端实时保证，也没有宣称相对旧版加速。原始逐例延迟保留，不用平均数掩盖峰值。

## 实际失效与回归

- 非有限控制：实际拒绝，清理后新快照中vehicle/sensor总数0，恢复异步世界。
- 实际停止自有RGB传感器：检测缺帧超时，清理后actor0，恢复异步世界。
- 首次失效检查在注入前冷相机5秒超时；改用已验证的20秒初始化预算。另一次检查读取了删除前的客户端actor缓存，修为等待新世界快照后核验；保留失败记录，没有降低断言。
- 完整Julia E2E579/579通过，包含既有网络/因果mask、几何实验、视觉梯度及CARLA传输合同。
- Python单元/codec/资源生命周期23/23在宿主loopback环境通过。受限执行器禁止创建socket，两项网络测试当时未执行；没有把权限错误算作成功。
- core、全仓库Julia语法和元数据475/475通过。真实CARLA结果独立于mock/fixture；这些单元测试不能替代上面的实际运行。

## 已修复的运行缺陷

1. readiness复用启动前失败的client会一直超时，而新client已能回读0.9.16；每次失败重建client，保留真实错误和超时。
2. 连续阶段的端口探针误把TIME_WAIT当活动监听；标准SO_REUSEADDR探针允许已关闭连接，并有实测保证仍拒绝活动监听。
3. 容器自动删除与检查发生竞态；现在先保留退出状态/日志，再按本次UUID所有权和确切CID显式清理，读回确认不存在。
4. actor销毁异常/False不能发CLOSED；保留未确认引用并报告错误，finally仍恢复天气/设置。
5. [官方Vehicle源码](https://github.com/carla-simulator/carla/blob/0.9.16/LibCarla/source/carla/client/Vehicle.cpp)显示`set_autopilot(False)`也先构造TM，其[构造器](https://github.com/carla-simulator/carla/blob/0.9.16/LibCarla/source/carla/trafficmanager/TrafficManager.cpp)可创建服务；移除该多余调用，避免宿主TM监听。
6. 低离线损失不代表可驾驶；验证闭环零成功就停止且不消费测试集，恢复样本覆盖/训练反射解决本次验证失败。

## 复现入口

先准备匹配的官方client和固定镜像，详见[接入说明](CARLA_INTEGRATION.md)。两条独立命令都拥有自己的服务器，结束/异常清理自己的容器；输出目录必须为空。

```sh
python3 e2e/carla/runtime.py --client-path ../carla-client --output e2e/artifacts/carla-server-proof -- \
  julia --project=e2e e2e/carla_loop_proof.jl --client-path ../carla-client --port 25200 --output e2e/artifacts/carla-first-loop

python3 e2e/carla/runtime.py --client-path ../carla-client --output e2e/artifacts/carla-server-experiment -- \
  julia --project=e2e e2e/carla_experiment.jl --client-path ../carla-client --port 25200 --output e2e/artifacts/carla-experiment

python3 e2e/carla/runtime.py --client-path ../carla-client --output e2e/artifacts/carla-server-failures -- \
  python3 e2e/carla/check_live_failures.py --client-path ../carla-client --port 25200 --output e2e/artifacts/carla-live-failures.json
```

本机实际使用`JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia`、`JULIA_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`，Julia完整路径见任务交付报告；实验environment目录保留Project/Manifest，checkpoint仅加载可信同版本文件。

本次原始证据保存在仓库相邻的`../carla-runtime-evidence/`：`first-loop/`、`experiment/`（首版失败）、`experiment-recovery-v2/`（最终模型/所有模式）、`live-failures.json`、`FINAL_METRICS.json`、逐次服务器启动与清理记录。大文件和本机路径不写入Git；最终完整本地SHA和文件校验见任务交付报告。

[官方Docker发行](https://carla.readthedocs.io/en/0.9.16/build_docker/)、[Python API](https://carla.readthedocs.io/en/0.9.16/python_api/)、[同步与时间步](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/)是本轮版本依据。没有改驱动/daemon/权限/防火墙、安装系统服务、接管其他实例或实车部署。镜像首次传输中断时先确认旧PID/会话/网络流均消失，再从6.31GB缓存续传同一官方digest；没有并发拉取或绕过tar403。镜像缓存保留以复现，未prune其他数据。
