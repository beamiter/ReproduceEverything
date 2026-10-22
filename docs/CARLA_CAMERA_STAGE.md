# 相机重复性与完整配对条件审计

基线59267fd5d8417303abbf9078372186412252ecc7，独立分支codex/carla-camera-repeatability-20261022。执行器、GPU/磁盘、无重复任务已实际检查。旧反馈阶段的数据、模型、视频和评分全部保留；本轮不训练、不换策略、不运行保留、不推送或上传，只本地提交。

## 先验检查和官方依据

旧配对仅记录二维路线/横偏/航向/速度，未保存完整车体/相机3D姿态、全量天气、相机属性或原始BGRA，因此不能补写这些条件为已相同。旧图像上部0:12行MSE左.004542、右.001430；底部32:40行分别.000003692/.000000502，接触图可见云层/树木附近变化，尚不能定为渲染bug。

[官方0.9.16 RGB说明](https://carla.readthedocs.io/en/0.9.16/ref_sensors/#rgb-camera)列出默认后处理中的噪声/曝光等效果；[同步说明](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/#using-synchronous-mode)提示GPU相机到达可能延迟，应按帧同步；[SensorData API](https://carla.readthedocs.io/en/0.9.16/python_api/#carla.SensorData)定义测量时刻的transform/frame/timestamp。文档没有承诺RGB逐像素确定性。

实际官方镜像/SDK0.9.16只读探针确认RGB有45属性，enable_postprocess_effects=true且可修改、exposure_mode=histogram、sensor_tick=0、motion_blur_intensity约.45。原始天气wind=30、precipitation_deposits=40等字段未被旧seed配方改写。探针原始值本地保存，不假设不存在的随机种子或UE控制台开关。

## 运行前冻结的有限诊断

2×2因子设计：baseline、cloudless（仅cloudiness=0）、no_postprocess（仅enable_postprocess_effects=false）、cloudless_no_postprocess。只解释单因素边：baseline↔cloudless、baseline↔no_postprocess、cloudless↔组合、no_postprocess↔组合；不把baseline↔组合归为一个独立效果。后处理flag本身控制一组效果，不能据此归因其中某一项。

左右训练road13 center，复用上一失败normal的seed420001/420002和前40个请求，3个重复，共24例、每例最多40动作。每次实时推进CARLA、重新生成相机像素，Julia模型只作影子推理，不执行模型新动作，不用静态图像回放冒充实时驾驶。预定Gray顺序轮换，保持每个相邻配置只改变一个因素：第1重复baseline/cloudless/组合/no_postprocess，第2反序，第3cloudless/baseline/no_postprocess/组合；左右次序交替。不得根据结果继续搜索配置或增加重复。

模型固定上一raw checkpoint a85c01bb946b36534ab976aa99337840e41a2612d45e920485bba313eb8dfe94，输入始终新RGB、实测速度、导航2。云量与相机效果改变仅为明确标记的诊断条件，不替换正式视觉评测，不计驾驶能力提升。物理模型/动作/图像尺寸64×40/FOV90/dt=.05/Epic/28次暖机捕获保持一致。

每次保存完整车体location/rotation、线/角速度/加速度、相机测量world transform及snapshot/RPC transform、车体×名义外参矩阵、全量天气/相机/车辆属性、世界设置、动态actor清单、冻结灯状态、image/world帧号及模拟/平台/接收时钟、队列丢弃/积压、暖机序号。BGRA原始传感器buffer、独立RGB解码、传输后的Julia Float32输入分别hash；原始buffer已含CARLA相机效果，不声称是线性无后处理传感器。

观察匹配门槛：对应控制/暖机数/全量声明属性及天气相同（跨配置仅允许预定因素不同）；车体与测量相机位置差≤1e-5m、角度≤1e-4°、速度差≤1e-5；image与world帧一致、时间差≤1e-6s，相对时间序列一致，队列无future/drop，stale逐条报告。actor ID和绝对世界时间天然不同，不当作完整隐藏场景相同；相机自适应/材质动画等未暴露状态仍列未知。

严格像素重复：同配置/同侧3重复的3个配对，全部40源RGB及BGRA hash相同且观察匹配。近似重复另预定义为每个配对均满足RGB[0,1] MSE≤1e-5、99百分位绝对8bit差≤2DN、策略steer/drive每分量平均差≤.005且最大≤.02。近似门槛仅数值诊断，不是驾驶安全门槛；失败不能事后放宽为成功。报告上0:12、中12:32、下32:40固定区域差异、改变像素比例及动作差。

预算：只读探针1个任务容器、24例诊断1个容器、既有5项失效检查1个容器；训练0、新保留0。只用已装官方镜像、loopback25200/1、磁盘≥40GiB，结束释放。不能达到逐像素一致则量化残差并收尾，不无限扩大实验。相邻carla-camera-evidence保存执行前源码/合同/模型/SDK探针SHA。


## 实际结果：重复性门槛未通过

冻结合同SHA256为`981d697256814ca868fa82fc653f34abea8262636d149b6e53addec76172948a`。24/24例各执行40个录制控制请求，保存1632次真实传感器捕获（含28次暖机/例）、960张实际网络源图像；没有模型训练或新保留集评估。右侧40步到达旧失败终止条件，左侧40步为截断前缀；两者均不算本轮视觉驾驶成功。策略只做影子推理，本轮不报告驾驶成功率提升。

同配置的24个重复配对全部通过记录条件检查：车辆完整XYZ/pitch/yaw/roll、测量相机、RPC与snapshot相机姿态、spectator姿态、线/角速度、加速度、暖机轨迹、请求与实际控制最大差均为0；记录的天气、世界设置、相机属性、车辆属性/物理参数一致。未发现外部车辆/行人；信号灯冻结为绿。24条跨配置单因素边也核验了仅声明的cloudiness或postprocess属性变化。

所有1632次捕获image/world帧一致，时间戳误差0，相对模拟时间序列差0；stale=0、queue drop=0。相机测量位置与车体×名义外参位置的最大残差约1.24e-6m。上述结果不支持本批数据存在传感器队列错配、二维轨迹背后的3D姿态变化或控制提交不同。

但绝对模拟/平台时钟不同，且同一CARLA进程未重载世界。引擎内部天空、植被、曝光/渲染历史未被完整控制；`strict_full_scene_equivalence=false`，不能声称完整场景完全相同。actor类型与根姿态也不代表植被材质/动画内部状态相同。

下表MSE是三个40帧重复配对的均值，P99是三个配对中的最大值，动作是tanh后、静态限幅前的steer/drive两个网络输出中最坏分量差。每行严格/近似门槛均失败；8行共960个对应帧比较，RGB和BGRA hash相同数均为0。

| 诊断配置 | 侧向 | RGB MSE | 最大P99差/DN | 最坏平均动作差 | 最大动作差 | 严格/近似 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| baseline | 左 | .00131608 | 40 | .0504421 | .0921520 | 失败/失败 |
| baseline | 右 | .000758092 | 41 | .0171831 | .0396971 | 失败/失败 |
| cloudless | 左 | .00102971 | 40 | .0200551 | .0759959 | 失败/失败 |
| cloudless | 右 | .000170006 | 15 | .00879219 | .0208811 | 失败/失败 |
| no_postprocess | 左 | .00266791 | 9 | .0203380 | .0564330 | 失败/失败 |
| no_postprocess | 右 | .00235159 | 5 | .0184636 | .0830557 | 失败/失败 |
| cloudless_no_postprocess | 左 | .00298379 | 9 | .0225316 | .0549692 | 失败/失败 |
| cloudless_no_postprocess | 右 | .00245695 | 5 | .0226107 | .0706196 | 失败/失败 |

baseline左右上部0:12行MSE分别.00357338/.00219082，底部32:40行为.000003402/.000000532；固定条带不是语义分割区域。接触图可见天空/云和树木轮廓变化。cloudless的重复MSE较baseline降低约22%/78%，但没有达标；只有两个seed、每条件三次，绝对时钟/引擎状态仍混杂，不据此识别唯一渲染机制。

关闭后处理使P99下降，却使MSE更大。该条件图像出现亮白天空、深色树木/道路，少量高幅边缘变化贡献约99.86%（左）/99.97%（右）的平方差能量（按最大1%的通道样本统计）。这是明显图像域变化，不能挑选单一统计量宣称相机稳定或驾驶改善。风速30始终未改变；[官方天气API](https://carla.readthedocs.io/en/0.9.16/python_api/#carla.WeatherParameters)提及风影响叶片，但本轮没有风速干预，不能把树木轮廓变化归结为已证明的风致根因。

原始BGRA→独立RGB解码、Julia PPM字节和Float32输入hash的1632/960帧链路均核验；变化已在BGRA缓冲区存在。另将960张已记录图像以相同速度/导航重新输入冻结模型，960/960个限幅后影子动作完全一致，原始输出CSV十进制回读最大误差2.94e-8。因此可以排除本批记录中的解码/传输变化和固定输入下推理不一致；这不保证完整引擎场景可重复，也未证明学习失败只有一个原因。

## 代码、回归和边界

`sidecar.py`只提取原天气配方/相机蓝图的扩展点，增加默认空的采集钩子及队列统计；默认随机数消费顺序和仅设置四个原有相机参数均有测试，正式默认相机效果和天气不变。诊断sidecar独立记录原始缓冲区、完整3D与时钟；`camera_experiment.py`冻结计划和执行前91份源码，有限运行24例；`analyze_camera.py`与`replay_carla_camera.jl`提供无CARLA的只读核验，不把静态重放计为仿真闭环。

本次本地711项回归通过：core504、相关Julia传输/路线/恢复等138、相机CLI7、Python62；真实CARLA失效检查5/5通过（非有限动作、缺失相机、推理模式禁止训练rollout/teacher信息、虚拟历史查询不推进世界）。Python两项loopback测试在受限执行器中曾因socket权限失败，获准在宿主同一代码运行后62/62通过，失败日志保留。没有重跑神经E2E594、embedding、diffusion或Julia1.10；新增CI依赖声明和CLI检查尚未在远端执行，本轮未推送/触发CI。

24段录像均通过ffprobe的40帧/H264核验，仅本地保存。全部三只任务容器已删除、25200/25201无监听、任务原生进程不再存在；清理后磁盘约64.2GiB、GPU空闲22234MiB。9份旧清单的28630项文件hash均保持不变，成功单道路9/9模型和本轮冻结raw模型未被替换，没有新checkpoint。

结论是**没有建立达到冻结门槛的视觉重复对照**，同时已把变化定位在解码前的传感器像素层。尚需将世界/渲染历史或植被动态等因素分别做有限干预，才可能进一步识别来源；不能把本批相关性写成确定的CARLA渲染bug。按原预算停止，当前无未解决的执行/权限阻塞。

## 本地复现

需要已有官方0.9.16镜像/匹配wheel、Julia e2e环境、ffmpeg/ffprobe以及本地冻结模型和旧录制控制证据；不自动下载模型、数据或大镜像。Python相机分析依赖在`e2e/carla/requirements-camera.txt`，CARLA wheel仍分开存放。路径从仓库根目录起算，输出必须是新目录。

```bash
# 先由任务runtime提供本机25200端口服务器，读取实际支持的属性。
python3 e2e/carla/runtime.py --client-path ../carla-client --map Town01 --quality Epic --output ../camera-probe-new -- \
  python3 e2e/carla/camera_probe.py --client-path ../carla-client --output ../camera-probe-new.json

# 一条有限实验命令：5项失效检查，然后24个新相机/录制控制诊断。
python3 e2e/carla/camera_experiment.py --client-path ../carla-client \
  --checkpoint ../carla-spatial-evidence/run-v1/raw/policy.jls \
  --catalog ../carla-feedback-evidence/run-v1/catalog.json \
  --reference ../carla-feedback-evidence/run-v1/episodes \
  --probe ../camera-probe-new.json --output ../camera-run-new

# 已有数据的只读核验，不启动CARLA、不训练、不执行控制。
python3 e2e/carla/analyze_camera.py --run ../carla-camera-evidence/run-v1 --output ../camera-analysis-new
julia --startup-file=no --project=e2e e2e/replay_carla_camera.jl \
  --checkpoint ../carla-spatial-evidence/run-v1/raw/policy.jls \
  --run ../carla-camera-evidence/run-v1 --output ../camera-policy-replay-new.toml
```

本次原始证据位于相邻`carla-camera-evidence/`：`METRICS.json`含24个重复配对/24条单因素边明细，`run-v1/contract.json`与`environment/source/`保存冻结设计及实际执行源码；`policy-replay.toml`、`video-validation.json`、`test-summary.json`、`final-resources.json`和`previous-evidence-audit.json`保存推理、录像、回归、清理与旧文件保护证据。仓库只提交工具/测试/文档，不含这些原始数据、权重或录像。
