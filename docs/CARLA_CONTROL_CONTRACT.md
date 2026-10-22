# 弯道监督与执行器契约诊断

基线f3cf3fd0862f794cdc4d840f4c8a9e108397dd61，独立分支codex/carla-control-contract-20261021。本轮仅本地提交，视频/模型/数据仅本地，成功单道路checkpoint和所有保留证据不变。

## 执行前方案与预算

现有teacher先算几何期望转向，再按previous_steer与1.5/s限速，旧标签是该限速建议；teacher执行时它等于实际提交，DAgger时它只是建议，实际状态由learner命令推进。此次区分raw desired、静态幅值限制后的desired、基于实际上次控制的rate-limited recommendation、实际提交动作。上次控制指本客户端收到batch确认的命令账本，不冒称测量的轮胎物理角度。

先做纯函数与协议测试，旧LABEL/STEP默认行为必须保持。新增信息查询只collect模式可用，禁止推理取teacher数据；虚拟previous查询不改控制器账本、不提交动作、不tick。固定开发道路1/2直道、13左右车道（4路线/3物理道路），teacher及冻结road-model1 learner各一次、最多100step，共8episode。种子340001–340004，同路线同天气。每20step在同一当前图像上只查询previous=-.3/0/.3的反事实建议，记录前后frame、raw/desired、实际previous和账本；它是控制器记忆反事实，不证明两条物理历史能产生逐像素相同图像。原生状态中的限幅频率与目标差另外统计，不预设根因。

只有反事实在至少两个弯道案例产生≥.1转向建议跨度、raw/静态desired保持不变，且至少20%的真实弯道learner帧desired与有记忆建议差≥.05，才测试最小改进：让监督目标预测静态desired，速率限制仅由执行器负责。两臂均保留RGB64×40、实测地速、导航2，不加真值、控制历史或模型容量；这只去除一个明确的标签历史依赖，不证明视觉可观测性充分。raw teacher仍依赖训练/评估几何及路线进度上下文。

旧图像没有raw desired记录，不能反推饱和标签伪造真值。必要时从原训练道路与扰动重新采集双标签：30个teacher episode最多300step，种子320001–320030，teacher须全部成功；同一冻结road-model1执行一次12episode×100step DAgger，种子321001–321012，失败全部保留。不据新模型反馈追加采集。训练总原生帧最多9000。每帧记录obs_t、两个建议目标、实际previous与executed动作、obs_t+1和原始RGB SHA。

最多两个训练臂各16epoch、lr=.0003、seed46201，从相同冻结road-model1初始化；原CNN、全局曝光增强、无颜色/镜像增强。所有采集帧每epoch完整经过（不做有放回重采样），相同shuffle/批次/曝光张量，唯一差别为steer监督：rate-limited recommendation对照与static desired候选；驱动目标相同。没有验证后训练。

固定既有验证道路10/20/14六case、全新天气种子350001–350006，各最多600step。原模型正常6、限速标签control正常6、desired候选正常/黑屏/冻结/空间打乱/speed-only/固定控制36，总48。保留严格路线、目标姿态、恢复、压线、碰撞与走廊门槛。候选需正常≥4/6、各直/左/右至少1、零碰撞，成功数比匹配control和每种消融/简单基线都至少多2，才称本任务有监督契约收益；仅降低拟合误差不算。本轮新保留测试预算0，无论结果不运行或改写旧测试。

官方CARLA0.9.16/Epic、Model3、dt=.05、空交通/全绿灯，仅本任务loopback25200/1。盘余最低40GiB；不下载、付费或改系统安全设置。最后执行真实NaN、缺相机、推理ROLL和teacher信息拒绝、反事实不tick检查及相关回归，清理本任务容器/进程/端口。精确合同与源码在执行前写入相邻carla-control-evidence。若门槛未触发或模型失败，按预算停止并如实交付。


## 实际诊断与数据契约

正式run-v1合同SHA256：3a01a0fa3f174d0aa69602a922446b44eb044931efb376daaf7c29c549b340cc。8/8个原生诊断episode共722帧，111次虚拟历史查询（37个当前状态）。当前RGB固定、world frame不变、raw/static desired与实际账本不变时，两弯案例的限幅建议均会随previous=-.3/0/.3改变。这是控制器记忆反事实，不是两条物理历史逐像素相同的证明。

真实弯道learner为122帧，desired与recommendation差≥.05者31帧（25.41%），超过冻结20%门槛。影响集中左弯31/43（72.09%），右弯0/79；左弯均值差.10199，右弯.00555。所以该依赖不能单独解释右弯失败，未预设根因。实际8204个观测键（诊断722+训练7482）全部不同，没有找到真实同图/同速度/同导航的冲突标签；没有重复键不能证明输入充分可观测。

新增collect-only LABEL_INFO协议返回raw teacher、静态desired、根据实际previous的限幅recommendation、previous_used/actual、已确认提交账本和frame/路线上下文。推理模式真实拒绝查询。旧LABEL仍返回限幅建议，STEP仍按相同限制执行。原生开发teacher前400帧转向/几何与旧记录在1e-6内一致，未使用保留集验证默认兼容性。actual/executed指batch确认的命令，不是测得的物理轮角。

双标签采集teacher30/30目标成功，6460帧；一次冻结learner DAgger12episode、1022帧，8例到100step采集horizon、4例安全终止，全部保留。教师动作在obs_t查询，下一帧由teacher或明确记录的learner请求推进，raw/static/recommendation/requested/executed不混用。teacher中22帧目标差>1e-6（3帧≥.05），DAgger中445帧>1e-6（289帧≥.05）；合计467/7482帧目标不同、292/7482差≥.05，改进只影响部分样本。驱动标签完全相同。

两臂均原RGB/速度/导航、原CNN、相同road-model1初始化，16epoch、lr=.0003、seed46201、全量每epoch过一遍。1872个批次的样本索引/曝光张量SHA完全相同。CNN首梯度/卷积权重L2变化为限幅标签control .013089/.126005，desired .025969/.123563。loss各自.00056099→.00009907、.00172868→.00014051，标签不同，不能跨目标用loss判驾驶好坏。

## 一次新种子验证：未通过

验证道路仍10/20/14，种子350001–350006，48/48真实episode执行，所有失败保留。每个模式直道/左右弯各2。

| 模型/模式 | 成功 | 直道 | 左弯 | 右弯 | 安全失败/超时 |
|---|---:|---:|---:|---:|---|
| 原冻结road-model1 | 0/6 | 0/2 | 0/2 | 0/2 | 6/0 |
| 限幅标签control | 1/6 | 1/2 | 0/2 | 0/2 | 5/0 |
| static desired候选 | 1/6 | 1/2 | 0/2 | 0/2 | 5/0 |
| desired黑屏 | 0/6 | 0/2 | 0/2 | 0/2 | 6/0 |
| desired冻结 | 0/6 | 0/2 | 0/2 | 0/2 | 6/0 |
| desired打乱 | 0/6 | 0/2 | 0/2 | 0/2 | 6/0 |
| speed-only | 1/6 | 1/2 | 0/2 | 0/2 | 5/0 |
| 固定控制 | 0/6 | 0/2 | 0/2 | 0/2 | 5/1 |

两个CNN都只成功于同一直道offset案例，相关消融与简单控制在该例失败，是该例视觉恢复的局部证据；不是desired监督相对control的收益，也未满足预设总体视觉收益/泛化门槛。speed-only成功于center另一例。两个弯均失败，原/control/desired平均路线进度.302/.529/.354；desired较低的平均RMS横偏不能掩盖更早终止。48例42例压线、44安全失败、1超时；接触碰撞均0不等于安全能力。

4219张验证观测SHA与trace一致，其中2455帧实际调用CNN，其余简单控制。48段64×40输入放大显示的H264录像逐段解码/帧数检查通过；黑屏等录像为干预后策略输入。没有验证后拟合、改目标门槛或新保留评测，不替换成功单道路模型。不同阶段天气种子不作为配对对照。

NN调用只计策略函数，desired正常逐例median .514–.773ms、p95 .976–1.680ms；control median .160–.593ms、p95 .273–1.731ms，首编译最慢约1.04–1.05秒。不是受控速度对比，不含相机/IPC/渲染，不称提速或完整实时性能。归一化转向率最高约1.5/s为既有执行器限幅，舒适性无通过证据。

## 离线读取加固与检查

验证后审查发现Julia独立loader原只核对逐行公式，跨行链由外层Python审计负责。新增独立检查episode、从reset零账本开始、前一executed==下一previous、连续frame、teacher raw request的一致性；拒绝局部自洽但链错误/缺帧/错episode数据。增加合成格式fixture验证，不冒充CARLA图像或成绩。同时保留Python旧零速率锁定行为，拒绝非有限/越界history及负速率。新检查不改变有效数据的标签或默认1.5/s动作。

全部7482真实训练帧通过加固读取，两臂输入及驱动标签一致；与执行时归档loader的图像/速度/指令/两种标签张量SHA逐项相同。没有因此重训或重评。精确执行源码在run-v1/environment/source；当前仅文档、离线校验/测试与零速率边界兼容修复有差异，差异与哈希在final-source-audit.json/postrun-hardening.patch。

本地回归E2E594、legacy恢复/道路/颜色合同27、control19、core490、Python49，共1179项通过。真实NaN、缺失相机、推理ROLL/teacher信息拒绝、虚拟历史不tick5/5通过，每次actors0/async恢复。7个本任务CID均已移除、25200/1无监听、无任务进程。16:21:34UTC盘余69,060,489,216bytes、GPU空闲22,227MiB；其他GPU活动不归本任务清理。未触发新CI或发布。

## 复现与未验证边界

仓库根目录，已有官方镜像/客户端与可信旧road checkpoint，输出须为空：

```sh
JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 python3 e2e/carla/control_experiment.py --client-path ../carla-client --road-evidence ../carla-road-evidence --output ../carla-control-evidence/reproduce --julia /home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
```

命令本轮未再次执行；按同一触发门槛决定是否采双标签和训练。归档源可精确重建实际执行版本；当前加固不改有效数据张量，重新渲染不保证像素逐位一致。保存的数据可直接用run_carla_control_contract.jl --action train --target rate_limited或desired复训（各16epoch），也须用新空输出目录。checkpoint仅可从可信本地来源反序列化。

raw desired仍依赖teacher几何/路线进度，视觉可观测性没有被证明充分。本次只去掉一个明确的标签历史依赖，未获得驾驶改进；不能由一个初始化/有限验证证伪所有历史输入方案。后续宜单因素检验图像道路朝向/曲率表征，或自身可用控制/短图像历史，继续隔离训练与测试。它们尚未实施。本轮不声称跨地图、动态交通、红绿灯、绕障、停车或FSD能力。
