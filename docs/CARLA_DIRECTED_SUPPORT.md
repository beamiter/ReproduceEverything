# 定向TRAIN采集与冻结匹配验收

基线b7a6f4aa444d0dbacdc2476df7df11fc55f428c8。本轮执行上一轮有界草案，只到数据可比性验收，不训练、不进行新策略闭环评测、不推送或上传，不替换成功单道路模型。

## 运行前合同

左右各3次完整actor/sensor独立reset，每次最多100个learner控制步，总600个带标签源帧。保留每次原28帧brake-held暖机、完整动作后新相机反馈，总原生捕获最多768帧；暖机不是额外驾驶尝试或训练样本。warmup/source/末端RGB与BGRA、帧号时间、车辆/相机完整3D、实际天气/相机属性、物理参数、teacher原始/desired/recommended及请求/实际控制全部保留，不导出重复大录像。

使用已安装官方CARLA0.9.16固定digest、Epic、Town01 road13两方向、正式64×40前视相机和物理/限幅/限速设置；baseline profile没有任何相机/天气覆盖开关。固定同原road model-1，RGB/实测速率/导航2驱动执行器，teacher只查询当前帧标签，不提供动作帮助。无控制前缀、图像回放或几何状态策略捷径。

初始offset/yaw为左(-.35,-2)、(-.30,-2)、(-.40,-2)，右(.35,2)、(.30,2)、(.40,2)。左重复seed321011、右321012以控制原recipe光照；独立reset不意味着独立天气/道路。自然加速，不设置中途状态去伪造覆盖。label/source/action/next frame严格相差1帧/.05秒，未达到目标或安全终止都保留，不能补第4次reset。

新增空间（文件、容器可写层、20MiB日志预留）2秒监控，不超过2GiB，至少15GiB可用；原runtime40GiB启动门槛不降低。只启动任务专属容器、loopback25200/25201，不拉镜像、不接管其他实例、无付费或系统/网络/安全设置变化。每stage最多1800秒，失败即停止，始终清理本任务actor/容器。

采集后沿用原train_support程序，只增加第四个TRAIN数据源适配及独立episode/UID命名；所有匹配函数AST与旧冻结源码完全一致。原state/state_weather容差、8锚点/侧、至少3新episode、3帧间隔、唯一RGB、同目标符号、搜索预算和原锚点hash逐项检查不变。新源只追加候选，不挪用开发或保留。冻结新来源manifest后只运行一次匹配，不因结果调整规则或采集；通过则冻结未来学习清单，失败则记录剩余缺口，本轮均不训练。

旧锚点完整3D与实际天气缺失，不能宣称新旧完整3D/视觉等价。新采集保存完整telemetry，天气层仍按原seed期望标准，同时核验新实测天气；缺失旧字段如实说明，不用2D轨迹复现替代3D证明。

## 复现入口

`python3 e2e/carla/directed_experiment.py --help`给出已有client/road/control/diversity/support路径和Julia/output参数。必须全新输出目录；先冻结合同、来源与源码，再有界采集、原生证据审计及一次匹配。`e2e/test_carla_directed.jl`验证显式重复weather seed与默认seed兼容、非法输入拒绝；Python定向测试验证6个初始条件、reset上限和匹配算法不变。

## 2026-10-22 实际完成结果

6/6次独立reset完成，共398个带标签源帧、566次真实相机捕获，其中168次为暖机捕获。最后一张暖机图像也是该episode第一张策略输入，因此不能把暖机与源帧数简单相加当独立数据量。数据均由固定原learner执行动作后重新渲染生成；没有teacher代驾、控制前缀或静态图像回放。teacher仅为当前RGB状态提供原始/desired/recommended标签。TRAIN库存从1730张/18episode增至2128张/24episode，原1730行逐字段不变；无开发episode、RGB或实际策略输入hash泄漏。

| 初始条件 | 实际控制步 | 终止情况 | 最终横向误差m | 路线进度m |
| --- | ---: | --- | ---: | ---: |
| 左 a (-.35m,-2°) | 100 | 预算截断 | -.753 | 12.454 |
| 左 b (-.30m,-2°) | 100 | 预算截断 | -.732 | 12.165 |
| 左 c (-.40m,-2°) | 68 | 压线安全终止 | -.920 | 7.693 |
| 右 a (+.35m,+2°) | 46 | 走廊安全终止 | 1.104 | 5.017 |
| 右 b (+.30m,+2°) | 45 | 走廊安全终止 | 1.103 | 4.794 |
| 右 c (+.40m,+2°) | 39 | 走廊安全终止 | 1.114 | 3.676 |

6例均没有碰撞，也没有恢复或路线完成；这些是有界TRAIN采集终止记录，不能算新模型评测或驾驶成功。场景只有Town01 road13两个方向、没有其他交通车辆，36个信号灯固定绿灯；不测交通合规、跨道路或地图泛化。旧成功单道路9/9模型保持不变。

原生审计逐帧验证BGRA→RGB→Julia实际输入hash、帧号/时间戳、标签时序、限幅/限速后实际控制、下一相机反馈及车辆/相机完整3D。车辆到相机外参矩阵最大差1.37e-6；新实测天气与seed recipe最大差7.57e-6。六次相机属性和车辆内在物理参数一致，wheel position完整保存但作为姿态相关量不用于内在参数相等判断；每次车辆和传感器ID不同，前次actor清理确认，最终actor为0、世界设置和天气恢复、任务容器移除。没有把mock当作真实连接证据。

## 冻结匹配与未来可检验范围

只执行一次原冻结匹配。state与state_weather均从原左0/8、右3/8（天气层0/8、0/8）达到每侧8/8完整匹配，左来自新episode1/2/3，右来自4/5/6；不是事后追加采集或放宽容差。每臂128张唯一图像：共同teacher112张，恢复16张（左右各8）；旧臂6个总episode、新臂10个。恢复部分两臂RGB/实际输入hash无交叉，共同teacher图像有意共享。左8个目标正号，右7负号和1近零，目标符号阈值仍为±.02。

| 最终完整方案最大配对差 | 左 | 右 | 原容差 |
| --- | ---: | ---: | ---: |
| 实测速率m/s | .133494 | .058888 | .25 |
| 横向偏差m | .058987 | .123607 | .15 |
| 航向rad | .009320 | .015628 | .034907 |
| 路线进度m | .248864 | .381543 | 1 |
| desired steering | .018059 | .049034 | .05 |
| signed drive | .014416 | .041221 | .1 |

新episode内选中源帧间隔左最小12、右最小3。天气recipe差为0；正式相机设置不变。旧记录未保存实际天气和完整3D，无法证明新旧完整物理或视觉等价；同一seed控制的是天气recipe，不意味着独立天气。采样间隔也不把连续帧变成独立事件。匹配只覆盖这些固定锚点及容差，仍有未测状态和外观差异，不能将未来效果单归因episode数量。

两层生成相同清单，SHA-256：

- old128.csv：`78f3d33e661fecd87aba5145e4c0c91d7a8530e914c9e53cfda0427d556b13c4`
- new128.csv：`001ce954faff1c945c6e93873d434771a2c197c31872a83b335380f0a890645f`

`matching/result.json`的`maximum_partial`及`max_matched_differences`属于不要求3episode的部分匹配。报告上表与未来训练清单均使用`full_goal`及真正的old128/new128；`verify_directed.py`独立核验保存的完整方案、硬容差、hash、来源、间隔与共同teacher，不重新搜索匹配。

本轮不训练、不运行新模型/保留评测。清单的全局index依赖合同中四个数据目录的固定顺序（旧teacher、旧learner、新12episode、本轮6episode）；不能直接用旧两源训练入口解释新增index。下一阶段需先让离线加载器按这四源顺序读取并核验hash，再预注册同初始化、固定总量/曝光的来源对照，不能自动把清单通过说成训练或闭环通过。

## 验证、空间与命令

832项本地回归通过：core517、相关Julia223、Python92；新增真实采集证据审计覆盖6episode/566相机捕获/398源动作契约。Python fixture只验证边界与拒绝路径，不替代原生审计。未重跑完整神经E2E594项、Julia1.10矩阵或远端CI；本轮无推送。新增源适配不改变六个原匹配函数AST；collector新增显式seed日程并在reset已终止时禁止继续提交动作，默认seed保持兼容。

监控新增峰值156159514字节（约148.93MiB，含容器可写层和20MiB日志预留），低于2GiB；采集完成时可用约230.25GiB，高于15GiB保留及40GiB启动门槛。之后文件系统的其他活动使最终可用空间变化，不能把全盘净差当本任务写入量。本任务原始帧、模型与所有证据只在本地，未导出新录像或上传；旧18份交付清单34568个文件逐项hash核验通过。

从仓库根目录复现（输出必须为空；会进行新一轮有界采集，不能用于重复本轮运行）：

```sh
JULIA_DEPOT_PATH=/tmp/juliafun-depot:$HOME/.julia JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python3 e2e/carla/directed_experiment.py --client-path ../carla-client \
  --road-evidence ../carla-road-evidence --control-evidence ../carla-control-evidence \
  --diversity-evidence ../carla-diversity-evidence --support-evidence ../carla-support-evidence \
  --julia julia --output ../carla-directed-reproduction
```

只读核验已完成结果，不启动CARLA、不重跑匹配或训练（输出须为新文件）：

```sh
python3 e2e/carla/verify_directed.py --run ../carla-directed-evidence/run-v1 \
  --support ../carla-support-evidence/run-v1 --output /tmp/directed-certificate.json
python3 -m unittest discover -s e2e/carla -p 'test_*.py'
JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=e2e e2e/test_carla_directed.jl
julia --startup-file=no --project=core -e 'using Pkg; Pkg.test()'
```
