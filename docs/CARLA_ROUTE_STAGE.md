# 严格视觉路线闭环：实施合同与进度

基线为已发布37e366c886635d55668650614e813be646de8f20；在独立分支codex/carla-route-vision-20261021推进。本阶段先本地提交，所有新视频只本地保存，不上传。

## 已知问题与实施范围

旧success仅要求速度积分60m及无collision/lane-invasion；没有沿指定路线或到达目标的要求，绕圈/错路可能满足。Town01起点/seed分离不等于地理道路隔离。shuffle在策略边界打乱像素后直接送CNN，旧模型无抵消变换，但聚合3/4且失败case对换，不能证明可靠空间感知。

本轮先实际审计输入和shuffle，再加入仅速度/固定控制基线；所有teacher/地图真值只用于采集、环境设置、评价，不能进入推理。明确的离散导航命令是允许的策略输入，不能编码位置/时间/场景ID。

预定最小子集：地图隔离的曲线路线、可行时同起点分叉命令选择、静态障碍前停车。只使用现有镜像中的地图，不新增下载。若某个地图/分叉/障碍任务无法在预算内可行，会报告未实现或失败，不用轻量自建渲染或mock替代。

## 验收与预算

- 训练Town01；验证Town02与测试Town02使用完全不相交的road ID（junction连接道路ID也排除）；每个scenario保留地图/道路段身份、路线、目标、物理参数和seed。先进行teacher可行性预检，再冻结测试manifest及校验，训练不读取测试图像/标签，测试后不调参。
- 路线success必须含沿路线进度、终点距离/朝向、横向走廊及碰撞/越界条件。里程只作为诊断。防投影跳跃、倒行和绕圈；停车另有接近目标/低速保持/障碍净距要求。
- 正常/黑屏/冻结/空间打乱以及速度-only/固定控制在同case同seed配对，保存逐例失败、动作/原始与实际策略输入摘要、延迟和录像。
- 本次只执行一次训练，24epoch，训练数据至多6000实际渲染帧，Julia单线程CPU。只用本任务CARLA容器、loopback端口、现有GPU，保持40GiB以上磁盘余量，无系统/驱动/网络安全设置改动。
- 所有退出清理自有actor/容器并读回确认。真实运行与mock测试分别报告。

原始证据在仓库相邻carla-route-evidence；完成后补充实际实现、数据量、结果、SHA和限制。

## 实际接口与复现

已有官方镜像与wheel、Docker GPU运行时和Julia环境准备好后，在仓库根运行：

```sh
python3 e2e/carla/route_experiment.py --client-path ../carla-client --output ../carla-route-evidence/reproduction
```

Julia不在PATH时加`--julia /absolute/path/to/julia`；`--output`必须为空。脚本不安装、不拉取镜像、不上传。它依次使用同一个任务容器名并在每阶段退出清理，拒绝接管已有同名容器/占用端口；数据盘低于40GiB则停止。所有地图来自已缓存官方0.9.16镜像。

流程是生成路线→三组teacher预检→冻结JSON/SHA→实际RGB采集→Julia训练全部CNN→独立验证→一次保留测试。test的图像/标签不进入fit，oracle只检查场景可行性。最多600步、固定0.05s；四个任务是同起点左右分叉、无障碍直行、同起点静态车辆前停车。停车是停止任务，不是入位泊车或绕行。

`RouteObservation`仅有`image/speed/command`。导航命令1/2/3表示左/直/右，不能携带距离、目标位置、道路/场景ID、seed或时间；teacher、地图、位姿、障碍物位置、路线进度、评价终止码都不进入网络。复用原CNN，导航版头额外拼接3维one-hot；原49维头及旧checkpoint接口保持。训练反射同时反转steer并交换左右命令。

每步source RGB与实际CNN图像张量（reshape不改数值）的Float32 SHA256都写入trace.csv，保存的是策略实际看见的干预画面。shuffle按同一位置置换RGB三元组，保留颜色集合；模型没有逆置换或后续预处理。冻结/黑屏干预始终作用于模型入口。速度-only与固定steer=0/throttle=.2基线不读取图像；它们也必须满足同一路线/目标/安全条件。

`get_control()`在真实轨迹中被观察到返回上一帧缓存，旧首个teacher标签为warmup brake。当前标签直接记录tick前提交的有界控制，并从与camera frame一致的world snapshot获取测量。旧预检轨迹保留；正式采集采用修正代码。终止判定由局部弧长投影（限制跳跃/倒行）、终点距离≤2.5m、航向误差≤25°、车心横偏≤.8m构成；车心走廊>1.1m、碰撞或障碍保守净距<1.5m失败。停车还要求到目标附近、速度<.25m/s持续10tick，净距≥2m。累计速度里程仅诊断。lane invasion是诊断（合法路口转弯可跨标线），不是精确车辆占据多边形安全证明。

已安装Town03在加载时、Town05在真实前向tick时分别引擎Signal11/exit139，均OOMKilled=false；日志保留，未作为策略失败/成功混入计分，也未反复重跑或修改驱动。Town02验证road IDs为0/1/4/433/447，测试生成器排除这些道路及连接段，实际道路清单和哈希在冻结合同中。它是两张地图、第三组道路隔离，不能称为三张地图泛化。

Low下Town02保留道路也在camera warmup时崩溃。相同地图/路线/种子的Epic对照teacher 4/4通过，因此正式实验统一Epic（验证可继续的设置，不宣称确定崩溃根因），默认运行命令已采用该参数，旧通路默认Low保持兼容。冻结合同记录渲染质量和源文件SHA256。

当前仅单相机64×40、稀疏路线、晴天、无NPC且信号固定绿灯；不评价红灯、人车交互、动态绕障、环岛或入位泊车。按FSD14公开行为方向构建独立研究原型，未实现或复刻Tesla未公开模型。CARLA同步/控制语义参考[官方Python API](https://carla.readthedocs.io/en/0.9.16/python_api/)和[同步固定步长文档](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/)。

正式Epic实验三组oracle均4/4。冻结合同SHA256为`9a4f40afe2df2b8ad80a330ef8cf81e2f32c74029e312f1b9a63021c3dfe5a55`，保存在相邻证据目录`strict-v3-epic/frozen-contract.json`。train=(Town01 roads 0/4/18/40/284/302)，validation=(Town02 roads 0/1/4/433/447)，test=(Town02 roads 2/6/14/18/252/283/383)，道路ID只在各自地图内比较，验证和测试交集为空。新采集不复用任何旧训练标签。

## 已执行结果：严格路线仍未学会

一次24epoch、2364张实际训练帧（8episodes），另采1165张验证帧（4episodes，不参与梯度）。训练数据8/8、验证采集4/4 teacher都完成目标。全部重新采集；3529行均source→target连续、RGB文件唯一、每帧7680bytes，已提交转向变化率最大1.5000006/s（Float32舍入）。训练loss 0.00625156→0.000334249，首层CNN梯度0.0749183、权重L2变化0.584151，确实训练全视觉编码器；loss下降不等于驾驶通过。

独立验证0/4，全部corridor_exit。checkpoint冻结后保留测试24/24执行，无测试后调参、无失败剔除：

| 输入/基线 | 成功 | 平均路线进度 | 失败 |
|---|---:|---:|---|
| 正常RGB CNN | 0/4 | 45.8% | 4走廊越界 |
| 黑屏 | 0/4 | 16.0% | 4走廊越界 |
| 冻结首帧 | 0/4 | 52.1% | 4走廊越界 |
| 空间打乱 | 0/4 | 34.7% | 4走廊越界 |
| 仅速度控制、steer=0 | 0/4 | 91.5% | 3越界、1障碍净距不足 |
| 固定steer=0/throttle=.2 | 0/4 | 89.5% | 3越界、1障碍净距不足 |

所有case实际接触碰撞数0、超时0，但16个CNN case均越界（lane-invasion四种模式各4/4）；零碰撞主要受提前失败终止影响，不能当作学会安全驾驶。速度/固定基线的高路线进度也不满足目标位姿/停车/净距，不能当成功。CNN尚未优于简单控制基线；冻结画面进度高于正常反馈，不能声称学得可靠空间视觉。

保存的4613帧PPM逐帧重读后均与策略入口Float32张量SHA一致，24段H264均可解码、帧数与steps一致。固定12个实际测试观测、保持speed/intent不变，仅替换pixels的冻结checkpoint重放，控制L1变化均值：black=.232095、shuffle=.159187、frozen=.110981。这证明像素影响网络输出，无法证明这种影响是有用的驾驶感知；所有模式0/4的成功率消融本身无判别力。

正常CNN四例推理中位数.2528–.5832ms，p95 .8371–1.605ms；仅网络控制函数，不含渲染、IPC、输入摘要和执行器。无性能加速或实时闭环保证。正常case速度有限差分最大加速度约14.54m/s²，未达到舒适性目标。trace及`max_steer_rate`是传给sidecar前的请求控制变化率（正常最大2.91/s、shuffle6.31/s），不是执行器遥测；sidecar另以1.5/s限幅，teacher已提交标签的限幅有单独审计。没有把请求指标误报成车辆实际舒适度。

真实失效回归：NaN控制及停止相机2/2均检测到失败，各次actors=0且异步设置恢复。最终31个本阶段记录CID均不存在、25200/25201无监听，GPU空闲22241MiB、盘余69910290432bytes。离线回归E2E594/594、core478/478、Python30/30；旧测试入口命名冲突已修复后全套重跑。没有触发新的远端CI，也没有修改账单。

checkpoint在`../carla-route-evidence/strict-v3-epic/model/policy.jls`（148212bytes，SHA256 `e40440e81e2987fb38c68a8dc4d0666e21990d1808aa9a40db19866b30bd9a17`）。逐例CSV、STRICT_METRICS.json、label-alignment-audit.json、policy-pixel-audit.toml、video-validation.json和final-resources.json在同证据根目录。学习策略的失败录像在`strict-v3-epic/evaluate-test/normal-*/camera.mp4`；teacher可行性录像在`strict-v3-epic/oracle-test/teacher-*/camera.mp4`，两者不可混称。所有新录像仅本地保存，未上传。

局限：低分辨率单帧小CNN、数据量小、没有闭环恢复采样；模型的路线跟踪、障碍停车和跨道路泛化仍失败。road ID隔离不等价附近建筑等视觉内容完全隔离；只有两张地图。下一轮应优先用验证道路的偏离失败收集恢复teacher样本/闭环纠偏，并重新建立未使用过的保留测试集，不能继续在本轮测试上调参。本轮没有继续训练或更改测试结果。

