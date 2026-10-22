# 右弯逐帧分叉与状态覆盖诊断

基线6cfb6a753195bf1b9b2df4546497779bdce094b0冻结，独立分支codex/carla-right-curve-audit-20261021。本阶段只本地提交，不推送、不上传数据/权重/录像，不替换单道路9/9模型，不改旧结果。

先以旧训练数据及开发trace对齐RGB、速度/导航、teacher raw/static desired/recommendation、策略请求、限速提交、实际几何响应。记录符号、预处理、训练样本/姿态覆盖及首处分叉，区分已记录事实和未验证假设；旧保留集与新保留道路不读取。

初步事实：旧right teacher457帧，static desired范围-.0114至.4493；旧right DAgger107帧范围-.3345至.1183，主要记录旧learner向内过转后要求反向修正的状态。上一轮right开发轨迹却有向外偏/航向落后。是否缺少当前learner状态标签，须逐帧推断和真实只读teacher查询验证；不能据范围统计确定唯一根因。

离线审计不拟合、不执行控制。必要的原生诊断预先限定为训练road13左右center、当前冻结raw模型与teacher各一条轨迹，共4episode、每例最多160step，seed390001/390002；查询只在collect诊断通路，policy函数仍只得到RGB64×40、实测速度、command=2。teacher原始期望/限速建议不输入模型。诊断数据不得自动成为训练数据。

诊断后若有足够覆盖证据，先书面冻结单一最小干预及对照合同再训练；最多两臂、各16epoch、每臂数据规模≤1306。不得因开发结果追加拟合或修改门槛。能力仍要求固定左右各3case共6例正常全部成功、零碰撞/压线且优于每个图像/简单控制基线至少2成功；未通过不运行保留集。本阶段新保留预算0。

使用已有官方CARLA0.9.16固定digest/Epic、Model3、dt=.05、空交通/全绿灯，只占用本任务loopback25200/1。开始/结束核验磁盘≥40GiB、GPU、任务进程/容器；不动其他作业、系统/安全配置，不新增付费资源。完整证据相邻carla-right-evidence，所有失败保留。

## 诊断后、训练前冻结的唯一对照

4例实际完成542帧。左teacher/learner各160步horizon且未压线；右teacher152步目标成功，右learner70步压线。首个行驶中连续5帧转向差≥.05出现于左learner第18步、右第19步；右先过转（期望.109、预测/提交.165），随后转向不足。没有幅值饱和，右仅首步速率限制，不能归因控制器抹掉策略。右56个行驶帧中32帧误差≥.05；按(s±.5m、横偏±.1m、航向±.05rad、速度±.5m/s)训练邻域仅2帧未覆盖，否定“新右弯主要完全缺乏姿态覆盖”的初步解释。邻域只是几何代理，不证明RGB表示充分。

312对teacher训练/诊断帧在route_s/横偏/航向/速度逐项完全相同，教师期望也相同；图像不同。冻结raw模型在旧/新配对图像上转向MAE左.00642/.04298、右.01096/.03596。显示视觉外观敏感性，不代表所有变化均为全局亮度或颜色。此前颜色增强未优于control，不重试其参数。

只选一个固定逐帧逐通道对比度归一化：clamp(.5+.2*(RGB-mean)/max(std,.05),0,1)，统计范围仅当前64×40图像空间，不使用历史、数据集拟合量、真值或teacher。配对像素MSE经此变换左降62.0%、右仅降8.85%，右证据较弱，因此只作为一次可证伪候选，不预称修复。参数一次固定，不搜索阈值/比例。

raw与normalized两臂以同一上一raw checkpoint初始化；同既有1306帧（无新采集，诊断帧不训练）、static desired标签、全量随机顺序和曝光后张量逐批一致，seed48601、Adam lr=.0003、各16epoch/336批，仍36626参数。normalized仅在曝光后/第一卷积前归一化，推理用同一函数；wrapper保留原模型序列化兼容。记录曝光前后/网络实际张量SHA、真实CNN梯度及权重变化。

训练后固定新的开发seed410001–410006，仍训练road13左右各center/±.25m±1.5°，最多300step。原冻结模型normal6，raw/normalized各6模式×6，共78例；正常、黑屏、冻结、空间打乱、speed-only、固定控制配对，所有失败保留。能力门槛仍normal6/6、左右各3/3、零碰撞/压线且超每消融/简单控制≥2；归一化特有收益还须比raw多≥2。无论结果，新保留预算0，训练后不再改模型/配置。先做5项原生失效/隔离检查，预算耗尽即停止。

trace保留原始/干预RGB的policy_sha256，新增network_sha256明确实际进入CNN的归一化张量；候选CNN调用逐帧保存Float32 .f32，简单控制标unused。黑屏归一化为无纹理均匀.5，空间打乱不会复原。录像仍显示实际相机/干预图像，内部网络张量单独校验，不混称两者。

## 实测结果：未解决右弯，不采用为默认策略

比较合同SHA256 `6cdc2c99e520098e6af90ae482de062334f723eddfb59f93f90ec39d667aaed5`，77份运行前精确源码与Project/Manifest本地归档。两臂初始可训练数组SHA `0754c586892d3ed30fc3915f78f46589f3fd56a9931cea8d864d302c58dfe690`，336批源图像/顺序/曝光张量SHA完全相同。实际网络张量在raw臂等于曝光后输入，在候选臂按固定函数变换。

| 臂 | 首CNN梯度 | 首卷积L2变化 | loss首→末 |
|---|---:|---:|---|
| raw | .007191 | .027248 | .00022733 → .00015901 |
| normalized | .018114 | .044810 | .00041911 → .00012535 |

编码器确实训练，未增加参数。候选训练损失较低不代表驾驶成功，且归一化使用raw预训练初始化，有输入分布移位。

| 模型/模式 | 成功 | 左弯 | 右弯 | 压线episode |
|---|---:|---:|---:|---:|
| 上一raw冻结模型正常 | 1/6 | 1/3 | 0/3 | 5 |
| 本轮继续训练raw正常 | 1/6 | 1/3 | 0/3 | 5 |
| normalized正常 | 1/6 | 1/3 | 0/3 | 5 |
| 两臂黑屏 / 冻结 / 空间打乱 | 各0/6 | 各0/3 | 各0/3 | 逐例保留 |
| 两臂speed-only / 固定控制 | 各0/6 | 各0/3 | 各0/3 | 逐例保留 |

78/78评测完成。原/raw成功left_curve_right，normalized仅left_curve_left，各自对应图像消融与简单控制均失败，仅支持单例视觉收益。左右弯6/6能力与候选比raw多≥2门槛均未通过，全部右弯仍失败；不替换成功单道路checkpoint、不追加训练、不运行新保留。这里seed410001–410006不同于上一空间阶段，不把两轮成功分子直接相减当提升或退化。

平均episode路线完成度原/raw/normalized .477/.386/.351，RMS横偏.206/.196/.195m，航向5.40/5.72/5.47°。78例74例压线、接触碰撞0、超时0；早停与空交通使零碰撞及误差均值不能证明安全或改善。逐例恢复时间、最大误差、转向率/加速度等见CSV。左右路线并非镜像等难：最大绝对曲率左.0981/m、右.1613/m，不足以把不对称结果归因符号错误；本轮无镜像增强。

训练后只读重放312对诊断图像（fits/actions=0）：raw旧/新图像转向MAE左.00595/.04514、右.00941/.03455；normalized左.00728/.06199、右.00915/.02679。右弯配对误差有局部改善、左弯反增，均未带来稳定闭环。像素MSE降低不能证明控制相关表征改善，不能把外观敏感性确认为唯一根因。

4691开发观测中3273次实际CNN调用，候选1229份Float32网络张量逐SHA匹配trace，并与独立归一化计算在浮点误差内相符。黑屏/冻结/打乱确实进入网络；另542诊断帧已核验原生RGB、教师/提交/响应连续账本。82段H264全部解码、帧数相符，录像是64×40相机/干预图像放大至640×400，本轮不上传。

仅策略调用时延raw正常逐例median .150–.257ms、p95 .258–.801ms；normalized .182–.305ms、.354–1.192ms，首编译最大约1.18/1.78秒。不含相机/IPC/渲染/启动及日志，非受控速度对比，不宣称性能提升或实时驾驶。

1224项本地回归通过（E2E594、core498、既有恢复/道路/迁移/监督/空间59、新相机/诊断20、Python53），另5项真实失效/隔离检查通过，每次actor0、async恢复。5个任务仿真容器均不存在，25200/25201无监听，仿真进程为空；2026-10-21T22:32:06Z盘余69209800704bytes、GPU空闲22260MiB。旧七阶段18421个交付文件校验无变化。最终本地SHA见相邻交付报告；本轮不触发远端CI。初次单元检查把数组整体范数误当逐像素容差，已改为最大像素误差检查后通过，公式和驾驶门槛未变；Julia1.10及embedding/diffusion本轮未重跑。

## 本地证据与复现

报告`../CARLA_RIGHT_DELIVERY.md`、机器结果`../CARLA_RIGHT_RESULT.json`；全部证据`../carla-right-evidence`。其中existing-frame-audit.csv保留旧1306帧三模型逐帧预测；diagnosis-v1保留4例源/目标响应和教师查询；paired-appearance-reproduced.json与native-diagnosis-reproduced.json区分配对外观和几何邻域。comparison-v1的contract/stages/frozen-models与environment保存执行版本；METRICS.json、development-cases.csv、视频校验及frozen-pair-replay.toml保存完整结果。

以下依赖本地既有官方镜像、CARLA wheel、可信模型和先前road/control数据。输出目录必须为空；诊断目录不作为训练数据，Git不含权重或大体积图像。以已有冻结诊断证据从仓库根目录复现有限比较（本轮没有再次执行）：

```sh
JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 python3 e2e/carla/normalization_experiment.py --client-path ../carla-client --road-evidence ../carla-road-evidence --control-evidence ../carla-control-evidence --spatial-evidence ../carla-spatial-evidence --diagnosis-evidence ../carla-right-evidence/diagnosis-v1 --output ../carla-right-evidence/reproduce --julia /home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
```

诊断可单独使用runtime.py包裹run_carla_right_audit.jl，以已保存的diagnosis-v1/catalog.json、上一raw checkpoint和空输出目录运行4例。单元测试`julia --project=e2e e2e/test_carla_normalization.jl`不需要CARLA或实验数据；Python unittest发现新诊断检查。归一化只在显式候选wrapper启用，旧模型/默认输入路径保留；新增trace列向后保留所有旧字段。

剩余问题是紧右弯对连续跟踪误差的敏感性，以及控制相关视觉表征、外观与闭环状态分布的耦合。本轮没有证明历史输入必需或模型容量不足，没有跨道路/地图、动态交通、路口、障碍、停车或实车结论。下一步不能以训练损失或单一像素指标替代闭环验收。
