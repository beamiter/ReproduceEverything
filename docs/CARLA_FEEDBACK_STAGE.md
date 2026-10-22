# 同一失败轨迹的开环重放与控制反馈诊断

基线20cca15d6b4d6f9ab0ff13fc7cd9d6eff1ec969f，独立分支codex/carla-feedback-audit-20261021。先确认执行器可用、工作树干净、无重复进程/容器/端口。本轮源码只本地提交，所有图像/视频/权重本地，不推送、不上传，不替换成功单道路9/9模型或旧证据。

先只读重放上一右弯阶段4例原生诊断及上一冻结raw模型的6例正常开发轨迹，输入使用存下的实际RGB、Float32速度、导航2。核对图像SHA、帧链接、离线/在线动作及原始tanh网络输出→动作包络→真实提交。teacher与learner状态分别报告；重放不能证明闭环成功，未存的teacher动作不逆推为真实标签。同种子仅是配对条件，不视为相同状态。

## 执行前冻结预算与判据

必要的真实诊断只使用冻结上一raw checkpoint（carla-spatial-evidence/run-v1/raw/policy.jls），不使用失败归一化候选，不换预处理、不训练。训练road13左右center各一个新seed420001/420002，每例最多240步，dt=.05、Epic、Model3、空交通/全绿灯。

每侧9种模式，共18例：纯视觉normal/black/frozen/shuffle、speed-only、固定控制；另teacher_shadow全程教师、action_replay逐步执行该侧normal保存的请求、teacher_pulse前30步重放normal请求/第31–50步教师/此后视觉。脉冲边界在运行前固定，不因实时误差决定介入；安全终止优先，normal参考耗尽则重放终止，未到介入点的失败保留，不重启/延长或无限重复末动作。后3种均含教师或录制控制，绝不计入纯视觉成功率。action_replay用于检查相同控制是否复现物理响应，图像仍重新渲染；不是图像策略或驾驶学习成功。

为记录同状态反事实teacher动作，以上为collect-only诊断通路；teacher查询只进审计日志，normal/消融的执行器请求完全来自RGB/速度/导航策略，简单控制和教师介入明确分别记为驱动源。模型不接触位置/横偏/航向/teacher/路线进度。正常和干预图像、原始网络输出、提交、教师建议、源/目标姿态逐帧记录，实际teacher请求用raw期望并保留执行器限制，策略只提交自有输出。

比较先核验实际状态/动作前缀，而非仅seed：normal与teacher_pulse前30步、normal与action_replay共同段，逐帧检查RGB/速度/期望/请求/提交/姿态。若不一致，报告偏差并降低配对结论，不当作严格反事实；相同2D状态代理也不是完整物理隐藏状态等价。干预之后状态分叉是结果，不能强作同状态动作比较。只解释本冻结模型/道路/天气的短期反馈，不从一次教师救援声称通用因果机制或纯视觉成功。

沿用严格路线目标、持续恢复、压线/碰撞/走廊/航向终止规则，记录左右分项、恢复时间、路线进度和控制稳定性。只有纯视觉normal可列视觉成功分母；本轮2个正常case是诊断，不能等同完整开发6/6门槛或跨道路泛化。旧保留、新保留、训练预算均为0。若发现确定接口/控制bug，最多追加4例预先标记的修复配对验证；无bug则不启动该预算。学习侧假设未唯一识别时诚实收尾，不追加训练。

使用已有官方CARLA0.9.16固定digest、本任务loopback25200/1、磁盘余量≥40GiB，不改系统/安全设置、不动其他任务或付费。预计顺序使用1个诊断容器及1个既有5项失效检查容器，结束清理。证据相邻carla-feedback-evidence，执行前保存源码/模型/合同SHA。

## 实际执行：可排除什么，不能排除什么

旧10条轨迹1247帧（4例原生教师/learner诊断及6例原冻结raw正常开发）全部重放，输入RGB SHA一致、速度以Float32还原、导航2相同，离线/在线动作1247/1247逐值完全一致。新18例1305帧同样1305/1305动作完全一致，原始tanh输出最大差2.93e-8来自CSV十进制精度。没有原始网络转向幅值饱和。这里只确认这些记录中的映射/序列化一致性，不是闭环成功证据。

18/18原生诊断完成，未发现确定接口/提交bug，额外修复验证预算0次使用，训练/保留预算均0。左右teacher均到达严格目标，说明本例路线可行；纯视觉与所有图像/简单控制均失败。

| 模式 | 左 / 右结果 | 左 / 右步数 | 计入纯视觉正常分母 |
|---|---|---|---|
| normal | 失败 / 失败 | 57 / 40 | 是，0/2 |
| black / frozen / shuffle | 每种均失败 / 失败 | 逐例保存 | 各自消融0/2 |
| speed-only / fixed | 每种均失败 / 失败 | 逐例保存 | 否，简单基线各0/2 |
| teacher_shadow | 成功 / 成功 | 201 / 152 | 否，全程教师 |
| action_replay | 失败 / 失败 | 57 / 40 | 否，录制请求57/40步 |
| teacher_pulse | 失败 / 成功 | 103 / 153 | 否，各30步录制+20步教师 |

正常左/右路线完成度.214/.173，教师.965/.953，脉冲.449/.955。成功严格包含路线目标、目标姿态、恢复带、无压线/碰撞，不以步数或里程替代；本轮中心case各一个seed，不是完整开发6/6或跨道路测试。教师脉冲的右成功不得当作新模型或纯视觉改善。

### 同控制重复了二维响应，但没有重复相机观测

normal与action_replay左57帧、右40帧的请求、实际提交、路线进度、横偏、航向、速度及teacher static desired最大差均0，终止步数/结果相同。normal与teacher_pulse前30帧同样相等。所有这些匹配段的相机SHA相同帧数却为0；只根据seed或二维状态就称完全等价会得出错误结论。

在action_replay匹配段，速度/导航/权重固定，RGB改变对应影子策略转向平均绝对变化左.02740、右.06780（最大.07345/.08089），原生像素MSE .001607/.000529。由策略输入边界和重放一致性，可以将这些输出变化定位到RGB输入变化；不能进一步确定RGB变化来自光照、渲染历史、相机3D姿态或其它未记录场景状态，也没有证明完整物理隐藏状态相同。

### 教师状态偏差、learner偏差和短期反馈

速度>1m/s时，teacher_shadow轨迹上的影子策略相对static desired转向MAE左.03921、右.03959；normal learner轨迹分别.16274/.18335。状态、图像和采样分布不同，这是条件统计，不是把总误差严格分成三个可加因果量。

两侧normal行驶中连续5帧误差≥.05的首段均从第15步开始。左首帧teacher desired=-.05293而策略+.10904；右首帧desired=.11833、策略.07145。之后左第57步desired=-.42978、策略与实际提交=-.17283，压线；右第40步desired=.48155、策略与提交=.03843，航向误差-.27723rad并压线。正常左仅首步速率限制，右0次；当前记录不支持错误由执行器持续截断产生。模型在教师状态也有偏差，进入自身反馈轨迹后教师所需修正更大，而策略未补足；不同图像仍是混杂，不能由均值差证明唯一的分布偏移根因。

在实际控/状态代理匹配的前30步后，预定teacher31–50改变局部物理响应。右第40步原路线已压线（横偏-.1184m/航向-.2772rad），教师脉冲仍安全（+.0932m/-.1629rad）；此时执行动作源是教师，不能归功于影子网络。第51步交回策略后，右第119步起进入新的连续10步恢复带并于153步到目标，左在103步压线且未重新进入该恢复带。全局recovery_time=.05来自初始恢复带，未拿它冒充教师后恢复时间。

短干预证明这些已执行控制会改变本例局部响应，并观察到一例辅助到达；两次运行图像不相同，交回后的状态也不同，不能把最终成功唯一归因于某个单帧修正、证明模型已学会右弯或推出泛化结论。未找到需要最小修复的确定接口bug，学习根因未唯一识别，本轮没有启动训练。

## 交付和复现

逐帧图像、动作、教师建议、源/目标响应、驱动身份和18段录像仅本地。图像干预实际进入模型；所有teacher/recorded步骤逐帧审计，简单控制不冒充视觉驱动。录像为64×40实际策略输入放大至640×400，source*.rgb另存未干预相机像素；action_replay播放的是录制动作，车辆物理与相机均重新运行，不是预录视频。1248项本地回归通过（E2E594、core502、既有恢复/道路/迁移/监督/空间/归一化79、反馈17、Python56），另5项真实失效/隔离检查全部通过；2个本任务容器已释放，端口无监听。最终本地SHA与清理见相邻CARLA_FEEDBACK_DELIVERY.md/CARLA_FEEDBACK_RESULT.json，本轮不触发远端CI。Julia1.10及embedding/diffusion本轮未重跑。

先用本地已有右弯证据执行只读重放，再以空目录运行有限诊断（已有官方镜像、wheel、Julia环境和可信模型；本次未重复执行）：

```sh
julia --startup-file=no --project=e2e e2e/replay_carla_feedback.jl --checkpoint ../carla-spatial-evidence/run-v1/raw/policy.jls --evidence ../carla-right-evidence --output ../carla-feedback-evidence/replay-reproduce
python3 e2e/carla/feedback_experiment.py --client-path ../carla-client --checkpoint ../carla-spatial-evidence/run-v1/raw/policy.jls --catalog ../carla-right-evidence/diagnosis-v1/catalog.json --replay-summary ../carla-feedback-evidence/replay-reproduce/summary.toml --output ../carla-feedback-evidence/reproduce --julia /home/ubuntu/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia
```

使用本任务Julia depot及单线程环境：JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia，OPENBLAS_NUM_THREADS=1，JULIA_NUM_THREADS=1。输出必须为空。源码仓库不含数据/权重/视频，完全复现依赖相邻本地证据，重新渲染不保证逐像素一致。单元测试`julia --project=e2e e2e/test_carla_feedback.jl`和Python unittest不需CARLA服务器。

本地证据carla-feedback-evidence包括old-replay/summary.toml、new-replay.toml、run-v1/contract.json/environment、METRICS.json、episodes.csv、matched-prefix-image-variation.json、response-comparisons.json和video-validation.json。下一步应先补齐或控制未记录的相机/3D/渲染条件，得到更干净的观测配对，再判断学习侧干预；本轮未实施后续实验、FSD复刻或实车部署。
