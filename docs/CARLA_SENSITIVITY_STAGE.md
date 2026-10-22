# 固定原始帧的视觉敏感性诊断

基线65de81673ebb3544396a0aceb69db050c92d6cbb，独立分支codex/carla-visual-sensitivity-20261022。已实际确认执行器、无重复任务、磁盘/GPU和干净工作树。所有旧数据及9/9单道路模型保留。本轮不推送、不上传，不继续搜索渲染配置。

先冻结上一相机阶段960张已有源图像及RGB/BGRA/PPM、模型、相机元数据和标签参考文件hash。全部标为“已用开发诊断”，不是训练集或独立测试；只分析旧road13两个center失败轨迹前40步。baseline240张为主分析，另外三个诊断相机配置分层描述，不能混为正式评测。训练/保留帧不进入本轮诊断，后续若有学习，诊断帧不得进入训练。

冻结两次同输入预测验证，与旧在线输出对应；按左/右、四个10步时间段、移动速度>.5m/s分层。teacher只用保存的状态重建既有rear-axle控制器，交叉核验旧逐帧标签；同时报告静态desired与依赖历史的recommended，避免混淆监督目标。网络输入始终只有RGB、实测速度和导航2，teacher、地图、误差只用于评分。

同侧/同配置/同一步的三重复形成六个有向对照，共1920对。固定区域为图像行[0,12)、[12,32)、[32,40)，从另一次同状态重复替换单一区域，共5760次反事实；完整donor为阳性对照。另在baseline240图像做三区域和全黑遮挡共960次。两次正常前向1920次，总8640次模型调用；不根据结果调整区域、挑帧或改预算。替换/遮挡图不是物理相机观察，区域不是语义分割或唯一因果机制。像素差与动作差相关不等于真实闭环因果。

统计动作差与teacher误差的均值/分位数/最大值、deadband=.02的符号翻转、分时段及最大案例；相关帧/重复配对不能当作大量独立样本。区分跨重复视觉波动和稳定预测偏差，不把低离线误差当驾驶成功。优先据证据提出一个方向明确的最小候选；无合理候选就完成诊断收尾，不强行训练。任何后续学习/实时评估都必须另先冻结数据来源、单变量、最多1306训练帧/两臂各16epoch及相同曝光、独立开发条件和完整消融预算，达标前不运行保留集。本诊断合同训练0、原生运行0。


## 实际完成及结论

冻结合同SHA256 `464108f73cc31cf1e5dd03f1d1da40d984dd790d8a4e9c3c3c331b9b8a61f2de`。960张源图像的原始RGB/BGRA、PPM、元数据和模型hash核验通过；基于保存的真实状态重建960个teacher raw/desired/recommended，与旧标签一致（容差1e-5）。旧teacher参考trace的hash已在上一相机合同中冻结，本轮补充核验其来源，目标不是从图像猜出的标签。运行前仅修正分析脚本将NumPy计数转成整数的JSON序列化问题，记录pre_execution_amendment及原/新源码；未改输入、干预或预算。

实际执行8640次CPU前向：两次正常1920次、三区域同状态替换5760次、baseline遮挡960次。960/960重复输出一致、960/960与旧在线静态限幅动作完全一致，原始网络CSV十进制回读误差≤2.94e-8。1920条完整donor阳性对照复用已经核验的相同图像/速度/导航输出，不另算模型调用。没有新CARLA运行、训练、checkpoint或保留评估。

主结果只针对baseline：每侧40个状态，其中26个速度>.5m/s的移动状态，每状态3个旧图像重复，共78个预测。它们不是78个独立驾驶episode。

| 移动状态统计 | 左 | 右 |
| --- | ---: | ---: |
| 相对teacher desired转向MAE | .141236 | .165924 |
| 相对限速recommended转向MAE | .074530 | .056437 |
| 三重复输出标准差均值 | .026403 | .009026 |
| 三重复输出范围均值 | .061403 | .021053 |
| 均值偏差大于整个输出范围的状态 | 26/26 | 26/26 |
| teacher desired/recommended在三输出范围外 | 26/26，26/26 | 26/26，26/26 |
| 相对teacher desired方向相反（deadband=.02） | 26/78 | 0/78 |
| 图像重复间发生有效符号翻转的状态 | 1/26 | 0/26 |

左右均呈转向纠正不足：左侧晚段虽然预测已转负，但幅度不够；右侧最后10步预测均值约.04774而teacher desired约.36012，晚段MAE约.31238。不能只看预测正负或全部错误归结为图像波动。teacher是控制参考而非唯一最优动作；desired与含控制历史的recommended差距较大，因此两种误差都报告。

补充的执行器/区间分析在主诊断之后预先标为探索性，不改变主门槛或增加前向。固定记录的实际上一动作后，这些移动帧的新预测均未再次触发转向slew限制（0/78每侧），所以当前误差没有被隐藏为“原始输出不同但提交后相同”。这只是条件化计算，没有推进模拟器状态。即使使用teacher真值选本状态三次预测中最近一个（不能部署的oracle界限），相对recommended仍平均至少误差.03928/.04759；只在这三张图像输出之间作凸组合无法到达参考目标。该结论不约束未见图像、不同状态的时序模型或未来训练。

### 区域反事实结果

同配置同侧、同一步的有向替换只改变一个固定条带；移动子集每区域每侧156对。区域的图像变化量和动作变化量都保存到CSV，并按四个时间段分层。

| 替换区域 | 左平均绝对转向变化 | 右平均绝对转向变化 | 左/右teacher误差改善比例 |
| --- | ---: | ---: | --- |
| 上部0:12 | .041647 | .014257 | 50.0% / 48.7% |
| 中部12:32 | .013866 | .006592 | 49.4% / 50.6% |
| 下部32:40 | .000596 | .000231 | 49.4% / 50.0% |

上部替换动作差与完整donor动作差相关系数左.931/右.862，但条带不是天空/树木语义掩码，区域交互非线性；不能据此说上部是唯一真实因果来源。像素MSE与转向变化的汇总相关甚至左负/右弱正，时间与状态构成仍混杂，相关系数不是敏感性常数。最大baseline例为左r3→r2第34步，仅替换上部使转向从-.147066变为-.059400（Δ.087666），而完整donor为-.054914；本例teacher误差从.082191升到.169857。全配置最大例来自旧关闭后处理右第17步，Δ.095937，单独标记为诊断图像域，不混入正式baseline。

上部置黑使左移动帧desired MAE由.14124降为.04703，却使右由.16592升为.36695，右有效符号翻转76/78。中部置黑同样左改善/右恶化；下部置黑左恶化(.14735)/右改善(.13653)。黑块可把输出偏向另一方向，并非证明去除了唯一有害语义。所有黑屏/区域遮挡只是离线反事实，未当作实时闭环或驾驶成功。

### 为什么本轮不训练

证据同时显示图像敏感性和更大的稳定teacher相对偏差，区域替换的收益方向不稳定，遮挡的左右结果相反。先前空间门控已无收益，本轮不将遮挡换名重训；没有合理、方向一致的新单变量学习候选。训练覆盖、视觉表征、教师参考与闭环状态分布仍可能混杂，本诊断不能唯一归因。按“无合理候选就收尾”的合同停止：训练0、原生评估0、保留0，不无限加预算。后续如研究这些学习侧问题，需要另建训练来源内的、与本批诊断隔离的机制检验，而不是用本批帧调参并称测试通过。

## 验证、资源与复现

本地733项回归通过：core507、Julia传输/路线/恢复及诊断契约161、Python65。新增区域替换边界/非变异/无真值模型输入检查16项，Python统计/符号deadband检查3项；core计数也包含仓库新增脚本检查。不把历史原生5项计为本轮新验证，本轮没有启动CARLA。神经E2E594、embedding、diffusion、Julia1.10和远端CI未重跑；CI仅增加新诊断合同入口，未推送/触发。没有执行或权限阻塞。

工作树、资源与旧证据保护核验见相邻carla-sensitivity-evidence。保留上一9/9模型、raw a85模型及所有历史失败，不创建新视频或模型。标准绘图输出fixed-input-diagnostic.png/.svg仅本地；图中三图像范围不是置信区间。

从仓库根目录（已有本地Julia/NumPy环境，不需启动CARLA）执行：

```bash
python3 e2e/carla/freeze_sensitivity.py \
  --camera-run ../carla-camera-evidence/run-v1 \
  --reference ../carla-feedback-evidence/run-v1/episodes \
  --catalog ../carla-feedback-evidence/run-v1/catalog.json \
  --checkpoint ../carla-spatial-evidence/run-v1/raw/policy.jls --output ../sensitivity-new
julia --startup-file=no --project=e2e e2e/run_carla_sensitivity.jl \
  --checkpoint ../carla-spatial-evidence/run-v1/raw/policy.jls \
  --manifest ../sensitivity-new/samples.csv --output ../sensitivity-new/predictions
python3 e2e/carla/analyze_sensitivity.py --contract ../sensitivity-new/contract.json \
  --predictions ../sensitivity-new/predictions --output ../sensitivity-new/analysis
python3 e2e/carla/decide_sensitivity.py --run ../sensitivity-new --output ../sensitivity-new/decision.json
```

本次证据：carla-sensitivity-evidence/diagnostic-v1/contract.json、samples.csv、predictions/、analysis/metrics.json及逐条替换CSV；decision.json含明确不训练的决定与局限，teacher-reference-provenance.json含参考标签来源，原始图像仍在旧受保护目录。所有输出需新目录，不能覆盖既有证据。
