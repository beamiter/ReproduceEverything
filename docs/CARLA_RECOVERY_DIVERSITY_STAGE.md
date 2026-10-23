# 独立重置的恢复状态来源对照

本轮基线为c76b2502c09ceebbe0949bc15787d2bb0b601216；只本地实施，不推送、不上传，不替换成功单道路9/9模型。旧配比实验仅增加两条相关rollout的重复曝光，不能增加独立事件。本轮检验多个独立重置的learner状态来源，未预设它能修好驾驶。

## 运行前冻结合同

沿用已安装官方CARLA0.9.16固定digest、Town01道路13的左右两个方向、Epic渲染、64×40前视RGB、原正式相机属性、.05秒同步步长和batch控制限幅/限速。无交通，信号固定绿灯，不评价交规能力。只使用本任务本机25200/25201端口和命名容器，镜像禁止隐式下载。新增空间包括任务文件、容器可写层及20MiB日志预留，总计不得超过2GiB；可用空间不得低于15GiB。持续检查，超限终止并清理本任务，保留失败证据，不删除任何旧文件。原runtime额外40GiB启动门槛不降低。

每侧最多6次完整独立reset，共12次，每次最多100步、总上限1200张原始策略输入；偏差组合(offset米,yaw度)为(-.35,-2)、(-.35,2)、(.35,-2)、(.35,2)、(-.2,-1)、(.2,1)。按左后右顺序，种子780001–780012。每次销毁前一episode actor，重新生成车辆、相机并执行原暖机。种子改变原天气recipe的光照，保持默认相机/物理设置，不为配对关闭后处理。记录这些残余混杂，不称严格唯一因果对照。

驾驶器固定为生成旧dagger-data的同一road model-1；其推理只接受RGB、实测速率和导航指令。当前帧先查询teacher raw/desired/recommended标签，learner动作经原限幅/限速真实提交，再读下一帧。保存每张真实RGB、帧号与时间、动作账本、姿态评分、恢复时间和全部终止，逐步核验source→action→target相差1帧/.05秒。**数据类型是learner自驱状态上的教师纠正标签，不是教师驾驶恢复轨迹，也不把采集算模型成功。** 不剔除失败episode；无教师介入或恢复。

固定两臂128张唯一图像，每侧teacher56、learner8；teacher112张与旧配比池完全相同。old_two保留旧每侧1条learner轨迹的原8张；new_twelve从每侧6个新reset按quota2/2/1/1/1/1取8张，不能拆一条轨迹凑episode。移动速度>.5m/s，同episode选图至少间隔3源帧。按旧8张顺序和预定episode轮转，最小化TRAIN状态标准化平方距离(speed/.5、cte/.25、heading/4°、progress/3m)，仅用于采样，不输入模型；量化软caliper内比例和状态范围。若任何规定episode或唯一图像不足，停止，不替换episode/补采集/改quota。

两臂恢复曝光同37.5%，每epoch每侧teacher40/learner24；重用已验证的固定采样钩子与循环teacher选择。相同槽位排列、初始化seed77001、原模型/损失/预处理、Adam .0003、训练seed77002、batch64。每臂固定800更新/400epoch/51200曝光或180秒，训练唯一总量128≤512；未用完的预算不追加。初始及最终评估同既有96帧开发集，按episode、完整实际策略输入hash及RGB hash隔离；它是旧开发诊断，不是新测试，不触碰冻结保留集。两臂清单与hash在拟合前冻结，不选最好seed/checkpoint，不根据开发结果延长训练。

离线触发门槛：new_twelve每侧TRAIN及开发loss≤1e-4、steer MAE≤.005/max≤.02、drive MAE≤.02/max≤.05、有效反号0；且开发learner左右MAE均≤old_two的90%、各侧总体MAE≤105%、反号不增加，初始化/800更新/51200曝光匹配。未通过则不启动模型闭环或追加采集。

只有门槛通过，冻结模型后执行事前定义的两种新开发初始条件：左(offset .2,yaw -.75)、右(-.2,.75)，种子790001/790002，两臂各normal/black/frozen/shuffle/speed_only/fixed，总24episode，各最多300步。沿用严格路线终点、姿态、恢复、压线和碰撞判据；左右分别报告，不将辅助或采集结果算成功。正常2/2且比每个消融/简单控制至少多1成功才支持此有限探针的视觉收益，不代表泛化或FSD能力。所有失败保留，不依据结果重训；保留测试仍不运行。

## 可复现入口

`python3 e2e/carla/diversity_experiment.py --help`展示完整所需路径；根输出目录必须全新。它先生成完整contract/source快照，再依次采集、核验并冻结两臂清单、拟合、判断离线门槛，按门槛决定是否执行预定闭环。依赖本机已有CARLA镜像、wheel、Julia E2E环境和原合法TRAIN数据，仓库不发布图像、数据、checkpoint或视频。

## 实际采集与全部终止

12/12个预定独立reset完成，共884张真实RGB（左518/右366），移动候选帧数713。没有重试、补采或拆段，所有失败仍在原数据集。884组source/target均相差1帧及.05秒，原始RGB→策略张量hash、teacher当前帧查询、previous控制链、desired/recommended/requested/executed契约均通过Python和Julia加载审计。CARLA官方固定镜像、Epic渲染和实际容器ID/版本/地图证据保存在本地。

下表的恢复是原20cm/3°连续10tick计数。初始已在阈值内时也可能很早触发；它是历史锁存标记，不能代表结束时仍稳定，更不能代表完成路线。collection100步上限与正式闭环300步不同，0次路线完成不能当作新模型驾驶评测。

|case|初始cte m/heading°|帧数|恢复标记|初始已在管内|终止|压线|
|---|---:|---:|---|---|---|---:|
|left_div_a|-0.350/-2.00|59|False|False|姿态/走廊/压线终止|1|
|left_div_b|-0.350/2.00|100|False|False|100步截断|0|
|left_div_c|0.350/-2.00|59|False|False|姿态/走廊/压线终止|1|
|left_div_d|0.350/2.00|100|True|False|100步截断|0|
|left_div_e|-0.200/-1.00|100|False|False|100步截断|0|
|left_div_f|0.200/1.00|100|True|True|100步截断|0|
|right_div_a|-0.350/-2.00|49|False|False|姿态/走廊/压线终止|1|
|right_div_b|-0.350/2.00|57|False|False|姿态/走廊/压线终止|1|
|right_div_c|0.350/-2.00|60|False|False|姿态/走廊/压线终止|1|
|right_div_d|0.350/2.00|43|False|False|姿态/走廊/压线终止|1|
|right_div_e|-0.200/-1.00|100|True|False|100步截断|0|
|right_div_f|0.200/1.00|57|True|True|姿态/走廊/压线终止|0|

左右各2/6触发过历史恢复计数；其中各1例初始已在管内，各只有1例从管外进入并保持过10tick；结束时两侧均0/6仍在管内。总7例姿态/走廊/压线终止、5例100步截断、6次lane-invasion、0碰撞、0路线完成。数据类型始终是learner自驱状态采样，而非成功恢复轨迹或教师驾驶。

## 匹配对照与失败结果

两臂各128张唯一图像，公共teacher112张、不同learner16张；old_two恢复来自2个episode、TRAIN总6个episode，new_twelve恢复来自12个episode、TRAIN总16个episode。每侧各8张新图按2/2/1/1/1/1覆盖全部六个独立reset，同episode最小源帧间隔3。没有将旧开发或保留图像用于训练。两臂各800更新/51200曝光，恢复曝光37.5%不变；每侧teacher16000/learner9600，每张恢复图1200次、teacher285或286次。400个slot和实际本地索引排列完全相同；共享初始参数/初始开发输出，两个诊断checkpoint重载一致。旧臂最终TRAIN/开发预测CSV和参数hash精确复现上一配比阶段的recovery3x，不能把旧臂当新独立实验重复数。

|开发转向MAE/反号|old_two左|new_twelve左|old_two右|new_twelve右|
|---|---:|---:|---:|---:|
|总体|0.090558|0.053570|0.293944|0.230623|
|teacher|0.131851|0.057390|0.100379|0.069941|
|learner|0.049265|0.049749|0.487508|0.391305|
|高偏差状态|0.089019|0.094246|0.377219|0.329509|
|总体反号/48|6/48|0/48|22/48|20/48|
|learner反号/24|0/24|0/24|18/24|20/24|

new_twelve的learner开发MAE右侧下降19.7%，左侧反而上升约1.0%，未达到左右分别至少10%的预定相对收益；严格TRAIN与开发能力也都失败。右learner有效反号18/24→20/24，虽右teacher反号4/24→0/24使右总体22/48→20/48，不能用总体掩盖恢复分项风险。两臂未达到800更新内的完整拟合，不能归因为数学容量不足。

|唯一TRAIN总体|old_two左|new_twelve左|old_two右|new_twelve右|
|---|---:|---:|---:|---:|
|steer MAE|0.004200|0.010842|0.008953|0.016577|
|steer max|0.011563|0.027036|0.038146|0.057164|
|drive MAE|0.046588|0.041202|0.044995|0.042030|
|drive max|0.284925|0.286098|0.352882|0.382765|

## 不能消除的混杂与边界

匹配软范围(speed≤.5m/s、cte≤.25m、heading≤4°、progress≤3m同时满足)只有左2/8、右1/8。新旧恢复对的平均绝对cte差左.445m/右.574m、heading差左.61°/右3.37°、速度差左.158/右.279m/s、进度差左1.954/右.753m。初始偏差变化、状态支持范围、种子光照和已知渲染历史变化与episode来源同时改变，不能宣称唯一因果。天气表是未改变recipe按seed重建的期望值，并非原生天气遥测。来源仍是同一Town01道路、左右方向各6个相关分布下的reset，不代表跨路/地图泛化；旧96帧也是已使用开发诊断。

按合同在离线失败后停止：新策略实时normal/black/frozen/shuffle/speed-only/fixed评测均0、保留集0、追加采集/训练0。采集确实用冻结learner驱动真实车辆并收到新图像，但不等于新模型驾驶成功，也不把未执行的消融当通过。成功单道路9/9模型和所有旧证据保留。

## 预算、回归与复现证据

总1600更新/102400曝光，两个循环计时合计40.04秒（不含加载、初始评分、进程启动及部分编译），未达到每臂180秒上限；先后执行有编译混杂，不作速度提升结论。新增空间监控2秒采样峰值147984020字节（141.13MiB），其中容器可写层峰值118730752字节，并计入20MiB日志预留，远低于2GiB。原始RGB共6789120字节；未重复导出大录像。容器已停止并删除，资源核验无任务进程或25200/25201监听，最新可用空间在本地资源报告记录；不把整个磁盘的并发使用量变化归因本任务。

相关回归802项通过：core514、Julia视觉/接口/历次诊断合同213、Python75（含5项新预算/独立reset/quota/匹配/门槛测试），预检重复不再计数。core首次命令误选根环境、测试未执行，改用CI的--project=core后通过并保留原错误log。完整神经E2E594在上一冻结阶段通过，本轮仅改采集回调/元数据及新增流程，未重复运行；embedding、diffusion、Julia1.10、GitHub CI未运行。没有权限或执行阻塞，不推送/上传。

从仓库根启动全新输出目录：

```bash
python3 e2e/carla/diversity_experiment.py \
  --client-path ../carla-client --road-evidence ../carla-road-evidence \
  --control-evidence ../carla-control-evidence --ratio-evidence ../carla-ratio-evidence \
  --scale-evidence ../carla-scale-evidence --julia /path/to/julia \
  --output ../diversity-new
python3 -m unittest discover -s e2e/carla -p test_diversity.py
```

本地`../carla-diversity-evidence/run-v1/`保留训练前contract和源码快照、12个完整reset的884张原始RGB、时序/动作/终止账本、采样前冻结的两臂manifest和hash、逐batch索引/曝光/梯度审计、两份诊断checkpoint及容器清理日志。`METRICS.json`、`analysis.log`、`native-rgb-proof.png`（每次reset一张真实选中图像）、`recovery-diversity.png`及回归日志都只保存在本地。所有旧失败和本轮失败均未删除，不从本轮结果追加搜索。
