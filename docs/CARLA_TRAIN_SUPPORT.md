# 现有TRAIN的纠偏匹配可行性

本轮基线3198a4d473d39e99c3d67af28bdfedaec9e95aa2，仅审计清单，不训练、不调用模型、不启动CARLA、不采集、不推送或上传。旧证据和成功单道路模型保持不变。已使用开发分布只作诊断参照，不选其帧训练；不读取保留集。

## 事前固定的来源与规则

来源为原teacher-data、dagger-data和12次独立reset的新learner数据。沿用scale_data中已冻结的TRAIN/开发episode分类，不把dataset.toml全局train标记误作每个episode都可重新训练。旧teacher每侧2个TRAIN episode、旧learner每侧1个TRAIN episode，新learner每侧6个TRAIN episode；teacher轨迹不能代替learner状态来源来凑恢复独立事件。先汇总全部合法TRAIN，包括静止帧；匹配只用speed>.5m/s的learner状态原始图像。相邻帧不是独立事件，独立reset也不代表独立道路或天气分布。

锚点固定为上轮ratio旧128图像池中的每侧8张合法TRAIN恢复图，不能看本轮结果换锚点。目标是新组每侧8张唯一图像、至少3个独立reset；旧组仍每侧1个episode，是来源数量对照，不能估计旧组的多episode方差。共同112张teacher图保持不变。两侧都满足才可输出完整未来128/128清单；本轮不据此训练。

严格匹配必须同侧、同road/lane、同learner来源角色、目标符号类别一致（negative<-.02、near_zero含±.02、positive>.02），并同时满足绝对差：速度≤.25m/s、cte≤.15m、heading≤2°、进度≤1m、desired steer≤.05、desired drive≤.1。禁止重复RGB；同episode选帧至少间隔3源帧。目标幅度和状态进入匹配/诊断，绝不进入策略输入。

预注册两个分别报告的profile：state使用上述所有硬容差；state_weather再要求seed recipe期望cloudiness差≤5、sun altitude≤5°、sun azimuth最短圆周差≤15°。后者不是实测天气或像素等价证明；前者明确未控制光照，不能偷偷在后者失败后将前者称因果可比。两者均事前固定，不事后放宽。

库存统计按左右/符号/teacher或learner/来源族/episode报告帧数、唯一RGB、完整实际策略输入hash、速度/cte/heading/进度/天气范围。联合状态格只作描述，不能以同格或近邻相似替代严格逐对容差。TRAIN/开发episode、RGB与实际输入hash交叉必须为0。

本机现有SciPy不含milp，未安装新依赖。采用至多8锚点的确定性精确搜索与二分匹配上界：先求不含时间间隔/episode约束的最大匹配上界，再搜索受约束最大部分匹配及完整8对/≥3episode目标。候选按标准化L1差和UID排序、锚点按约束最少优先；每个query最多100000节点或5秒，共最多8query。耗尽预算必须报未定，不能把未找到当不可行；不再加预算或换容差。最大部分匹配数、完整episode目标和未覆盖锚点分别保存。

若可行，冻结两臂manifest/hash，标明可检验状态匹配下的来源变化，仍不保证视觉等价或唯一因果。若不可行，按可证明上界给出至少缺多少独特frame slot和独立reset的必要下界，以及具体状态/目标/来源缺口；下界不是物理可达或充分采集量。给出待批准的有界采集协议草案，本轮不执行。

## 运行入口

```bash
python3 e2e/carla/train_support.py --action freeze --output ../support-new \
  --teacher-data ../carla-control-evidence/run-v1/teacher-data \
  --dagger-data ../carla-control-evidence/run-v1/dagger-data \
  --new-data ../carla-diversity-evidence/run-v1/collection/data \
  --reference ../carla-ratio-evidence/run-v1/pool.csv \
  --development ../carla-ratio-evidence/run-v1/development.csv
python3 e2e/carla/train_support.py --action audit --output ../support-new
python3 -m unittest discover -s e2e/carla -p test_train_support.py
```

freeze先保存来源metadata/hash、规则、源码快照，audit拒绝覆盖已有结果。所有原始图像、逐帧库存、匹配清单、缺口和详细报告仅本地保存。

## 实际库存与隔离

审计现有8366条来源动作账本，其中合法曲线TRAIN1730帧、已使用开发460帧、其余6176条非曲线不进入候选。1730个TRAIN RGB及完整策略输入hash均唯一，来自18个episode；1475帧速度>.5。连续图像虽hash不同仍高度相关，不能当1730个独立事件。匹配锚点来自固定TRAIN池，不取开发帧。旧96帧开发仅作为已使用分布参照，TRAIN/开发episode、RGB和完整实际输入hash交叉均0，没有读取保留集。

下表包含静止帧，不能与只用移动帧的匹配池混为一谈。source weather是每episode种子recipe的期望值，不是实际天气遥测；完整范围、种子和episode级统计在本地库存报告。

|方向/来源|帧数/唯一RGB|episode|移动帧|目标负/近零/正|
|---|---:|---:|---:|---:|
|左旧teacher|402/402|2|374|340/36/26|
|左旧learner|100/100|1|86|0/0/100|
|左新learner|518/518|6|434|382/50/86|
|右旧teacher|304/304|2|276|0/53/251|
|右旧learner|40/40|1|26|24/16/0|
|右新learner|366/366|6|279|63/51/252|

## 匹配结果：原固定对照不可行

|profile/方向|锚点8图的最大部分匹配|实际可用新episode|完整8对且≥3episode|必要新增frame-slot下界|必要新reset下界|
|---|---:|---:|---|---:|---:|
|state/左|0/8|0|不可行|8|3|
|state/右|3/8|3|不可行|5|至少1|
|state_weather/左|0/8|0|不可行|8|3|
|state_weather/右|0/8|0|不可行|8|3|

全部query在冻结预算内完成，没有超时或事后改容差。左8锚点无任何合格边，右仅3锚点有边且找到3个不冲突配对；“有边锚点数”上界与可行配对下界相等，独立复核证明最大0/3。天气层两侧均无边。这个证明不依赖穷举搜索是否碰巧找到解。三对只保存为诊断partial-pairs.csv，不是可直接训练的完整manifest，没有输出old128/new128对照。

右3对来自新episode10/12/9，最大差分别为：速度.23103m/s、cte .07809m、heading .028783rad（约1.649°）、进度.68775m、steer目标.02543、drive目标.04529，均满足state差限。但期望cloudiness差最大33.705、sun altitude差27.214°、sun azimuth最短差149.444°，不满足独立预设的天气层；不能以state匹配称视觉等价。

上述0/3针对冻结8锚点，并非所有可能小样本设计的普遍不可能性。对全部合法旧/新移动learner帧作同规则的逐点共同支持描述：左86旧帧中8帧、434新帧中9帧参与14条合格边，涉及3个新episode；右26旧帧中5帧、279新帧中7帧参与10条合格边，涉及3个新episode。右侧即使更换锚点也只有5个旧帧存在合格邻居，仍小于8；没有据此事后改用更小N。加入天气后，全部移动learner帧两侧共同支持均为空。二维图和联合状态格只是投影/描述，严格共同支持始终使用所有硬条件。

## 具体缺口与待批准草案

state左缺8个正纠偏需求：desired steer约+.042至+.201，cte -.707至-.351m，speed .731–2.833m/s，progress .021–12.027m，heading约-4.11至+7.44°。新TRAIN有正标签却没有满足这些锚点全部条件的帧，不能仅补正标签总数。

state右缺5个负纠偏需求：desired steer约-.329至-.195，cte +.625至+1.084m，speed 2.931–3.054m/s，progress 1.368–3.778m，heading约-1.69至+8.63°。每slot的完整硬范围、被排除锚点、个别条件失败数量及最近解释候选均保存；最近候选不是严格匹配。采集必要下界不是充分数量，更不是物理可达保证。天气层缺全部16个slot及每侧至少3次合格新reset。

本地COLLECTION_DRAFT.json/md仅为下一任务审批的协议草案，不执行。若以后获批：现有官方CARLA/Epic/Town01 road13正式相机/物理/控制设置，左右各最多3次完整actor/sensor重置、各最多100tick，共最多600张原始RGB，2GiB新增空间/15GiB可用守卫，保留runtime40GiB启动门槛。固定原road learner驾驶，teacher只查询当前帧标签；导航2/速度/RGB为唯一策略输入。

左初始offset/yaw建议(-.35,-2)、(-.30,-2)、(-.40,-2)，右(.35,2)、(.30,2)、(.40,2)，重用左321011/右321012 weather seed控制原recipe的期望光照。每次仍是完整物理reset，重复seed不代表独立天气。记录真实天气、相机属性、完整3D车辆/相机位姿、帧号/时间、全部动作/标签及失败终止，补足旧元数据限制。目标slot由当前冻结标准给出，仅影响采样/评分，不能输入策略。若实际learner轨迹无法安全覆盖，停止，不追加第4次、不更换阈值、不用teacher帮助冒充同类数据；未来重审完整匹配前不训练。本轮没有运行任何这些调用。

## 回归和证据

601项相关回归通过：core515、Python86（含本轮7项符号边界、圆周角、联合硬条件、匹配上界、源帧间隔、独立episode、重复RGB及预算未定测试；预检重复不计）。没有Julia或生产推理代码变化，未重复运行E2E神经/其他Julia模块/Julia1.10/远端CI。初始单元fixture中.65-.5的二进制边界改为0到.15的直接边界fixture，发生在freeze前；未改变硬容差或实际数据结果，原log保留。

本地`../carla-support-evidence/`保存冻结contract/source、1730帧合法TRAIN库存、全部来源hash、符号/状态/天气/episode汇总、两层逐锚点排除与3对部分匹配、独立上界证书、全部移动帧共同支持、缺口草案及图表。无策略前向、学习实验、CARLA启动、采集或权重写入；清单不可行不等于驾驶能力变化，也不能断言其他预注册设计不可行。
