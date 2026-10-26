# TRAIN 内部覆盖选择：v1 待执行协议与交付边界

基于 GitHub master 6189dd50ca49aa23f12b913f2a41106d83192d87，2026-10-26。
本次新增工具仅实现标准化 TRAIN
记录上的选择/统计/隔离检查。实现与测试在独立源码目录验证；没有取得原始图像、账本、可信 checkpoint 或 CARLA；
原生导出适配器与训练器接入尚未完成。不得直接把本包结果标作原生谱系核验成功。

## 已核对的历史证据（不是本轮重跑）

CARLA_ACTUAL_TRAIN_SUPPORT_RESULTS.md：1766 条来源观察，实际512图像/16episode；
左192/5episode（176教师+16learner），右192/7（176+16），直道128/4（96+32）。
全部448教师+64learner。800更新、batch64、51200曝光，每图100次；这是实际均匀
槽位曝光，不是宣称原始1766条等概率被选中。原选择算法的完整来源审计尚待接入。
报告中至少两个右弯查询的合法来源frame126不在512内；其余8个右缺口未对所有
未选来源搜索。左条件支持充分却仍有误差，不预设重采样有效。

CARLA_MULTIROAD_RESULTS.md：对照0/8、候选1/8，两臂左右弯均0/2；未达8/8。
CARLA_CAUSAL_HISTORY_RESULTS.md：左改善14.599%低于15%，右回退4.605%；失败。
当前master后续镜像与单支监督仍失败。均保留历史身份，不作新升级。

## 唯一干预与预登记选择规则

A=原 fresh.csv 的512个实际槽位，顺序完全保留，不另抽一个随机对照。
B=从相同合法来源全集选择512个不同输入。固定A中每个
(map,road,dataset,episode,side,driver)配额，并保持每个槽位的组身份。
因此左右/直道、教师/learner、来源episode权重均不变。未在A中出现的新episode
令程序拒绝，不能隐式扩池。不会指定frame126，也不读DEV六维状态或误差。

六维固定为 speed、cte、heading、progress、curvature、desired_steer。
用完整合法TRAIN各维总体标准差归一化（常量维scale=1），固定等权平方欧氏距离；
每组从SHA256(version:id)最小者开始，反复选距已选集合最近距离最大的帧。
并列用同一hash顺序；无调参/随机种子搜索/DEV反馈。该贪心算法未保证优于A，
极端状态可能过重；无论结果好坏保留输出，不另改规则。

覆盖报告以同方向TRAIN全集为查询，记录最近联合距离mean/p95/max、全部新增/
移除/未选ID、各组配额与六维范围。不能用边缘范围覆盖声称联合容差通过；也不能
用本指标断言原10个DEV缺口被填补。具体可补的联合状态/动作区间需真实全集
导出后列出新增ID及六维值；本轮没有这些数值，不编造。

## 数据接入前的硬阻塞

原机器只读：carla-multiroad-evidence/study-v3/learning/{paths.toml,fresh.csv,
fits/updates.csv}，paths.toml中全部fresh_data及其frames/control/dataset/catalog、
原生telemetry/RGB/BGRA；actual-train-support、weather-pair、identifiability证据。
用 actual_train_support.verify_loader_row 及原native_fields同等检查扩展至全部来源：
全局索引/文件/episode/帧/下一帧/驾驶来源/标签/速度/原生教师重算/图像哈希一致，
相机、完整14天气、物理与安装/步长一致。不能只改split字符串自证合法。

为每行导出严格schema（见脚本META/VARIABLES）；id须为稳定的来源身份，不能用
新的遍历顺序编号。baseline-ids必须由fresh.csv逐槽映射；保留完整512槽位证书，
不要凭方向总数推断原manifest相同。当前脚本校验结构，不验证文件字节/原生标签。
同时生成独立隔离registry：input_hashes,image_hashes,episodes=[dataset,episode],
roads=[map,road]；来自既有冻结排除身份清单，不打开保留测试图像/标签来生成它。
任何交叉整次停止，不按DEV交叉情况过滤后重选。registry完整性需外部证书保证。

先冻结协议及selector源码SHA，再生成带来源SHA的输入和选择；在任何DEV评估前
封存全部文件SHA。当前工具只生成选择，不提供“verified=true”或训练执行许可。

## 后续成对训练与验收（未执行）

两臂使用同一个可信原始3通道36626参数CNN及同一初始化；预定使用原多道路
checkpoint SHA256 4a2fbf6a91af4ae9d772823c9840a92486d99209c0f0223ae9c70cb69d532614，
不是历史12/12模型文件，也不是失败镜像/历史模型。独立fresh Adam；lr .0003、
原损失权重[1,.2]、预处理/限幅/输入完全不变，零增强。800更新、batch64、每槽100
曝光、各51200样本；共同Julia1.12.6 MersenneTwister order_seed1209001顺序。
共享优化180秒、整训练600秒；任一未完成匹配预算即不作完整成对结论。
不得追加seed/训练/中间checkpoint选择；记录并重放1600批次hash、真实梯度、
参数及optimizer保存重载、前向一致性和实际时间。训练器必须消费冻结manifest，
不能内部再抽样；这个接入尚未实现。禁用镜像/时序/速度P控制等其他干预。

沿用最近单变量实验离线门槛：候选左右MAE各下降≥15%、各≤.04、max≤.15，
drive MAE回退≤.02、明显反号不增加。门槛失败停止，不因本任务目标而绕过门槛。
既有40帧DEV只在选择与训练最终产物封存后评估，不是新独立测试。
若通过且环境齐备，才执行两臂×左右×2重复共8reset，原200主步/32准备tick、
完整天气/相机/物理/初态/种子与顺序事前封存。候选须4/4且比对照多至少2次，
无压线/碰撞/超时；这是沿用近期双弯道门槛，并非把旧四条件8/8偷偷降低。
不运行保留TEST、不自动晋升默认模型。所有失败、未准备成功、超时都保留。

每侧报告完整通过分子/分母；首次失败原始事件步/帧/route s/cte/heading及类型，
未知填null并说明，不能把最大误差位置当首次失败；全轨迹转向MAE/max、episode
级统计、各自实际轨迹（不是相同状态因果比较）；全部8episode逐行结果。另记
选择CPU秒、训练/前向/仿真墙钟、曝光、峰值内存与GPU测量口径。训练损失仅附录。

保护默认12/12模型SHA256
00727d52ee032069dbddca0a395981e766776b732387dc08cfc8059fa87a2113，及9/9模型、
旧证据、默认配置均只读；前后哈希核验。输出必须新路径，不能覆盖失败产物。

## 本轮结果

14项标准库单元测试通过；验证确定性/顺序不变性、组槽位保持、合成尾部联合
覆盖、非有限值/重复/未知字段/DEV或TEST/越界道路/隔离交叉拒绝。
没有运行仓库完整Python/Julia回归。无真实训练、CARLA、新采集、checkpoint修改。

|本轮真实指标|左|右|
|---|---|---|
|完整通过率|未执行|未执行|
|首次失败位置|未执行|未执行|
|转向误差|未执行|未执行|
|TRAIN覆盖变化|缺原始数据|缺原始数据|

计算成本只有合成单元测试约0.005秒，不代表1766行实际选择或训练成本。
尚不能判断是否值得继续训练覆盖研究；先验证真实TRAIN干预与原始证书，再执行
一次冻结实验。若覆盖提高而双侧DEV/闭环门槛不通过，记录覆盖不足以解释失败，
不继续按DEV修订本规则。

运行（先完成外部原生验证和导出）：

```bash
python3 -m unittest discover -s e2e/carla -p 'test_train_coverage_selection.py' -v
python3 e2e/carla/train_coverage_selection.py --train /verified/train.json \
  --baseline-ids /verified/baseline-ids.json \
  --isolation-registry /verified/excluded-identities.json --output /new/selection.json
```

以上只产出离线选择，不启动训练或CARLA。当前交付为代码与协议原型；不得宣称
已完成实际512来源审计、所有未选数据检索、训练器集成或真实覆盖改进实验。
