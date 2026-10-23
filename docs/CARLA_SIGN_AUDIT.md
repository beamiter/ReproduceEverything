# 右侧恢复反号案例的离线审计

基线36d3df6ff3d93ffd5f3060a1791e2378e65d8d2c。本轮不采集、不启动CARLA、不训练、不运行保留集，不替换成功模型，不推送或上传。所有48个选中帧及同两个来源episode完整106帧均登记为已使用开发诊断，不能转作训练或独立测试。

## 冻结审计合同

冻结旧开发left/right learner各24帧的原清单、source hash、两个候选checkpoint和原结果；补齐同episode连续源帧，只用于持续性及实际来源动作链，不将稀疏样本当连续轨迹。原反号定义为abs(desired teacher steering)>.02且candidate raw×target<0，分母24，不要求预测幅度。另完整列target阈值0/.02/.05/.1及pred幅度0/.02/.05/.1敏感性，不重定义原结果。零预测不算反号，但可能仍有大误差。

逐帧复核RGB、速度、实际导航、teacher raw/desired/rate-limited、候选raw/requested及按原驾驶器previous推算的hypothetical submitted。候选old_two/new_twelve从未在这些来源episode执行；下一帧响应只属于原road model-1，不归因候选。原数据没有保存原始时间戳或完整3D位姿，只有连续source/target帧和固定dt合同；末端下一状态可能缺失，明确标注，不能补造。

坐标审计复用记录的route_s/cte/heading与冻结路线点作二维投影重建，核对rear-axle pursuit几何的符号和隐含轮角尺度，仅作为条件性代数一致性，不是测得3D、控制最优性或物理因果验证。右弯曲率、偏移纠偏和相对航向误差可能要求不同符号，不能把teacher反向纠偏预先视为错误标签。[官方传感器坐标说明](https://carla.readthedocs.io/en/0.9.16/ref_sensors/)采用x前/y右/z上；[0.9.16 API](https://carla.readthedocs.io/en/0.9.16/python_api/)列出VehicleControl的归一化steer范围，具体方向同时检查本地代码及已有响应记录，不据文档替代本案例物理实验。

在固定RGB上用实际速度/0/1.5/3与导航1/2/3完整交叉前向，两个checkpoint参数前后hash不变；这批TRAIN实际只有straight=2，命令1/3是分布外反事实，零速也在移动TRAIN支持范围外。报告敏感性不作唯一因果结论。固定输入输出和48个原保存预测须精确复现。每侧每臂查pixel RMS与各自encoder L2最近TRAIN邻居（全部及learner-only），报告目标/状态分布与距离，不把近似图像视作同输入，不将相邻帧当独立事件。拟合次数、CARLA启动数、保留测试数均0；发现确定bug才最小修复并另存重算，原报告保持不变。

## 复现

先用`e2e/carla/freeze_sign_audit.py`冻结合法旧开发和来源数据，再用`e2e/run_carla_sign_audit.jl`只读前向，最后用`e2e/carla/sign_audit.py`生成案例与分组报告。所有输出目录须全新，源码及输入hash在前向前冻结。原始采集数据和checkpoint不随Git发布。

## 核验结果与案例分组

原定义精确复现：左恢复两臂0/24，右old_two18/24、new_twelve20/24。共同18例无修复，新增2例，没有发现旧反号实现或标签接口的确定bug，不修改原结果。完整来源实际为左39/右67=106帧，原48帧清单不变；最初167帧数量假设在前向前由metadata/control.csv纠正并留档。首次前向在跨批次精确比较守卫停止；随后按原96帧/原顺序精确复现全部保存预测，并另量化106批次差，原错误log与源码快照均保留。相同106输入重复完全一致，两模型参数hash不变。不同批次宽度最大输出差old=2.384e-7、new=2.831e-7；不是本次18→20的来源，不把浮点批次差当模型不确定性或驾驶bug。

|证据组|观察|能支持及不能支持|
|---|---|---|
|新增小幅原始反号2例|source index7251/7253，目标+.11748/+.11248，new原始-.01481/-.02009；原历史下假设提交仍+.12235/+.12739|原定义无预测幅度下限，新增数主要是小幅原始符号偏差；候选未执行，不能据20>18宣称实际车辆更危险|
|共同大幅反号18例|完整右源轨迹3665–3703连续39帧，名义1.95秒；old预测+.386–+.447，teacher目标为负，新臂仍持续不符|不能用近零统计噪声解释；是同一相关片段而非18个独立恢复失败，也不是候选闭环结果|
|教师方向与坐标|按投影推算的二维pursuit符号在左39/39、右64/64有效raw目标一致，隐含轮角尺度约1.2217rad|支持既有公式/符号自洽；缺实测完整3D和物理动作干预，不证明teacher动态最优|
|训练目标/偏差覆盖|右8张恢复目标old负7/近零1/正0，new负2/近零0/正6；开发24帧负18/近零1/正5|多episode替换同时大幅改变纠偏方向分布，不能单归因episode数量；旧臂已有负样本仍失败，覆盖也不是已证唯一根因|
|视觉近邻|共同18例在两臂的全部TRAIN pixel/encoder最近邻均为相反目标符号；old learner-only邻居符号相符但更远|支持视觉/状态条件区分值得检验；近邻不等于相同输入，距离与错误关联不证明因果或容量不足|
|固定RGB上下文反事实|straight=2下把速度设0/1.5/3，右原反号仍18/20；换未训练导航1/3有较大输出变化|测试范围内无速度反事实解除该符号段；导航1/3列未被这批训练支持，不能当真实导航能力或唯一捷径证据|

阈值敏感性保留原分母24：target>.02时，pred幅度阈值0/.02/.05/.1对应old18/18/18/18、new20/19/18/18。新增2例只是原始预测，并非负向执行：使用原驾驶器previous控制作假设限速，两例仍为正；假设历史不是候选自己的闭环历史，不能进一步评分实际安全性。共同18例在高偏差后teacher期望反向纠偏，尽管同一状态的rate-limited teacher推荐仍为正；它们监督的是静态desired目标，不能偷换成推荐标签来宣布原模型正确。

例如source7280：正曲率约.1585/m、cte+.780m、相对航向约+.0024rad，重建目标bearing error约-.088rad，raw teacher=-.1472，而new预测+.3864。它与“右弯必须右打”的规则不同，却与当前pursuit纠偏几何一致。实际原驾驶器执行+.3184、下一source cte约+.802m；这个响应不属于new候选，也没有证明若执行teacher负动作会如何。两个选中末端帧没有保存下一source状态，均标missing；旧原始时间戳未记录，不补造。

右learner TRAIN cte范围old约+.357至+1.084m、new约-.349至+.521m，而开发最高约+.996m。新旧软状态匹配弱的事实仍成立。全部右TRAIN64张中负目标从7降至2，正目标47升至53。新右6个采集episode的移动负目标数量按episode7–12为0/0/37/0/22/4；因此在“全部六条各至少1图、总共8图”条件下，最多5张可为负，数学上无法同时保持旧7负的符号组成。这个可行性约束是具体采样合同的混杂，不是网络容量结论；不根据这次开发反馈重选图或重训。

## 后续可验证的一步

只做现有合法TRAIN的清单可行性审计：固定每侧图像数、目标正/负/近零组成和cte/heading状态格，求能覆盖的独立episode数并输出满足/不满足清单。先证明来源对照能保持纠偏覆盖，再另行冻结学习实验；不可强制六条episode同时贡献而声称只改变来源多样性。此建议本轮未执行，不新增采集、训练、架构或损失搜索，不使用保留集。

## 验证与证据

807项相关回归通过：core515、Julia视觉/接口/历次诊断合同213、Python79（含本轮4项阈值/连续性/二维反射/平移fixture），预检不重复计数。静态CARLA0.9.16 Transform绑定fixture核对yaw0/±90的forward/right向量，没有连接或启动server，不是车辆转向物理测试。完整神经E2E594、embedding、diffusion、Julia1.10、远端CI未重复运行；没有采集、模型训练、保留测试、权重写入或成功模型替换。

```bash
python3 e2e/carla/freeze_sign_audit.py --stage ../carla-diversity-evidence \
  --control ../carla-control-evidence --output ../sign-new
julia --startup-file=no --project=e2e e2e/run_carla_sign_audit.jl \
  --manifest ../sign-new --stage ../carla-diversity-evidence \
  --teacher-data ../carla-control-evidence/run-v1/teacher-data \
  --dagger-data ../carla-control-evidence/run-v1/dagger-data \
  --new-data ../carla-diversity-evidence/run-v1/collection/data --output ../sign-forward
python3 e2e/carla/sign_audit.py --manifest ../sign-new --stage ../carla-diversity-evidence \
  --control ../carla-control-evidence --road-catalog ../carla-road-evidence/run-v1/train-catalog.json \
  --predictions ../sign-forward --output ../sign-analysis
python3 -m unittest discover -s e2e/carla -p test_sign_audit.py
```

本地`../carla-sign-evidence/`保留冻结contract/input/source hash、两个源码修正记录和原快照、初次停止log、原96重放与106批次差、全部上下文反事实、pixel/encoder邻居、48例×2候选JSON、完整右24例表、轨迹图和RGB案例图。原阶段报告、数据、模型不改写；所有详细案例/图像/模型继续仅本地保存。
