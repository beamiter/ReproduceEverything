# 跨道路失败：离线可辨识性与实现审计

基线e68b937冻结，新工作树只做离线审计，**零训练、零新增仿真**，不改变三个
策略、旧成绩或成功模型。发现完整天气未跨地图固定的实验控制缺口；没有证据将
全部驾驶失败归为唯一接口错误或严格不可辨识。

## 范围与一致性

事前协议`../carla-identifiability-evidence/protocol.json`固定每episode前10帧、阈值、
模型和距离。三个合法TRAIN清单各512帧并集896；另取旧教师60、新教师40、DEV
教师40、旧成功DEV60及两臂DEV各80，共1256记录。DEV仍是已使用诊断，未分析
TEST图像。三个模型产生3768实际输入预测+252导航反事实=4020输出，66次策略
函数批量前向；另60批/3768帧特征路径与生产路径核对。参数hash均不变，Julia
实际执行8.33秒，无梯度、优化器更新或驾驶改善结论。

输入仅64×40前视RGB、实测水平速度m/s除8、导航one-hot；CNN输出tanh归一化
转向/有符号drive。执行侧统一限幅及1.5/s转向限速。没有地图位置/曲率/误差、
teacher动作、终止元数据或图像/实际控制历史输入。RGB轴、通道、[0,1]缩放、无
镜像增强、速度与控制符号在两批一致。48源episode的相机属性、x1.5/z1.6安装、
物理参数（忽略world坐标轮位置）、0.05秒步长和28暖机帧一致。

记录3D位姿/速度、原路线与生产rear-axle教师函数重算raw/desired标签差0；
previous_actual与源帧原生控制差0。131/1256记录desired与受速率限制建议不同，
二者明确分列，训练监督static desired。旧成功12/12、control、fresh的实际DEV
输入离线/在线最大差分别1.53e-7、9.33e-8、1.96e-7。未发现这些记录的标签错位、
单位、全局符号或控制历史初始化错误；这不证明其他输入或物理闭环正确。

## 导航与可观测性

全部路线command=2且无junction点，当前是沿唯一车道行驶；“straight/2”不等于
转向必须为0，弯道使用2不是已证实编码bug。但本批没有训练或验收分叉选择、
目的地/停车能力；具体目的地/未来路径没有输入。command1/3反事实可让候选转向
最多改变.607，这些输入不在本批训练支持中，敏感性不能当语义导航正确。

1256记录有56个重复完整输入组，目标均无冲突；原三个清单1536行也无完全相同
RGB+Float32速度/导航对应矛盾目标。近邻目标差不是严格不可辨识反例；没有反例
同样不证明单帧足够。缺控制/图像历史是部分可观测性风险，但static desired不
直接依赖previous_actual限速，不能只因执行器有记忆就认定标签错误。

额外后验几何检查（非预注册收益检验）：按真实相机矩阵与名义针孔90°FOV投影
生产teacher近处追踪点，360帧均在名义视锥外，推导转向与生产raw差<=5.56e-17；
更远中心线进入视锥的最早前向弧长约4.07–5.23m。未反演镜头畸变、后处理或遮挡。
旧成功DEV60帧也全如此，因此不是失败唯一解释或任务不可观测证明；策略需要从
更远路形推断近处曲率，历史是否有帮助未验证。相机未改。

## 早期偏差与覆盖

候选fresh对固定前10帧、生产static desired目标的转向MAE：

| 来源 | 左弯 | 右弯 | 每侧episode数 |
|---|---:|---:|---:|
| 新TRAIN教师 | .0088 | .0075 | 1 |
| 独立DEV教师 | .0694 | .0265 | 1 |
| 候选实际DEV learner | .0690 | .0412 | 2 |

教师状态已出现左弯误差，不能将失败全部解释为learner滚出分布。候选DEV左目标/
预测均值−.1281/−.0590，右+.2279/+.1890，主要幅度不足，40曲线帧无预测幅度>.05
的明显反号。左两次从第4源帧起连续3帧绝对误差>.05；右一次从第5帧起，另一次
前10帧未达持续门槛。对照左右都从第1帧起达到门槛。所有逐帧案例保存，不重计旧分数。

每模型自身512 TRAIN参考、同方向、预定义RGB/conv3/dense48 RMS距离，无指标搜索。
候选DEV教师左/右RGB最近邻中位.1421/.1208，新TRAIN教师.0239/.0151；dense48
分别.0547/.0512与.00888/.00640。DEV教师dense邻居目标差MAE .0425/.0734，常集中
1个episode。它们是近邻，不是相同输入；嵌入距离及连续帧统计不能证明唯一根因。

## 确定控制缺口及最小修复

`CarlaEnvironment.seeded_weather`仅覆盖6字段；Ready固定rng321012，其余字段
来自world当前天气。实测跨地图残留如下，其余天气记录相同：

| 字段 | Town01 TRAIN/旧DEV | Town02 DEV |
|---|---:|---:|
| precipitation_deposits | 40 | 0 |
| wind_intensity | 30 | 10 |
| fog_distance | .75 | 60 |
| fog_falloff | .1 | .9 |

候选/对照在Town02内部匹配，但Town01→Town02没有完整天气控制。风/积水可能
影响图像；fog_density=0时雾距离/衰减差可能不活跃。未干预，不能说天气造成失败。
旧成绩仍是其真实条件下的结果，不能静默改写为固定天气纯地图泛化结论。

新增`weather_contract.py`与Ready显式钩子：`version=complete-v1`必须给全14字段，
缺失/未知/非有限值失败；构造独立原生WeatherParameters，不继承地图残值，也不
使用不支持的deepcopy。episode元数据记录契约。旧catalog无字段时保留legacy行为，
未来受控实验必须显式采用新契约。单元fixture及已装真实Python wheel天气值检查
通过：不同初值生成14字段差0，原对象不变；**未连接server或验证新渲染/驾驶效果**。

## 下一单变量实验：仅草案，未执行

`NEXT_WEATHER_PROTOCOL.json`：已用Town02DEV road17左右×2重复×2完整天气值
（保存的Town01/Town02），共8独立reset，<=32准备+20教师主步。3模型仅影子
推理，主动作教师；相机/物理/初始条件不改，按原实测容差验证4对，不能同seed
就当同像素。主要前10步候选MAE：两重复左改善>=.03且右回退<=.01支持此处天气
字段组合影响；全部差<.01不支持局部大效应；其余混合/不确定。少量重复不提供
普适统计结论，也不拆分4字段效应。未配对/未就绪保留，不追加reset、不训练、
不作模型驾驶评分。先处理已证实混杂，再决定是否需要视觉几何/历史干预。

## 复现与安全边界

急刹准确根因/文件/条件见[物理故障说明](CARLA_PHYSICAL_FAULTS.md)新增范围。
4/4发生在触发速度2.809–2.834m/s、Town01road22直道、model3质量1845kg/
轮胎摩擦3.5、当时固定天气与同步步长的受控缺帧/陈旧帧；此次未重跑物理实验。

```bash
# 新空目录先写protocol.json，再冻结；不覆盖旧结果
python3 e2e/carla/identifiability_audit.py --base .. --output NEW_AUDIT_DIR
JULIA_DEPOT_PATH=/tmp/juliafun-depot:/home/ubuntu/.julia JULIA_PKG_OFFLINE=true \
  julia --project=e2e e2e/run_carla_identifiability.jl \
  --plan NEW_AUDIT_DIR/paths.toml --output NEW_AUDIT_DIR/inference
OPENBLAS_NUM_THREADS=1 python3 e2e/carla/analyze_identifiability.py \
  --root NEW_AUDIT_DIR --output NEW_AUDIT_DIR/analysis.json
python3 -m unittest discover -s e2e/carla -p 'test_*.py'
```

本机`../carla-identifiability-evidence/`保存冻结清单/hash、metadata、推理proof、逐帧/
近邻CSV、后验几何和原生天气值检查。无新训练、仿真、GPU任务、推送或上传。
旧成功模型/分数不变。完整神经E2E、309项旧Julia回归及远端CI本轮未重跑；新Julia
实际前向和数值proof单列，不与历史回归混计。
