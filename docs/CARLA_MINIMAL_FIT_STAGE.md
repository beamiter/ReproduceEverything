# 最小左右弯学习拟合验收

基线fe6c7a31306a64efcecbfaa0c1d23b0cd363b07e，独立分支codex/carla-minimal-fit-20261022。实际执行环境/无重复任务/GPU磁盘和原干净工作树已检查。只本地提交，不推送/上传、不启动CARLA、不更改图像预处理或渲染配置，不替换单道路9/9模型。

## 训练路径审计及冻结协议

原VisualDrivingPolicy有36626个可训练参数，三层卷积和Dense编码器、导航动作头，输出tanh；输入原始RGB Float32[0,1]、速度/8和one-hot导航。当前层无BatchNorm/Dropout，训练/推理模式应不改变固定输入输出。推理静态动作/执行器限幅在网络外，不进入训练损失。_visual_loss对2×N元素取均值，权重[1,.2]在平方前相乘，因此是.5×steer MSE+.02×drive MSE，不能误记为drive .2倍损失。desired标签为转向[-.7,.7]、signed drive[-1,.6]；tanh无法有限参数精确达到±1，但本验收采用有限误差阈值。

fit_visual_policy!每次创建Adam，单次调用内状态持续；原checkpoint保存模型而未保存优化器，不声称跨训练调用无缝resume。原加载器验证TRAIN元数据、RGB hash、source/target连续帧、teacher raw/desired/recommended与实际ledger。需要再核实实际梯度/更新、两个连续Adam步与原trainer一致、分两次调用是否不同、模式和checkpoint重载是否一致。该路径核验固定使用6个单样本更新（原trainer2步、手工同规则2步、两次重置调用各1步），单列于拟合预算。

确定性抽取8张旧合法TRAIN帧，完全不使用上一敏感性/相机诊断或保留集：teacher-data的left_thirteen_reverse_center/right_thirteen_forward_center以及dagger-data的left_thirteen_reverse_left/right_thirteen_forward_right，每episode选择route_s最接近该episode最大值20%及75%的帧（等距取先出现）。每侧4帧，含teacher入弯与learner扰动恢复。目标保持原raw模型所用desired；同时记录recommended，不混用。所有数据路径、元数据/CSV、选中图像、模型及源码hash运行前冻结。审计完整7482 TRAIN帧的实际RGB+Float32速度+one-hot输入hash；只有位完全相同的输入且目标不同才称矛盾，近似图像不算。

拟合五级独立运行：left单帧、right单帧、left四帧、right四帧、左右八帧；每级从同一a85 frozen raw checkpoint深拷贝开始，保持原架构/损失/原始像素/Adam lr=.0003。为了检验固定输入可拟合性，全部train-only随机增强关闭，不把此设置当作新的泛化候选。调用原fit_visual_policy!，不重写其更新规则。batchsize=该级N，种子66001…66005；最多各800更新/120秒，总最多4000更新/600秒拟合时间。epoch审计回调在更新前记录实际模型、梯度和上次参数变化；满足阈值即在下一更新前停止。达到上限仍失败就保留结果停止，不更换lr/损失/优化器/架构，不追加轮次。

每级成功须联合满足：原损失≤1e-4、steer MAE≤.005及max≤.02、drive MAE≤.02及max≤.05、|target steer|>.02无相反符号；梯度有限，实际CNN/参数更新得到验证。每步记录损失、左右误差/最大值/符号、CNN/总梯度、参数变化与hash、tanh饱和、时间。最终模型逐级分别存为诊断专用，重载权重/输出hash核验；不替换正式模型。只有8帧拟合，不能算泛化/驾驶成功，也不能因有限预算未收敛就断言数学不可表达。

另做一个小型确定性数值fixture（非CARLA图像，仅检查微分）：seed66000、Float64原CNN、固定2个随机tensor和有限目标，4个有非零AD梯度的参数坐标（首卷积、编码Dense、动作头weight/bias），中央差分epsilon=1e-6，绝对误差≤1e-7或相对误差≤.005。不扫描epsilon或调模型。梯度/模式/优化器路径失败则停止拟合并先定位确定bug；没有bug不强行更换配置。


## 实际结果：原路径能够拟合这些小样本

合同SHA256 `e6cfdaced4e1b1b7bcc0f8b036f9db923e4c3d78df52f8746af9e4340012a448`。原数据加载器对7482帧TRAIN的图像/帧/ledger/标签审计通过；按实际网络输入（RGB Float32、Float32速度/8、one-hot导航）hash得到7482个不同输入，未发现位完全相同输入的冲突desired目标。没有把近似图像算作重复，也不能据此证明近邻、不同语义目标或新环境完全可观测。

8帧均来自原raw模型已经接受过训练的1306帧弯道子集，是warm-start小样本记忆验收；不是随机初始化学习、独立验证或闭环评测。按道路侧各4帧，同时覆盖正负转向纠偏；目标steer约[-.28565,.27684]、signed drive约[-.01917,.18670]，未覆盖极限刹车/饱和目标。

五级均按预注册的**每级总体联合阈值**在上限前停止，共65/4000次正式拟合更新，另有6次固定优化器路径审计更新；回归中的合成fixture单列，不混计为真实训练诊断。记录的五级拟合循环时间合计约1.56s，不含Julia启动、数据加载、编译/预检，不是性能对比结果。没有追加迭代或更换超参。

| 级别 | 样本数 | 更新 | 初始转向MAE | 最终转向MAE | 最终转向max | 最终drive MAE | 最终原损失 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single_left | 1 | 11 | 0.0148872 | 0.0034119 | 0.0034119 | 0.0110474 | 8.2613788e-06 |
| single_right | 1 | 11 | 0.0073178 | 0.0004177 | 0.0004177 | 0.0011951 | 1.1579353e-07 |
| left4 | 4 | 15 | 0.0113856 | 0.0046879 | 0.0089458 | 0.0105980 | 1.8318304e-05 |
| right4 | 4 | 15 | 0.0117375 | 0.0048455 | 0.0077159 | 0.0108764 | 1.8256975e-05 |
| both8 | 8 | 13 | 0.0115615 | 0.0045917 | 0.0071834 | 0.0083094 | 1.4919233e-05 |

所有最终有效转向符号错误数0，tanh饱和数0，drive最大误差均≤.02367；首CNN梯度范数约.01246–.03082、CNN权重变化范数约.01269–.02713，全部梯度有限、每步参数hash确有变化。不是只训练动作头。steps.csv保留每一步损失、误差、梯度、参数更新量/hash。

**分项限制**：both8总体MAE=.00459169达标，但左4帧MAE=.00588314，高于.005；右4帧=.00330024。左max=.00718336，右max=.00618288，符号均正确。原合同的停止标准是每级总体，不是双侧分别过关；不能把结果写成双侧分项全部通过，也未事后追加更新。单侧left4独立拟合MAE=.00468788已通过。若要求混合模型每侧单独≤.005，当前结果未满足该额外要求。

### 微分、优化器、模式与持久化

Float64确定性fixture四个坐标中央差分全部通过；最大绝对误差约9.37e-12，最大相对误差约1.81e-10。这是四个代表非零坐标的检查，不是穷尽所有参数。原trainer连续两步与手工同规则Adam两步参数hash完全一致；两次重新调用各一步的参数与连续两步差范数.0211599，确认跨调用确实重建优化器状态，不能把旧模型checkpoint误当完整优化器resume。

五个拟合模型train/eval模式固定输入相等，保存/重载后参数与输出全部精确一致。原结构没有BatchNorm/Dropout，因此本轮未发现模式切换缺失造成的问题。所有checkpoint均标记diagnostic_only、optimizer_saved=false，仅本地保留，不替换a85或单道路9/9模型。

本轮没有发现原模型/损失/训练器的确定性bug，不实施无证据的架构/损失/优化器更换。新诊断脚本的数值字面量语法在执行前修正，原失败日志与修正前/后源码保留；输入CLI进一步使用显式TRAIN拒绝，python -O下也不能禁用保留集防护。后者不改变任何已执行拟合样本、标签或更新，没有重跑拟合。

### 支持与不支持

支持原训练路径存在有效CNN梯度、Adam状态连续、模型能进一步记忆这8张已见训练图像及中等幅度教师目标。不支持“容量必然不足”“优化器一定有bug”，也不能证明全训练分布已经拟合、随机初始化能同样学习、近似输入无歧义、跨道路泛化或闭环成功。结合此前开发输入失效，数据覆盖/分布偏移是可检验假设，尚非唯一根因；未自动启动下一轮大规模学习或CARLA。

## 验证与本地复现

本地767项回归通过：core509、相关Julia契约及视觉训练边界191、Python67。包含新增12项拟合阈值/梯度/损失/CLI测试及2项TRAIN/输出保护检查，另在python -O下验证同样拒绝非法来源。原生模拟器测试0；全神经E2E594、embedding、diffusion、Julia1.10和远端CI未运行。未推送或上传，无执行/权限阻塞。

从仓库根目录执行，使用已有Julia/NumPy环境，无需CARLA：

```bash
python3 e2e/carla/freeze_minimal_fit.py \
  --teacher-data ../carla-control-evidence/run-v1/teacher-data \
  --dagger-data ../carla-control-evidence/run-v1/dagger-data \
  --checkpoint ../carla-spatial-evidence/run-v1/raw/policy.jls --output ../fit-new
julia --startup-file=no --project=e2e e2e/run_carla_minimal_fit.jl \
  --teacher-data ../carla-control-evidence/run-v1/teacher-data \
  --dagger-data ../carla-control-evidence/run-v1/dagger-data \
  --checkpoint ../carla-spatial-evidence/run-v1/raw/policy.jls \
  --selection ../fit-new/selection.csv --output ../fit-new/fits
```

输出需新目录，不能覆盖既有证据。相邻carla-fit-evidence/run-v1包含冻结合同/selection、执行源码、输入审计、数值fixture、optimizer审计、五级逐步CSV/结果/诊断checkpoint。最终报告、源码与输入校验、旧证据保护及资源检查见carla-fit-evidence。没有新视频、采集数据或正式模型替换；科学图learning-fit.png/.svg仅本地保存。
