# 离线回归结果核对

在仓库根目录运行。先初始化所选模块的环境，再用新的输出目录执行回归。
以下例子中，第一条命令执行全部套件，第二条只读核对结果。

```sh
python3 scripts/check_all.py --jobs 4 --output /tmp/juliafun-full
python3 scripts/check_report.py --current --require-all /tmp/juliafun-full
```

## 怎么选校验方式

| 用途 | 命令选项 | 退出成功的附加条件 |
| --- | --- | --- |
| 查阅已有记录 | 无 | 已记录摘要的有效日志均完整，旧版报告仍可读取 |
| 对照同一输入下的多份报告 | `--verify` | 所有保留套件都有可核对的日志，运行前后输入未变化，各份报告的输入一致 |
| 确认当前检出的代码能对应结果 | `--current` | 包含 `--verify`，并要求输入与当前仓库匹配 |
| 检查完整覆盖 | `--require-all` | 所选套件集合与当前 `check_all.py --list` 完全相同 |
| 供其它程序读取 | `--json` | 输出结构化结果，退出条件不变 |

所有模式仍会在套件失败、运行未完成或可计数测试缺失统计时返回非零。
参数错误和报告格式错误的退出码为 2。测试或校验未通过时为 1。

例如，可以在同一个检出目录下分开运行较慢的 E2E 和其它套件，再按
时间顺序合并。下面只复测流匹配，最后一条命令同时检查覆盖和来源。

```sh
python3 scripts/check_all.py --only diffusion,exp,flow_consistency --jobs 2 --output /tmp/juliafun-flow
python3 scripts/check_report.py --current --require-all --json /tmp/juliafun-full /tmp/juliafun-flow
```

每个套件只保留最后一次选择它的运行。中断后没有启动的套件也会替换
先前的成功结果。已经完全被新结果替换的旧输入与日志不参与校验。
多份报告始终标记为 `merged=true` 和 `full_run=false`。可通过
`coverage.complete` 区分覆盖全部套件的合并报告和部分复测。

如果两批之间确实修改了代码，可先在普通模式下查看各套件最后的诊断。
若要得到当前版本的严格全量结果，请在同一输入下重跑完整矩阵。
比较的是整份输入清单，工具不会自行推断某项改动是否只影响部分套件。

## 记录内容

`summary.json` 的 `inputs` 记录相对路径、逐文件 SHA-256、汇总摘要
及结束时的摘要。文件路径和内容决定结果，仓库绝对位置、修改时间和
Git 分支名不参与计算。运行前后增加、删除或改写的输入列在 `changed`。
当前输入范围为 `juliafun-offline-v1`。

- Julia、Python 源码及 XML 模型。
- `Project.toml`、`JuliaProject.toml` 和普通或带 Julia 版本号的
  Manifest。计入本地存在但被 Git 忽略的锁文件。相同的提交在不同机器上
  可能解析出不同的依赖版本，因此要在初始化环境后比较。
- 踝关节验证配置、`docs/NOTEBOOKS.md`、CARLA 基线配置、
  场景 JSON、Python 依赖清单和离线轨迹示例的 HTML 模板。生成的 HTML 报告不参与比对。
- 排除 Git、Julia depot、缓存、虚拟环境、`.upgrade_loop` 和生成的
  artifacts 目录。具体匹配规则可查看 [check_all.py](../scripts/check_all.py)。

每套退出后记录其日志摘要，整个矩阵结束时重新核对。若成功套件的日志
在本轮结束前已经变化，运行器会报告 `log_error`。移动报告时请把日志
与 `summary.json` 放在一起。汇总工具只从报告目录读取相应套件名的日志，
忽略此前的绝对路径和输入清单中记录的路径。修改、丢失或摘要无效的
日志不会贡献通过项数。示例和数值审计即使没有断言总数也会核对日志。

## 结果边界

`status` 说明命令运行结果，`verification.verified` 说明文件比对结果。
一次失败的测试也可以有完整的来源记录。反过来，旧测试全部成功也可能
因为没有记录摘要而无法严格校验。`verification.inputs` 为 `mixed` 时，
各来源对应不同的输入。`different` 表示与当前检出目录有差异。
`changed` 表示同一次运行的开始和结束存在差异。

这项核对用于发现误用旧日志、搬移时遗漏文件或混用源码版本。工具只在运行
前后读取输入，运行中短暂修改又复原的内容可能不会被发现。
它不验证签名、外部数据集、设备、操作系统、实际加载的动态库或解释器
二进制文件，也无法证明有人没有同时改写摘要和日志。Python 版本单独
记录在原始报告中。所用 Julia 可在各套命令和项目清单中进一步核对。

## Julia 1.12 学习模块的版本清单

`embedding`、`diffusion`、`dl`、`rl` 和 `exp` 各自带有
`Manifest-v1.12.toml`。它们保留原项目的直接依赖和兼容范围。用 Pkg
初始化时仍指定原来的模块目录。已有本地普通清单可以保留。Julia 1.12.6
在仅有版本清单以及两种清单同时存在的独立副本中，都选择了对应的
版本清单，离线初始化后未改写任何一份清单。

如果同一目录的 `Manifest.toml` 与带版本号的清单逐字节相同，输入清单
只计后者。重复的普通清单路径会单独列在 `inputs.duplicate_manifests`。
内容不同则两份都计入。不同模块即便使用相同的包版本也独立核对。

第一次比对两个检出目录时发现，`embedding` 与 `diffusion` 从空环境
初始化后多出普通清单。另三个模块的间接依赖出现以下差异。

| 间接依赖 | 训练时使用 | 当次重新解析 | 模块 |
| --- | --- | --- | --- |
| SciMLPublic | 1.2.3 | 1.2.4 | dl、rl、exp |
| SpecialFunctions | 2.8.0 | 2.8.2 | dl、rl、exp |
| CommonWorldInvalidations | 1.1.1 | 1.1.2 | exp |
| Static | 1.4.4 | 1.4.5 | exp |

版本清单采用原训练环境中的解析结果。另两个项目使用独立初始化生成的
清单。固定后，用仓库文件建立新副本并离线初始化，两边的 480 项输入
一致。使用相同实验源码复测，DQN、PPO 和 15 组错位替换训练的完整
输出在上表中的两种环境之间也完全一致。这一结果只覆盖这些 CPU 实验。

核心测试会核对七份 Julia 1.12 清单的格式、直接依赖 UUID、依赖是否
齐全和路径可移植性。该结构检查不代替 Pkg 的解析。E2E 原清单含额外
GPU 依赖，初始化时仍可能显示项目哈希警告，原因及保留范围见
[E2E 环境说明](../e2e/OPTIMIZATION_REPORT.md)。

## E2E 运行方式

默认的 `full_e2e` 使用 Julia 原有编译设置。完整测试包含 36 个按固定
顺序加载的文件。每个文件开始和结束都会刷新日志。发生长时间编译时，
可以直接查看 `full_e2e.log` 里最后一条 `JULIAFUN_E2E_START`。
`JULIAFUN_E2E_FINISH` 记录本文件的耗时、累计分配字节数和编译时间。
分配量与峰值常驻内存是不同指标。

```sh
python3 scripts/check_all.py --only full_e2e --output /tmp/e2e-reference
python3 scripts/check_all.py --only full_e2e --fast-e2e --output /tmp/e2e-quick
JULIAFUN_E2E_ISOLATED=1 python3 scripts/check_all.py --only full_e2e --timeout 3600 --output /tmp/e2e-isolated
```

- `--fast-e2e` 只给 `full_e2e` 加上 Julia 的 `-O0`。完整断言和输入
  保留。编译设置会影响浮点舍入，核对历史训练数值时建议使用默认设置。
- 默认聚合测试复用同一套模型定义，各测试模块仍有独立的局部变量和测试
  数据。视觉测试需要注入额外渲染函数，保留独立模块。单独执行其它
  测试或命令时也独立加载。需要逐模块排查时使用
  `JULIAFUN_E2E_ISOLATED=1`。
- `summary.json` 的 `e2e_settings` 记录优化与隔离选项。
  `check_report.py` 会显示最后保留的 E2E 结果对应的选项。
  `--current` 检查输入文件，编译选项另列。
- 本地完整 E2E 默认 2,400 秒，其它套件默认 900 秒。
  `--timeout` 覆盖所选套件的时限。CI 的 E2E 作业时限为 45 分钟，
  另包含安装依赖与 Python 检查。CI 保留默认编译设置。
