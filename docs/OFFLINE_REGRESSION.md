# 离线回归结果核对

在仓库根目录运行。先初始化所选模块的环境，再用新的输出目录执行回归。
以下例子中，第一条命令执行全部套件，第二条只读核对结果。

```sh
python3 scripts/check_all.py --jobs 4 --output /tmp/juliafun-full
python3 scripts/check_report.py --current --require-all /tmp/juliafun-full
```

## 先跑无需安装依赖的子集

完整矩阵包含 59 套检查。在 Linux 上使用官方 Julia 1.12.6、Python 3 标准库和系统 gzip 即可
运行其中 33 套，包含数值核心、车辆与轨迹示例、扩散积分、A* 穷举对照、
固定端点 jerk 投影、并联踝、DesktopVisual、运控与机器人策略记录核对和回归工具本身。
DesktopVisual 测试会启动本地 Unix 域套接字服务。测试服务在编译处理函数后
才发出就绪信号，避免高并发时把首次编译时间计入 100 毫秒的握手时限。
若该项失败，可用 `--only desktop_visual` 在独立目录中复测，并保留原始日志。

```sh
python3 scripts/check_all.py --profile portable --list
python3 scripts/check_all.py --profile portable --jobs 2 --output /tmp/juliafun-portable
python3 scripts/check_report.py --current --require-profile portable /tmp/juliafun-portable
```

`portable` 未覆盖需要额外安装包的绘图、Flux、Lux、WaterLily 或 CARLA
相关套件。报告保留 `full_run=false`，使用 `--require-all` 时会列出缺项。
若只关心部分套件，可用 `--only core,drive_lab`。三种选择方式
`--profile`、`--only` 和 `--retry-from` 互斥。

## 按 Git 改动选择回归

开发时可先看当前工作区相对某次提交涉及哪些套件。以下命令只选择其中的便携检查。
先运行前两行，若列出了套件，再执行后两行。运行和核对时使用同一个基准提交。

```sh
base=$(git rev-parse HEAD)
python3 scripts/check_all.py --changed-since "$base" --profile portable --list
python3 scripts/check_all.py --changed-since "$base" --profile portable --jobs 2 --output ../changed
python3 scripts/check_report.py --require-changed-since "$base" --changed-profile portable ../changed
```

比较已提交的分支时，可先用 `base=$(git merge-base origin/master HEAD)` 确定分叉点。
需要本地 Git 和可解析的基准提交。浅克隆缺少该提交时命令会报错。
去掉两处 profile 选项即可在全部套件里选择。

- 比较基准提交和当前工作区，包含已暂存、未暂存和未被 Git 忽略的未跟踪文件。重命名按删除旧路径和添加新路径处理。只考虑[回归输入](#记录内容)，普通说明文档、输出日志与导出的 HTML 不会触发检查。Git 忽略的本地清单不会触发选择，运行后的 `--current` 仍会核对它们。
- [选择规则](../scripts/check_changes.py)读取每个命令的 Julia 项目，并补充跨目录依赖。例如修改 `shared/flow_steps.jl` 会选择扩散和实验模块、跨模块对照、车辆实验和运动回放。修改 `scripts/apex_supervisor.py` 会选择 `runner`。Julia 源码还会触发语法和笔记本检查。未识别的输入、统一运行器或 Julia 测试包装脚本的改动会选中整个矩阵。指定 `--profile` 后，结果再与该子集取交集。
- 可以继续用 `--shard` 和 `--balance-from` 分配所选套件。不可与 `--only` 或 `--retry-from` 同用。若没有待测套件，`--list` 输出为空，执行命令成功退出且不创建目录。
- 原始 `summary.json` 的 `changes` 记录基准提交、子集、改动文件和分片前的套件。核对时 `--require-changed-since` 从本地检出重新计算范围，隐含 `--current`，允许报告包含额外套件。JSON 的 `coverage.changes.missing` 列出缺项。若还指定 `--require-profile portable`，则必须覆盖整个便携子集。

这些规则用于选择优先复测的套件，不跟踪运行时动态加载的所有依赖。新增跨模块引用时请同步更新选择规则。发布前仍建议用 `--require-all` 核对完整矩阵。

## 浏览和对照两次结果

用 [离线查看器](regression_viewer.html) 打开汇总后的 JSON。第一次运行可沿用上面的轻量结果目录。

```sh
python3 scripts/check_report.py --current --json /tmp/juliafun-portable > report.json
```

1. 从本地仓库打开 `docs/regression_viewer.html`，选择「打开 JSON 报告」，载入 `report.json`。工具读取 `check_report.py --json` 的输出。运行器的原始 `summary.json` 需要先汇总。
2. 检查执行结果、已选入的套件范围和核验状态。即使测试进程正常退出，日志缺失、统计不可用或分片重复也会单独提示。点击色块定位套件，展开行可查看来源编号、退出码和日志摘要。
3. 选择「打开对照报告」载入另一次汇总，点击「只看有变化的套件」。页面按名称匹配，比较套件是否选入、执行结果、断言统计和日志核验状态。两份报告覆盖的套件与可计数的集合相同时才显示通过断言总数的差值。新增断言也会产生差值。
4. 点击「保存离线副本」可将当前报告、可选的对照报告和查看器保存到单个 HTML 文件。报告可能包含本地路径，分享前请检查。

想核对分支改动，可在生成汇总时带上和运行时一致的基准与子集。

```sh
python3 scripts/check_report.py --require-changed-since "$base" --changed-profile portable --json ../changed > changed.json
```

打开 `changed.json` 后，展开「Git 改动」查看基准提交、改动的输入路径和受影响套件的覆盖数。点击「只看受影响的套件」可同时看到已选入和遗漏的套件。命令会对遗漏项返回非零退出码，页面也会列出名称。这里的「受改动影响」由源码路径决定，「有变化」则比较两份汇总里的测试结果。

页面不联网，显示的是汇总时已有的核验结果。要检查文件是否在导出后发生变化，请保留原始日志并重新执行汇总命令。涉及自动化时以命令退出码为准。

## 哪些套件耗时最长

下例中的 `../before` 和 `../after` 是两次独立运行的目录。第一条命令按秒数降序列出新结果。第二条按耗时差从大到小排列。第三条把两份汇总写入同一个文件，可直接用[离线查看器](regression_viewer.html)打开。

```sh
python3 scripts/check_report.py --sort slowest ../after
python3 scripts/check_report.py --baseline ../before --sort delta ../after
python3 scripts/check_report.py --baseline ../before --json ../after > comparison.json
```

点击页面上方耗时最长的三个套件之一，或在列表中选择「耗时最长优先」。对照时可选择「耗时增幅优先（秒）」。耗时差是本次秒数减对照秒数，正值表示本次花的时间更长。缺少计时或无法配对的套件排在相应列表末尾。展开套件可查看对照耗时、并发上限、Python 版本以及差值带星号或未显示的原因。「只看有变化的套件」仍按测试结果过滤，耗时波动不会改变这个筛选。

### 如何判断两次计时能否对照

- 计时从启动套件开始，可能包含首次编译、等待或超时后的清理。每项独立计时，并发执行时区间会重叠。要看整次回归的实际时长，请在运行器外计时。
- 同名套件两次都通过，日志可核验，所在来源各自在运行前后输入一致，且应有的断言统计完整时才计算差值。超时或失败的耗时可用于诊断单次运行。正在运行、未启动或启动失败的套件不显示秒数。缺失、非数值、非正或非有限的耗时均视为不可用。旧报告仍能读取。
- 两次输入摘要、并发上限、Python 版本、断言统计或完整 E2E 的优化及隔离设置不一致时，差值旁显示星号。缺少可核对的运行设置时也会标记。并发上限指每个来源自己的 `--jobs`，串行默认值为 1。即使没有星号，机器负载、Julia 版本和缓存状态也可能不同。判断性能变化时，应固定运行环境与并发度，区分冷启动和预热后耗时，并多次复测。
- `--baseline` 接受运行目录或原始 `summary.json`，可重复指定以合并对照分片或补测。两边各自保留每套最后一次选择的结果。对照报告的失败和日志缺失只影响配对，不会替换本次结果或改变本次核验条件。无法读取、格式错误仍会报错。
- `--sort` 仅用于文本表格。JSON 中 `results[].seconds` 是有效秒数，`timing.slowest` 列出按秒数降序排列的套件，`timing.unavailable` 列出没有有效耗时的套件。有对照时，`timing.comparison` 包含对照汇总 `baseline` 和按套件名索引的 `suites`。每个配对项提供 `delta_seconds` 和差异字段 `notes`，不能配对则提供 `reason`。对照汇总也包含路径，分享前请检查。

安装 Python Playwright 和 Firefox 后，可单独运行 `python3 scripts/tests/test_check_report_viewer.py`，离线验证排序、对照、旧版报告、补测原因筛选、CSV 导出和保存副本。标准库回归不依赖浏览器。

## 把同一批检查分给多个 CI 作业

用 `--shard I/N` 指定第 I 份，共 N 份，编号从 1 开始。先选套件，再按矩阵
顺序轮流分配。有待运行项时，N 不能超过选中的套件数。
`--retry-from` 没有待复测项时仍校验分片格式及 `1 ≤ I ≤ N`，
校验通过即返回 0，不创建目录。各作业使用相同的检出版本、
选择参数和分片总数，分别写入新目录。`--jobs` 只控制单个作业内的并发。

```sh
python3 scripts/check_all.py --profile portable --shard 1/2 --list
python3 scripts/check_all.py --profile portable --shard 1/2 --output /tmp/part-1
python3 scripts/check_all.py --profile portable --shard 2/2 --output /tmp/part-2
python3 scripts/check_report.py --current --require-profile portable --require-shards /tmp/part-1 /tmp/part-2
```

如果各套件耗时相差较大，所有作业可追加相同的
`--balance-from /tmp/juliafun-portable`。参考目录或 `summary.json` 应来自一次
已完成的运行，覆盖本次选择，每个所选套件均成功且有正的有限秒数。
按耗时从长到短把套件分配给累计耗时最短的作业。耗时相同的套件按矩阵
顺序分配，负载相同的作业优先选编号较小者。各作业内仍按原顺序执行。
历史耗时只用于分配工作，不复用运行结果或命令，也不保证后续实际用时。

每份 `summary.json` 在 `shard` 下记录编号、总数、分片前的套件顺序和
可选的历史耗时。读取时重新计算分配，核对实际选择。
`--require-shards` 要求同一计划的每份报告各出现一次。加上
`--require-profile portable` 可进一步防止分片计划本身漏选套件。检查完整矩阵时使用 `--require-all`。若随后用
`--retry-from` 补测失败套件，按普通合并方式核对原报告与补测报告，
省略 `--require-shards`。

在 GitHub Actions 中选择 [Verify portable regression shards](../.github/workflows/portable.yml)
并点击 `Run workflow` 可以手动执行两份轻量检查。每份使用独立的 Julia 1.12.6
用户 depot，最多同时运行两个套件。最后一个作业下载两份报告，按同一提交校验
源码、日志和分片覆盖。报告保留 14 天。

### 预估各分片的耗时

[分片规划工具](../scripts/check_shards.py) 一次列出轮转（`round_robin`）与按历史耗时均衡（`balanced`）
两套方案，复用运行器的分配规则，只读取报告。以下第一条命令模拟上面工作流的两片、每片两个并发。
第二条把四个套件分成三片，每片串行，保存两套方案。

```sh
history=/tmp/juliafun-portable
python3 scripts/check_shards.py --profile portable --count 2 --jobs 2 --balance-from "$history"
python3 scripts/check_shards.py --only core,drive_lab,runner,inventory --count 3 \
    --balance-from "$history" --json > plan.json
```

- `--count` 是分片总数，`--jobs` 是每片的并发上限，默认 1。选择范围与 `check_all.py` 相同。省略选择参数会检查整个矩阵的历史覆盖。也可用 `--changed-since REV` 配合可选的 `--profile`，或单独用 `--retry-from REPORT` 规划待补测的套件。没有待测项时返回空计划。
- 两套方案都用 `--balance-from` 指定的一份原始报告估算耗时。历史结果必须覆盖全部所选套件且这些套件都已通过、计时有效。只有 `summary.json` 也可做初步规划，日志或输入无法核验时会提醒，JSON 中 `history.verified` 为 `false`。
- `plans` 中每套方案的 `shards` 按编号列出套件和秒数。`sum_seconds` 是各套件用时之和。`estimated_seconds` 模拟按矩阵顺序启动套件，每当有并发名额空出就启动下一项，取最后一项的完成时刻。
- 若各片同时开始，最慢一片的估计用时 `peak_seconds` 决定何时能汇总。`imbalance_percent` 是最慢一片比各片平均估计用时多出的百分比。均衡分配按套件用时之和计算，并发时仍可能比轮转更慢。选方案时优先比较 `peak_seconds`。

### 用近期部分回归更新耗时

如果最近只重跑了几个套件，可以保留覆盖全部所选套件的基准报告，再用 `--refresh-from` 逐份指定近期运行目录或原始 `summary.json`。
例如 `../recent/part-1` 和 `../recent/part-2` 只覆盖部分便携套件。先规划三片，再用运行器核对第一片的套件列表。

```sh
history=/tmp/juliafun-portable
python3 scripts/check_shards.py --profile portable --jobs 2 --count 3 --balance-from "$history" \
    --refresh-from ../recent/part-1 --refresh-from ../recent/part-2
python3 scripts/check_all.py --profile portable --jobs 2 --shard 1/3 --balance-from "$history" \
    --refresh-from ../recent/part-1 --refresh-from ../recent/part-2 --list
```

- 近期报告覆盖的所选套件直接采用新秒数，其余沿用基准。只更新估计和分配用的时间，所有选中的套件仍须执行。两套方案都用更新后的时间估算，只有均衡策略会据此改变分片。
- 指定 `--refresh-from` 后，基准中的所选套件和近期报告中的全部套件都须完成并通过，计时和并发设置有效，输入稳定，日志与应有的断言统计可核验。请一并保存原始日志。单独用 `--balance-from` 做初步规划时仍可只提供原始报告。
- 近期各报告的输入摘要必须相同，可以与基准不同。可以只取其中几片，但所用分片须出自同一分配计划。也可提供未分片的报告。近期各报告之间不允许重复选择同一套件，调换顺序不会改变分配。超出本次选择的套件会列为 `ignored`，全部不相关或数据冲突时命令报错。
- `--json` 中 `history.seconds` 是实际用于规划的秒数。`history.refresh` 列出基准、更新来源、两批输入摘要和逐套更新 `updates`。每项的 `source` 从 1 开始对应 `sources`，`delta_seconds` 为新值减基准值，`notes` 提示输入、断言数和并发等差异。采用的计时来自多种并发设置时 `history.jobs` 为 `null`，文本显示 `mixed`。工具不会按并发数换算秒数。

也可将第一条命令的 `--count 3` 换成 `--max-count 6 --target-seconds 350`，
比较更新前后的[分片预算](#按资源预算选择分片数)。生成的均衡运行命令和回放命令会带齐历史参数，轮转运行命令省略两种历史参数。
手动使用 `--actual` 时，请沿用规划时的基准和更新报告。均衡分片会逐项检查实际分配所用的秒数，
各套件的计时差和对照提示按最终采用的来源计算。评估预测准确度时，应使用另一次运行的结果。

### 用多轮实测估计耗时和波动

同机同时启动多个分片时，各片会竞争计算资源。若只参考一次空闲时的运行，可能低估耗时。
用 `--sample-from` 加入多份运行目录或原始 `summary.json`，优先选与目标环境负载相近的记录。
下面用覆盖便携子集的基准、一次部分重测和另一批分片，先看典型耗时，再按各套件实测最大值安排预算。

```sh
history=/tmp/juliafun-portable
python3 scripts/check_shards.py --profile portable --count 4 --jobs 1 --balance-from "$history" \
    --sample-from ../recent/part-* ../trial/part-* --json > median.json
python3 scripts/check_shards.py --profile portable --max-count 4 --jobs 1 --target-seconds 900 \
    --balance-from "$history" --sample-from ../recent/part-* --sample-from ../trial/part-* \
    --statistic max --output-root ../ci-next
```

- 每套基准计一次，其他报告覆盖该套件才增加一次。默认 `--statistic median` 取中位数，偶数次取中间两个数的平均值。`max` 取最大值。没有复测的套件沿用基准。两种方式都逐套估计，再计算分片分配与峰值。
- 可跨版本、跨分片计划取样，允许多次重测同一套件。基准和各份报告都必须完整通过，输入稳定，日志与应有的断言统计可核验，计时和并发设置有效。所选套件的输入摘要、日志摘要、实测秒数三者完全相同时，工具拒绝重复计权。复制目录也会被识别。额外报告合计须覆盖至少一个所选套件。
- `--sample-from` 可重复使用，不与 `--refresh-from` 同用。第一条命令的 `history.samples` 中，`sources` 按参数顺序编号，1 为基准。`multiple` 是有复测的套件数。每个 `suites` 条目给出样本数、最小值、中位数、最大值和极差（最大值减最小值）。`observations` 记录来源编号、秒数、日志摘要及相对基准的条件差异，`history.seconds` 保留最终采用值。
- 第二条命令会列出可直接执行的分片命令及一次核对命令。均衡运行与 `--actual` 回放均需带上同样的样本及统计方式。回放差值为本次秒数减去逐套估计值，提示汇总样本和本次相对基准的条件差异。评估预测效果时，保留一次独立运行供回放。

例如同一套件两次实测分别为 258.47 和 528.56 秒，取中位数约 393.52 秒，取最大值约 528.56 秒。样本少时，极差只表示已观察到的波动。工具不按并发数折算耗时，取最大值也无法保证本次运行一定在预算内完成。

### 按资源预算选择分片数

还没决定将回归拆成几片时，用 `--max-count` 代替 `--count`，可选 `--target-seconds` 指定期望的峰值秒数。
下例假设最多同时运行六片，每片最多并发两个套件。先找预计能在 350 秒内完成的最小分片数，再查看不设目标时的最快方案。

```sh
history=/tmp/juliafun-portable
python3 scripts/check_shards.py --profile portable --balance-from "$history" --jobs 2 \
    --max-count 6 --target-seconds 350 --output-root ../ci-trial
python3 scripts/check_shards.py --profile portable --balance-from "$history" --jobs 2 \
    --max-count 6 --json > fastest.json
```

工具从一片开始枚举到上限，片数不超过所选套件数。每个片数都分别模拟轮转与均衡分配，增加片数有时反而会更慢。

- 若有方案达标，先选片数最少的，再选其中估计峰值最小的方案。按未舍入的估计峰值判断是否达标，等于目标也算达标。文本表格会对秒数取近似值，临界时请查看 JSON 中的 `peak_seconds` 和 `meets_target`。
- 若未设置目标或所有方案均超出目标，选估计峰值最小的方案，同速时优先用较少的片数。相同片数、相同峰值优先轮转，运行时可以省去历史文件。
- `budget.candidates` 保存全部候选，`budget.recommendation` 给出推荐方案，`plans` 展开推荐片数下两种策略的分配。目标未达仍正常输出计划，自动化时请检查 `budget.recommendation.meets_target`（达标为 `true`，未达为 `false`，未设置为 `null`）。选择范围为空时 `suites` 为空，省略 `budget`。
- `budget.bottleneck_shards` 列出最慢的分片。模型下界 `lower_bound_seconds` 取最长单套耗时和历史总耗时除以最大可用并发数两者中的较大值。目标未达时，`budget.constraint` 区分最长单套估计已超过目标（`longest_suite`）、总工作量超过并发容量（`total_work`）和两种分配均未达标（`assignment`）。估算假设各片同时启动，套件耗时保持不变。请为机器负载和调度开销预留时间。

文本末尾会列出可在仓库根目录执行的 POSIX shell 命令。在其他目录调用规划器时，显式传入的相对路径会带上调用目录，默认输出仍为相对仓库根目录的 `../ci-shards`。每个 CI 作业执行一条 `check_all.py` 命令，
汇集全部输出后再执行最后一条 `check_shards.py` 命令核对。JSON 中对应 `budget.commands` 和
`budget.verify_command`，各命令使用参数数组。命令用 `--only` 固定本次解析出的套件名，
即使按 Git 改动或补测记录选取也不会重新计算范围。请保留相同的检出版本和历史报告及其日志。
`--output-root` 只指定建议命令中的输出位置，默认为 `../ci-shards`。规划过程不执行命令或创建分片目录，
实际运行前请确认各 `part-I` 目录尚不存在。若 `history.verified` 为 `false`，仍可查看估计，但应先补齐并核验历史记录及其日志，再执行核对命令。

### 用本次记录核对计划

沿用[固定两片的配置](#预估各分片的耗时)。各 CI 作业分别执行其中一条运行命令，待两份报告到齐再执行最后一条。
若选轮转，去掉两条 **运行命令** 的 `--balance-from "$history"`，规划和核对仍需同一份历史记录。

```sh
python3 scripts/check_all.py --profile portable --shard 1/2 --jobs 2 --balance-from "$history" --output /tmp/ci-1
python3 scripts/check_all.py --profile portable --shard 2/2 --jobs 2 --balance-from "$history" --output /tmp/ci-2
python3 scripts/check_shards.py --profile portable --count 2 --jobs 2 --balance-from "$history" \
    --actual /tmp/ci-1 /tmp/ci-2 --current
```

`--actual` 自动识别分配方式，要求原始报告每片各一份、套件顺序和分片总数匹配、实际并发设置与
`--jobs` 相同。均衡分片还要求分配时用的历史秒数逐项一致。所有分片必须完成、通过且回归输入一致。
`--current` 进一步核对本次分片与当前检出。两次的所选套件都须满足[计时对照条件](#如何判断两次计时能否对照)。
缺片、证据异常或无法配对时命令报错退出，可用 `check_report.py` 逐项排查。

工具保持原分片和套件顺序，换入本次各套件的计时，重新估算各片用时。正差值表示比计划更慢。
加 `--json` 后，`actual.shards[].delta_seconds` 给出每片的差值，`actual.peak_delta_seconds` 给出两次最大值之差，
`actual.measurements` 按套件列出本次计时、差值及输入、并发、断言数等对照提示。
计划与回放都未计入排队、环境准备和调度开销。机器负载与并发度也会影响套件用时。
CI 的实际墙钟时长请以作业计时为准。

### 在同一批分片上比较三种估时方法

如果想知道哪种历史取值更接近一次独立运行，用[留出验证工具](../scripts/check_holdout.py)。
先把这批实测保留给 `--holdout`，其余记录用作历史。假设最近两轮的分片分别在
`../recent/` 和 `../trial/`，独立运行的所有分片在 `../measured/`。

```sh
python3 scripts/check_holdout.py --balance-from /tmp/juliafun-portable \
    --sample-from ../recent/part-* ../trial/part-* --holdout ../measured/part-*
python3 scripts/check_holdout.py --balance-from /tmp/juliafun-portable \
    --sample-from ../recent/part-* ../trial/part-* --holdout ../measured/part-* \
    --json > holdout.json
```

工具从留出报告读取原分片的套件、顺序和片内并发。固定这些条件，分别代入单份基准
（`baseline`）、逐套中位数（`median`）、逐套最大值（`max`）和留出实测秒数，模拟各片的完成时间。
因此数字可能与重新规划分片的结果不同。要核对原分配是否按指定历史产生，仍用
[`check_shards.py --actual`](#用本次记录核对计划)。

- 基准和样本遵循[多轮实测规则](#用多轮实测估计耗时和波动)。留出组须为同一计划的所有分片，每片恰好一份，片内并发设置和输入摘要一致，每项都须通过计时及证据核验。可加 `--current` 比对留出组与本地检出。出现重跑时，仅选通过的完整分片，单独保存失败记录。
- 同一套件的输入摘要、日志摘要和秒数均相同时，即使只重用了单项或复制了目录，也拒绝计入历史。工具无法判断记录的实际先后，需自行留出独立的一轮。
- `replay` 是按留出计时重建的结果。`estimates` 下每种方法的 `peak_delta_seconds` 为回放峰值减估计峰值，正数表示低估，`peak_delta_percent` 为该差值除以回放峰值再乘 100。比如回放 100 秒、估计 80 秒，低估 20%。`shard_mae_seconds` 是各片用时绝对差的平均值。
- `largest_shard` 和 `largest_suite` 分别指向绝对偏差最大的分片和套件。每片的 `largest_underestimate` 指出低估秒数最多的套件，无低估时为 `null`。并发时任务可重叠，逐套偏差不能直接相加解释峰值。估计和回放都不含调度开销，机器负载和编译缓存也会影响结果。

用浏览器打开[留出验证查看器](holdout_viewer.html)，载入 `holdout.json`。选择估计方法和分片，
按绝对偏差查看套件，再点选套件核对样本和条件差异。保存的 HTML 副本可离线重开，省略本地路径和摘要。
页面检查数值之间的一致性，核验原始日志仍需使用命令行。

### 离线查看分片计划

在浏览器中打开[分片计划查看器](shard_viewer.html)，点「打开 JSON」，选择
`check_shards.py --json` 生成的文件，例如[预算示例](#按资源预算选择分片数)中的 `fastest.json`。
固定片数的计划和带 `--actual` 的回放也能打开。请使用规划工具的 JSON，运行器的 `summary.json`
和 `check_report.py` 的汇总格式不同。

- 点「轮转」或「按耗时均衡」切换分配策略。条形图使用相同的时间刻度。默认选中最慢的一片，点其他分片可依次查看套件及用时。回放数据只在原执行策略下显示，橙色条表示按实测套件时间重建的用时。
- 预算表以边框标出推荐方案，目标无法达到时会说明原因。指定过 `--refresh-from` 时，「历史耗时更新」逐项列出基准值、更新值和差值，来源编号对应命令行的更新顺序。
- 使用 `--sample-from` 时，「实测波动」按极差从大到小排列，显示复测覆盖和取值方式。展开「逐次用时与条件」可查看各次用时、片内并发和相对基准的差异。
- 点「保存离线副本」可将查看器和当前计划存为一个 HTML 文件。副本保留套件名、用时和展示所需的设置，省略运行命令、本地路径与源码摘要。页面不联网，也不会执行报告中的命令。需复跑或核验证据时请保留原始 JSON、报告目录和日志。

## 准备完整矩阵

在可联网的 Linux 环境下，使用 Julia 1.12.6 和已有的 Python 虚拟环境。
先下载项目清单指定的包和绘图库运行文件。后续离线运行时使用同一个
Julia depot 和 Python 环境。核心包直接由项目目录加载，不必初始化仓库根环境。

```sh
for project in astar traj embedding diffusion rl motion unitree rpl supervisualmimic holosoma mimicnow playground pusht act tdmpc2 dl exp e2e bicycle waterlily
do
    julia --startup-file=no --project="$project" -e 'using Pkg; Pkg.instantiate(; allow_autoprecomp=false)' || break
done
python3 -m pip install -r e2e/carla/requirements-camera.txt
```

A* 和轨迹模块各自的 `Manifest-v1.12.toml` 都锁定了 Plots 1.41.10。
A* 使用 DataStructures 0.18.22，轨迹模块的传递依赖使用 0.19.7。
保留独立项目即可让两套检查加载各自的版本。首次运行可能需要较长时间
编译，尤其是并行运行多个学习模块时。大规模测试前可先运行
`--only astar,traj` 核对绘图环境。

## 机器人策略回归

用 Python 3 标准库复核四个项目随仓库发布的评测结果。两条命令读取相同的证据，任一核对失败都会返回非零退出码。

```sh
python3 examples/policy_audit.py
python3 examples/policy_audit.py --json > policy-metrics.json
```

| 项目 | [离线核验](../examples/policy_audit.py)读取的内容 | Julia 测试覆盖示例 |
| --- | --- | --- |
| [Playground](../playground/README.md) | Julia 和上游的 15 次移动、6 次手部旋转结果。区分曾经到达与最终成功，核对六个网络的最大误差 | 仓库内六个 ONNX 网络的批量与单帧前向 |
| [PushT](../pusht/README.md#逐种子对照与覆盖率复算) | 从 Julia 位姿逐步复算覆盖率，核对终止、得分和 50 个种子与 Python 摘要的差值 | 初态、关键点、几何覆盖率、扩散训练目标 |
| [BimanualACT](../act/TRAINING.md) | 逐帧读取 100 段双臂轨迹，核对奖励、首次成功及末段稳握记录，校验交接策略摘要 | 图像定位、示范、训练、策略序列化及再观察 |
| [TD-MPC2](../tdmpc2/SCRATCH.md) | 用 16 个开发初态重算检查点选择，与 20 个标准初态、100 个新初态分开。校验起身参数的来源、文件摘要、回放误差、步行条件和分组统计 | 模型更新、训练状态恢复、从零训练策略与缓冲推理的一致性 |

例如手部旋转有 2/6 次曾经到达目标，结束时保持目标的为 0/6。双臂交接的峰值奖励和末段左手稳握也分开统计。双足检查使用已存的逐回合指标，核对初始及训练后策略声明的 500 次动作、500 次环境步、零前瞻与未用官方权重。该脚本不会重新训练、运行物理引擎或从图像重新识别接触。

`--profile policies` 在上述核验和双足诊断单元测试之外，运行四个独立的 Julia 1.12 项目。首次安装依赖后可以断网执行。

```sh
for project in playground pusht act tdmpc2
do
    julia --startup-file=no --project="$project" -e 'using Pkg; Pkg.instantiate()' || exit 1
done
python3 scripts/check_all.py --profile policies --jobs 2 --timeout 1800 --output ../policy-tests
python3 scripts/check_report.py --current --require-profile policies ../policy-tests
```

统一入口对这四个 Julia 子进程设置 `REPRODUCE_OFFLINE=1`，禁用本地仿真库和下载模型的自动检测，并清除会强制仿真或指定外部路径的环境变量。报告中 TD-MPC2 的六项 `@test_skip` 会计入 `broken`。若要执行带仿真和外部权重的测试，使用各模块的独立入口。仅检查归档和双足诊断可用 `--only policy_audit`，也包含在 `portable` 中。

## G1 运控回归

`robotics` 包含 `policies` 的全部五套检查和下表的七套运控检查。使用 Julia 1.12.6 首次联网初始化后，回归不需要 GPU、MuJoCo、外部权重或数据集。在仓库根目录运行，输出目录必须尚不存在。

```sh
for project in motion unitree rpl supervisualmimic holosoma mimicnow playground pusht act tdmpc2
do
    julia --startup-file=no --project="$project" -e 'using Pkg; Pkg.instantiate()' || exit 1
done
python3 scripts/check_all.py --profile robotics --jobs 2 --timeout 1800 --output ../robotics-tests
python3 scripts/check_report.py --current --require-profile robotics ../robotics-tests
```

上面的 `--timeout 1800` 为每套测试留出 30 分钟。MotionControl 的首次编译比较耗时，安装依赖时的预编译时间另计。

`--require-profile` 按当前定义核对所有来源保留的套件，允许同时包含其他检查。缺项会使命令失败，JSON 中可查看 `coverage.profile.missing`。顶层 `coverage.complete` 仍表示是否覆盖完整矩阵。补测时把新报告放在旧报告之后。

| 套件 | 离线覆盖范围 |
| --- | --- |
| [motion](../motion/README.md) | 合成数据上的可微运动学、训练与回放、权重读取及离线评测 |
| [unitree](../unitree/README.md) | 随仓库提供的三款策略和 480 帧参考回放、分段指令积分、位置反馈计算与记忆重置 |
| [rpl](../rpl/README.md) | 观测、地形、训练更新、跨地块支撑条件和配对报告核验 |
| [supervisualmimic](../supervisualmimic/README.md) | 合成深度和训练、步态与制动、随机走停实测记录配对、检查点 |
| [holosoma](../holosoma/README.md) | G1、T1 六套 ONNX 前向、参考动作、控制时序、优化器和导出 |
| [mimicnow](../mimicnow/README.md) | G1 镜像策略、运动学、评分、自碰撞梯度、世界模型训练与课程重置 |
| [robotics_lab](../examples/robotics_lab.py) | 仅读取十份仓库内 JSON，核对双环几何、走停回合、踏石跨区统计和离线页面导出。也包含在 `portable` 中 |

直接运行各机器人包的 Julia 测试入口时，本地的环境变量和资源可能开启仿真。统一回归对 `unitree`、`rpl`、`supervisualmimic`、`holosoma`、`mimicnow` 隔离 `MIMICNOW_ROOT`、`MIMICNOW_ACTOR`、`MIMICNOW_ORACLE`、`MIMICNOW_CLEARANCE`、`MIMICNOW_WORLD`、`HOLOSOMA_ROOT`、`UNITREE_ROOT`、`RPL_ROOT`、`MUJOCO_LIBRARY`、`SVM_ROOT` 和 `SVM_TRAIN_TEST`。要重跑仿真，请按各模块说明使用独立入口。RPL 和 SuperVisualMimic 沿用模块文档中的 `-O0`。

MotionControl 的 [Mimic 和 XSoma 测试](../motion/test/mimic/runtests.jl)还覆盖混合优化器、失败采样、并行更新、动作梯度、地形终止和 XLA 启动参数。使用 G1 模型及 MuJoCo 的[仿真实测](../motion/notes/mimic.md)和 [Lux/XLA 全规模训练及上游评测](../motion/xla/README.md)单独运行。

轨迹实验室由 `motion_lab` 检查导出结果，
`motion_replay` 再用自适应积分器独立核对每个窗口。两者均属于便携检查。
`gridworld_replay` 需要 `rl` 的 Flux 环境，默认运行三个种子、两种优先级设置，
并在每次更新时对照分配和复用采样数组的训练结果。
[复现实验](../examples/GRIDWORLD_REPLAY.md)另列了不同 BLAS 内核的对照命令。

`gridworld_stability` 是便携检查，使用 Python 标准库独立核对已归档的
600 个策略检查点，并运行损坏输入测试。它不启动训练。计算输入摘要时包含
两套策略文件、各自的汇总、上一轮对应的 DSW 参考 CSV 和交互模板。
[稳定性实验](../examples/GRIDWORLD_STABILITY.md)提供从头训练、复算分组统计和生成页面的命令。

`gridworld_scale` 以标准库复核[六张地图](../examples/GRIDWORLD_SCALE.md)的 2,948 个检查点、分片覆盖及历史对照。便携模式只读取归档的策略动作和汇总，不启动训练。逐格 Q 值和抽样次数需要完整的 `policy.csv`，可在运行目录或下载包中使用 `--details` 复查。

```sh
julia --startup-file=no --project=motion -e 'using Pkg; Pkg.instantiate()'
python3 scripts/check_all.py --only motion --output /tmp/re-motion-check
python3 scripts/check_report.py --current /tmp/re-motion-check
```

## 失败或中断后复测

先用 `--list` 查看需要复测的套件。有待运行项时再使用新目录执行，
最后将原始报告与补测报告按时间顺序一起核对。

```sh
python3 scripts/check_all.py --retry-from /tmp/juliafun-portable --list
python3 scripts/check_all.py --retry-from /tmp/juliafun-portable --output /tmp/juliafun-retry
python3 scripts/check_report.py --current /tmp/juliafun-portable /tmp/juliafun-retry
```

- `--retry-from` 接受一次运行的目录或 `summary.json`。它只在先前选过的
  套件中挑选，按当前矩阵顺序执行。失败、超时、中断、未启动、日志缺失、
  摘要缺失或不符、可计数测试缺统计都会触发复测。无需复测时
  `--list` 输出为空，执行命令返回 0 且不创建目录，直接核对原始报告即可。
- 原报告的输入必须稳定且与当前检出一致。否则复测原来选择的全部套件。
  强制终止导致缺少结束记录时也会全部复测。若报告中出现当前矩阵
  已删除的套件，命令会报错，可改用 `--only` 明确指定。
- 合并时，正常响应中断并完成摘要记录的运行可以保留成功结果。需要
  所有未成功项都已有后续结果，且各保留来源的输入一致、日志可校验。
  单独核对中断报告仍会返回非零。
- 使用本次指定的 Julia 路径、运行参数和环境。若需要 `--fast-e2e`、
  `--timeout` 或 `--jobs`，请重新指定。工具忽略旧报告中记录的命令与
  绝对日志路径，按套件名称读取同目录下的普通日志文件，拒绝符号链接。

### 核对复跑结果与累计用时

如果整片重跑后全部通过，可以用 `--attempts` 查看之前哪些套件失败或超时，
以及重跑已通过项花了多少时间。将原始报告目录按从旧到新的顺序传入，各自保留
`summary.json` 和日志。顺序由调用者指定，工具无法确认两次执行之间的因果关系。

```sh
first=/tmp/juliafun-portable
again=/tmp/juliafun-retry
python3 scripts/check_report.py --verify --attempts "$first" "$again"
python3 scripts/check_report.py --verify --attempts --json "$first" "$again" > attempts.json
```

在[离线查看器](regression_viewer.html)打开 `attempts.json`，展开“重复选择”，点击套件即可查看每次状态、耗时、输入摘要前缀、并发上限与日志核验结果。

- `attempts.suites` 只列被选择多次的套件。`events` 按来源编号排列。
  各次输入稳定、日志匹配且耗时有效，才参与诊断。输入摘要、日志摘要和秒数均相同的记录只计一次。
  首条有效记录标为 `first`，后续有效记录标为 `repeat`。未启动或仍在运行、未核验、缺耗时、
  重复副本分别标为 `pending`、`unverified`、`untimed`、`duplicate`。
- 只有最后一条选择是有效复跑时才比较结果。相同输入下曾失败或超时、最后通过标为
  `recovered`。仅在其他输入下有失败或超时记录则标为 `passed_after_change`。
  无此类失败且相同输入下已有通过记录为 `passed_again`。相同输入下曾通过、最后失败或超时为
  `new_failure`。其他变化标为 `other`，无法比较时为 `insufficient`。
  这些标签描述运行器记录的结果，不能据此认定故障原因或修复效果。
- `repeat_count` 与 `repeat_seconds` 累计所有有效复跑的次数和套件秒数。
  `after_pass_count` 与 `after_pass_seconds` 只累计上一次有效记录为同输入通过的那些复跑。
  例如一次九套的整片重跑合计 681.81 套件秒，其中七套上次已通过，合计 392.95 套件秒。
  并发执行的时间可能重叠，不能把累计值当作墙钟时间或预期能节省的时间。
- 诊断与验收独立。`--verify`、`--current`、断言总数和退出码仍按最后保留的结果核算。
  旧日志缺失会显示在诊断中。复跑通过后仍应核查旧失败记录。若使用 `--baseline`，
  对照报告独立处理，不参与复跑计数。重复片号不能满足 `--require-shards`，
  请另外用最终选定的每片一份报告核验分片。

### 从多份报告生成补跑命令

已有分片与部分补测时，先按从旧到新的顺序合并，再决定还要跑哪些套件。
`--plan-retry OUTPUT` 隐含 `--current`，只读检查当前仓库和本地报告。
有待补项时，文本末尾给出两条可在仓库根目录运行的 POSIX shell 命令。
第一条用 `check_all.py --only` 运行建议的套件。第二条将新目录放在原有报告之后，
按原顺序重新核验。规划本身不会启动测试或创建目录。

```sh
work=$(mktemp -d)
first=/tmp/juliafun-portable
again=/tmp/juliafun-retry
python3 scripts/check_report.py --require-profile portable \
    --plan-retry "$work/repair" "$first" "$again"
```

例如旧报告覆盖 `core` 和 `drive_lab`，新报告只覆盖 `core`。如果只有新报告的源码匹配，
且新结果、日志和计数都合格，省略额外覆盖要求时只建议补跑 `drive_lab`。
若指定了 `--require-profile portable`，还会补上未选入的其他便携套件。

- 每套只看最后一次选择。失败、未执行、日志无法核验、应有计数缺失，或输入不稳定、与当前检出不同，
  都会建议重跑。未正常收尾的来源需要重测其仍保留的所有项。正常响应中断并保存稳定输入的运行，
  可保留其中证据齐全的通过项。判定仍比对整份输入清单，不能跨版本复用未重新核查的测试结果。
- `--require-all`、`--require-profile` 和 `--require-changed-since REV` 的缺项取并集。
  核验命令保留覆盖要求，将 REV 固定为解析后的提交哈希。只提供部分分片时，未指定覆盖范围就只检查
  实际选过的套件。若要求原计划每片恰有一份报告，请单独使用 `--require-shards`，不能与此规划合用。
- 建议的命令只使用当前矩阵中的名称和本次提供的路径。新输出目录须尚不存在。
  若出现已移出矩阵的套件，或无法计算当前源码摘要，规划会报错。需要并发、超时上限或
  特定 Julia 时可在运行命令中另加 `--jobs`、`--timeout` 或 `--julia`。
- 增加 `--confirm-recovered` 会启用 `--attempts`，对同一输入下最近一次失败或超时后
  仅通过一次的套件建议再确认。只参考去重后、日志可核验且计时有效的记录。
  第二次独立通过后不再建议确认，历史中仍能看到首次失败。

用 `--json` 可以取得 `retry.suites`、逐套原因 `retry.reasons` 和命令参数数组
`retry.run`、`retry.verify`。没有待跑项时两个命令均为 `null`。
退出码仍反映当前验收结果。未通过时为 1，仍可读取计划。仅需额外确认时验收可返回 0，
此时 `retry.reasons` 中的 `confirm_recovered` 表示建议。在 CI 中请分别检查退出码和计划内容。

### 在离线报告里核对补测清单

沿用上面的目录变量，加上 `--json` 生成带计划的报告。示例保留退出码 1 的结果，
此时仍能查看哪些套件影响验收。参数或报告格式错误需要先修正。

```sh
python3 scripts/check_report.py --json --require-profile portable --confirm-recovered \
    --plan-retry "$work/repair" "$first" "$again" > "$work/retry.json" || test "$?" -eq 1
```

用[离线查看器](regression_viewer.html)打开 `retry.json`。例如历史报告中 11 套都曾通过，
只有 2 套用当前输入重新验证，另外 9 套会标为「需补测」。展开其中一行可查看
`inputs_different`、差异文件示例和来源编号。若指定更大的覆盖范围，还会看到
未选入的必测项。只加载普通回归报告时不显示补测卡片。

- 点击「全部待办」或某项原因筛选。下拉框可单看「需补测」或「建议确认」，也可继续按套件名搜索。
  一个套件可以同时超时和缺少统计，原因计数可能重叠。已选入且需补测的套件在色带中显示为斜纹。
- 「导出可见待办 CSV」按当前列表次序，每项占一行。`suite` 为套件名，`action` 为 `retry` 或
  `confirm`，`source` 是当前保留结果的来源编号（未选入时为空）。`reasons` 用 `|` 分隔该项的
  **所有**原因。CSV 不含路径、日志或命令。
- 「查看完整计划的两步命令」始终显示完整计划，包含建议确认项，不随筛选变化。页面只显示
  POSIX shell 文本，不会执行命令。请先确认来源可信并核对路径，移动目录后应在本地重新生成计划。
- 「保存离线副本」保留完整报告、计划和可选对照，重新打开时会再次检查原因、覆盖范围与命令参数是否一致。
  计划取自主报告，对照报告不参与补测选择。HTML 中包含原始路径，分享前请核对内容。
  页面无法重新计算磁盘上的源码和日志摘要，实际验收仍以本地命令为准。

新报告用 `retry.require_all`、`retry.confirm_recovered` 记录是否要求全量覆盖和建议追加确认，
即使计划为空也会记录。旧计划仍可打开。旧版空计划没有命令，也无法推断当时是否开启这两项。

## 怎么选校验方式

| 用途 | 命令选项 | 退出成功的附加条件 |
| --- | --- | --- |
| 查阅已有记录 | 无 | 已记录摘要的有效日志均完整，旧版报告仍可读取 |
| 对照同一输入下的多份报告 | `--verify` | 所有保留套件都有可核对的日志，运行前后输入未变化，各份报告的输入一致 |
| 确认当前检出的代码能对应结果 | `--current` | 包含 `--verify`，并要求输入与当前仓库匹配 |
| 检查完整覆盖 | `--require-all` | 所选套件集合与当前 `check_all.py --list` 完全相同 |
| 检查指定子集 | `--require-profile robotics` | 覆盖指定子集的所有套件，允许额外套件。也可指定 `portable` 或 `policies` |
| 检查改动覆盖 | `--require-changed-since REV` | 通过 `--current` 并覆盖本地重新计算的受影响套件。可加 `--changed-profile portable` 限定范围 |
| 检查分片覆盖 | `--require-shards` | 同一分片计划下的所有编号恰好各一份，没有混入其它报告 |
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
核对时始终比较整份输入清单，按改动选出的新结果不能让旧版本的报告通过 `--current`。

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
  场景 JSON、CARLA 和 G1 运控的 Python 依赖清单、[G1 训练与评测版本](../motion/xla/releases.json)、车辆与轨迹两个离线示例的 HTML 模板。
  生成的 HTML 报告不参与比对。
- 运控实验室 HTML 模板及十份 JSON 输入，Unitree 三份策略、参考回放及指令样例，SuperVisualMimic 的步态参数和原始走停记录，Holosoma 的六套 ONNX 和参考输入输出，MimicNow 的四段参考动作、关节树和资源校验清单。
- R2D2 流式日志、Ape-X 训练记录、RPL 手柄输入与参考回放、SuperVisualMimic 的 ONNX 参考输出、应力测试、恢复参数和停步记录。
- 四个策略项目的测试 JSON、ZIP、原生接口源码、Playground 的资源索引和 ONNX、TD-MPC2 的权重清单，以及归档核验使用的轨迹、策略文件和结果报告。
- 排除 Git、Julia depot、缓存、虚拟环境、`.upgrade_loop` 和生成的
  artifacts 目录。G1 实验输出 `motion/runs/` 含下载的模拟器、环境和缓存，也在排除范围内。`unitree/`、`rpl/`、`supervisualmimic/`、`holosoma/`、`mimicnow/`、`pusht/`、`act/` 和 `tdmpc2/` 下的一级 `assets/`、`runs/`、`lib/` 同样跳过。Playground 跳过 `traces/` 和 `assets/` 中除 `onnx/` 外的目录。具体匹配规则可查看 [check_all.py](../scripts/check_all.py)。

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

核心测试会核对[各模块 Julia 1.12 清单](../core/test/test_environments.jl)的格式、直接依赖 UUID、依赖是否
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


## 回放干预和选点检查

`gridworld_refresh` 和 `checkpoint_selection` 均为便携检查。前者复核压缩的回放记录、实验前缀、历史种子摘要和逐种子表格。后者检查已存残差的前缀最小值、最早并列规则、严格上升筛选、回退与贪心策略表现。两套检查均不训练新模型。从逐步原始记录重算残差和抽样间隔的命令见[复核说明](../examples/GRIDWORLD_REFRESH.md)。

## 运行目录与源文件范围

核心语法检查和 Pluto 索引使用[相同的目录过滤规则](../scripts/repository_walk.jl)
跳过本地依赖、`.upgrade_loop`、`motion/runs` 等生成目录。这样保存历史代码
快照不会改变当前检出的测试数量。只有[上文列出的项目](#记录内容)会跳过一级 `runs/` 目录，其他项目中的同名目录仍参与扫描。
笔记本清单还会单独跳过普通包、测试与示例目录。

## 跨地图选点检查

`gridworld_transfer` 用 Python 标准库解压六张地图的 Q 表，核对每个时点可见的历史候选、策略图、评测结果和汇总。输入摘要包括页面模板、策略记录、分组表、六份 Q 值文件与上轮参考记录。`gridworld_picker` 运行独立 Julia 选点器的合成测试。这两项都属于便携检查。

在仓库根目录运行 `julia --startup-file=no examples/test_gridworld_picker.jl --archive evidence/gridworld-transfer` 可用 Julia 对照全部 5,510 个检查点。这个附加命令需要系统提供 gzip。详见[跨地图选点与权重恢复](../examples/GRIDWORLD_TRANSFER.md)。

## GridWorld 绕路预算

`gridworld_budget` 先用 Python 重放经过核对的 Q 表和每个起点的路线，再用 `--julia` 指定的解释器对照 5,510 个检查点的选点、回退、最差起点和所选 Q 表。该便携检查需要系统 gzip。输入摘要包括页面模板、分组结果和恢复记录。它不重新训练模型，浏览器交互和 Flux 恢复可按[绕路预算实验](../examples/GRIDWORLD_BUDGET.md)单独复查。

```sh
python3 scripts/check_all.py --only gridworld_picker,gridworld_transfer,gridworld_budget --output /tmp/gridworld-check
python3 scripts/check_report.py --current /tmp/gridworld-check
```
