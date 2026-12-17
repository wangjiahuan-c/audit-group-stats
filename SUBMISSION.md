# 可复核的组间比较 · audit-group-stats · C1

## 好任务

科研人员需要知道组间差异有多大、在哪些条件下可信。误删一次独立观测、把两张副本拼在一起或错配一次随访，都可能改变结果。这里聚焦连续指标的独立组和配对比较，让每个分母都能沿清洗表追溯到源记录，让结论同时具有方向、单位和不确定性。

## 好作品

将整个目录交给支持 SKILL.md 的 Agent，要求它按案例字典分析真实数据并核对结果。指令见 [SKILL.md](SKILL.md)。计算脚本只需 Python 3.10+、NumPy、pandas、SciPy 1.11+、Matplotlib 和标准库 SQLite。使用已有科学 Python 环境即可。以下为可选的本地复现环境和最小调用，实测 Python 3.12.13。依赖来自 PyPI，脚本及示例均随包提供，不需要网络服务。

```sh
python -m pip install numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 matplotlib==3.11.2
python -B scripts/run.py example.json demo-output
```

### 示例与手算核对

[示例输入](example.csv) 中 id 是独立样本键，arm 是组别，response 是长度，单位 mm。按 [示例计划](example.json) 处理，同键同值只留首条，NA 为缺失。10 行中第 5、10 条数据记录分别为重复与缺失。有效的 A 组为 1、2、3、4，B 组为 2、3、4、5。

**以下仅为示例输出**。两组均值 2.5 和 3.5 mm，样本方差均为 5/3 mm²。A 减 B 为 −1.00 mm，标准误 √(5/6)，Welch t(6) = −1.0954，双侧 p = 0.3153，95% CI [−3.2337, 1.2337] mm，Cohen d = −0.7746。小样本区间跨零，现有证据不足以确定总体方向。缺失的 B 组观测可能导致偏差。未给实际意义阈值，不能断言等效。用未舍入结果复算，示例展示值允许最后一位舍入误差。

### 如何换成自己的数据

将示例计划复制到工作区。路径按命令运行目录解析，末参数使用新目录以免覆盖证据。每次运行只分析一个端点。分组先用 `describe`。连续关系直接用 `continuous`，从 `primary.x` 和 `primary.y` 读描述，无需分组。

| plan.json 键 | 类型 | 条件与默认值 | 示例值 | 使用条件与处理 |
|---|---|---|---|---|
| `case_id` | 字符串 | 必填，无默认 | `"groups"` | 原案例标识，照录。 |
| `file` | 字符串 | 必填，无默认 | `"data.csv"` | UTF-8 分隔文本，或单独使用的 .db、.sqlite、.sqlite3 静态快照。 |
| `sep` | 单字符 | 可选，默认逗号 | `"\t"` | 文本分隔符。 |
| `header` | 布尔 | 可选，默认 true | `false` | 无表头才设 false，保留第一条数据及 ID 前导零。 |
| `columns` | 字符串数组 | header=false 必填，无默认 | `["id","x","y"]` | 按字典顺序给出全部列名，非空且唯一。有表头时忽略。 |
| `value` | 字符串 | 必填，无默认 | `"y"` | 连续结局列。 |
| `unit` | 字符串 | 正常分析必填，缺失转复核 | `"mm"` | 结局单位。量纲为一也明示。 |
| `method` | 字符串 | 必填，无默认 | `"welch"` | describe 仅描述，welch 比较独立均值，classic 用合并方差，rank 比较独立分布，paired 用配对 t，continuous 分析连续关系。 |
| `design_basis` | 字符串 | 推断必填，缺失仅描述 | `"每行一个独立样本"` | 说明单位为何独立或如何配对。 |
| `group` | 字符串 | 非 continuous 必填，无默认 | `"arm"` | 分组列，配对时为条件或时间点。 |
| `levels` | 字符串或数值数组 | 非 continuous 必填，无默认 | `["A","B","C"]` | 按比较方向列出，转字符串精确匹配，不重复。配对限两水平。 |
| `allow_outside_levels` | 布尔 | 可选，默认 false | `true` | 列表外组仍排除，默认转复核。仅任务明确指定子集时设 true。 |
| `subject` | 字符串 | paired 必填，无默认 | `"id"` | 配对长表的个体列。唯一键通常由个体和时间点构成。 |
| `predictor` | 字符串 | continuous 必填，无默认 | `"x"` | 连续自变量列，与 value 不同。 |
| `predictor_unit` | 字符串 | 可选，默认 ? | `"mg"` | 无量纲填 1（字符串），未知标 partial，斜率暂不解释。 |
| `missing` | 对象 | 可选，默认 {} | `{"y":["NA","-99"]}` | 逐列缺失字符串数组。去首尾空格，空串及 SQL NULL 缺失，其他非数值单独标记。 |
| `range` | 数值数组 | 可选，默认不限 | `[0,120]` | 结局合法闭区间。仅按字典排除越界值，合法的零应保留。 |
| `key` | 字符串数组 | 可选，默认 [] | `["id","arm"]` | 真实唯一键。同键同值保留首条，同键冲突隔离整键。 |
| `drop_exact` | 布尔 | 可选，默认 false | `true` | 无键时只标记全行重复，明确允许时才设 true 留首条。有键时忽略。 |
| `database` | 字符串 | 可选，默认无副本 | `"data.db"` | 双源时 file 放文本，此处放 SQLite 快照路径。 |
| `table` | 字符串 | 使用 SQLite 必填，无默认 | `"obs"` | 原表名，脚本在只读副本查询整表。 |
| `primary_source` | 字符串 | 可选，默认未指定 | `"database"` | csv 或 database。单源用该源。双源未指定且对账通过时用 CSV，冲突时暂停推断。 |
| `compare` | 字符串数组 | 双源对账必填，缺省 [] | `["id","arm","y"]` | 两侧同名列，覆盖结局、分组或预测列、配对个体和所有键。漏列不能通过。 |
| `numeric` | 字符串数组 | 可选，默认 [] | `["y"]` | 对账数值列。字典确认整数分组时把组列也列入，非键组码 1 与 1.0 统一。组、键、个体不用容差。 |
| `atol` | 数值 | 可选，默认 0 | `0.1` | 非负有限绝对容差，与数值列同单位。 |
| `rtol` | 数值 | 可选，默认 0 | `0.0001` | 对称相对容差，0 ≤ rtol < 1。 |
| `compare_atol` | 数值 | 可选，默认 0 | `0.1` | 兼容旧计划，同 atol，仅未写 atol 时读取其值作为容差。 |
| `compare_rtol` | 数值 | 可选，默认 0 | `0.0001` | 兼容旧计划，同 rtol，显式 rtol 优先。 |

**三个计划示例**（列名、单位与设计依据仅供示意）。独立两组 CSV，多组时按预定顺序扩展 levels。

```json
{"case_id":"groups","file":"data.csv","value":"y","unit":"mm","group":"arm","levels":["A","B"],"method":"welch","design_basis":"每行一个独立样本"}
```

CSV 与只读 SQLite 对账，指定库表驱动估计。

```json
{"case_id":"groups","file":"data.csv","value":"y","unit":"mm","group":"arm","levels":["A","B"],"method":"welch","design_basis":"每行一个独立样本","database":"data.db","table":"obs","primary_source":"database","compare":["arm","y"],"numeric":["y"],"atol":0.1}
```

无表头连续关系，列序来自字典。

```json
{"case_id":"dose","file":"dose.csv","header":false,"columns":["id","x","y"],"key":["id"],"value":"y","unit":"mV","method":"continuous","predictor":"x","predictor_unit":"mg","design_basis":"每行一个独立样本"}
```

对账核对清洗前元组及重数，按 missing 统一缺失，数值默认精确匹配。容差判据为 `abs(a-b) ≤ atol + rtol × max(abs(a),abs(b))`。完整非空且双侧唯一的键优先，否则先比精确多重集。单数值列按其余字段分组，对组内全部有效数排序配对。多数值列只接受精确抵消后双向唯一的匹配，歧义记入 `ambiguous_unresolved`。异名列或不同量纲需另写映射并复核。

### 结果如何读

- 先读 `analysis.json`。`status=ok` 表示完成本次计划。`partial` 也正常退出（0），看 `review`、`primary.blocked`、`query_error`、`csv_error` 或 `plot_error`。不可恢复的参数、JSON、输入或输出错误非零退出，能写时记录 `failed` 和 `error`。不得覆盖原目录。
- source.* 为输入副本，raw.csv 为读取快照，audit.csv 用从 1 开始的数据记录号与之关联。clean.csv 给出实际分析行，回连 raw.csv 可恢复全字段。plan.json、脚本副本、analysis.json 的来源哈希、软件版本和流程计数支持重放。复制到其他设备时将计划中的输入路径改到对应快照，并在新目录重跑。涉及数据库时保留 query.sql、sql_rows.csv 和字段结构。
- `primary_source_used` 标明估计来源，`raw_source` 对应 raw.csv。主源不可用（`primary_source_available=false`）或未指定且对账失败时，不做正式比较。`provisional_by_source` 为各源按缺失码处理后、筛选前有限结局的 n 和均值。查看 `reconciliation` 的策略、两侧未匹配数、漏列和歧义，按 `recovery_steps` 处理。已指定且可用的主源遇副源冲突仍保留主源估计，整次交付标 partial。
- `flow` 为互斥计数，缺失另计。按排除前 `by_level_raw` 和排除列表外组后的总数检查损失，`outside_levels` 列出范围外组。`denominators` 列原始行、非缺失唯一键数（配对按个体，无键未知）、纳入行和有效对数。`blank_lines` 记跳过的纯空行。`primary` 保留离群记录，`sensitivity_no_flags` 用于比较排除后的结果。
- 组内给 n、均值、样本标准差、线性分位数、范围、偏度及均值 t 区间。Shapiro-Wilk 限非常量且 3 至 5000 个观测；独立组用以中位数为中心的 Levene，配对看差值。distribution.png 的箱体为 Q1 至 Q3，线为中位数，须延伸到 1.5 IQR 围栏内的最远观测，散点显示全部纳入值。配对图以线连接个体。组内或差值有至少 4 个数时才标记围栏外记录。主分析保留，敏感性分析排除标记行或整对。
- contrasts 的方向是 first 减 second。原单位差用对应 t 区间。独立 d 用合并标准差，g 为小样本近似校正，配对 dz 用差值标准差。三组以上先看 omnibus，Welch 用逆方差加权和近似自由度，描述性 η² 为组间平方和占总平方和之比。秩路线报告 Kruskal-Wallis 和 (H−k+1)/(N−k)，两两 Mann-Whitney 配 Cliff δ（胜率减负率）。并列较多且样本很小时另做置换校验。
- p_holm 校正同一端点所有组对，区间为逐项双侧 95%，不能当同时置信区间。d、dz、δ、描述性 η² 采用组内或整对差值的百分位自助法，种子 1729，2000 次，有限结果不足 1900 次不报区间。小样本时分位区间不稳定。零方差、组缺失、字段冲突、未明单位或设计等查看 blocked、review、error。单组筛选后损失过半会暂停推断，这是复核提示线。数据库失败或对账不一致时 CSV 结果仅供暂查。解决问题后另建目录复跑。
- 连续分析按 x、y 完整行绘散点，`primary.continuous` 给带截距的一元 OLS、斜率 t 区间、R²、Pearson r（n≥4 且非完全相关给 Fisher z 区间）和 Spearman ρ。斜率推断假定独立、线性、同方差。用 clean.csv 的 fitted 与 residual 检查残差。两轴分别按 IQR 标记，损失过半转复核。小样本秩相关的渐近 p 需置换复核。
- `primary.independent_check.ok` 对所有 t 对比复核差值、t、自由度、p 和区间，对秩比较核对 U 与 δ，对连续关系核对斜率及两种相关系数。`conclusion_frame` 给两组对比或斜率，多组给总体检验、效应量、各组 n 及 `precision.significant_holm` 组对。默认 0.05，按案例阈值重读全部 p。未显著不等同于等效。`definitive=false` 时不作确定推断。
- 该工具适合少量组别、可放入内存的静态表。聚类相关、复杂纵向研究、生存模型等须另选方法。最终由 Agent 按真实契约汇总，不能用计算脚本退出码代替验收。

## 好效果

本机只读 scikit-learn 1.10.0 自带的 Iris 和 Wine CSV 做独立数值复核，按 target 分组取第一列，使用相同输入和独立行假设。与 statsmodels 0.15.0 的 anova_oneway、multipletests 和 SciPy 1.18.1 的 ttest_ind 交叉检查，总体 F、自由度、p、各组对 t、区间和 Holm 校正 p 在相对容差 1e−9 内一致。复核只针对算法，数据版本与正式案例可能不同。

同一份 Iris 表上，直接全行去重使观测从 150 降到 149，Welch F 从 138.9083 变为 140.4198。没有样本键时无法仅凭数值相同认定重复采集，因此默认保留并标明两行。另在同一 CSV 的 SQLite 副本中改动一个组别，行数对账仍相等，逐元组检查找出两侧各一条未匹配记录。A 与 C 均复现上述结果，Wine 的 Welch F 同为 139.4133。

同输入对照另用两组三行的合成数据。CSV 为 [2,3,4] 与 [6,8,9]，库表第一组各加 0.05，指定数据库及 atol=0.1。原版 A 只做精确对账，标 partial 并按 CSV 得 −4.66667。C 对账通过且按库表得 −4.61667。改用不存在的表时，A 仍给 CSV 对比，C 仅留描述、查询错误及恢复步骤。另用六行无表头数据复核 C 的斜率 1.98857，95% 区间 [1.87799, 2.09916]，与 statsmodels OLS 在 1e−9 内一致。以上只验证本机处理与数值。

维护时同步更新示例、算法和版本说明。回归检查至少重算示例，打乱配对行序、引入同键冲突、检查零方差和数据库差异，确认异常会留痕且不产生伪精确结论。
