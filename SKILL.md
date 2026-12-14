---
name: audit-group-stats
description: 对科研表格（有表头或明示列序无表头）和只读 SQLite 实测记录做统计分析与结果解读。强制核验双源对账列覆盖、主源归属与分母守恒，防止未消解差异或静默漏组流入正式推断，并独立复算主效应、区间与检验量。
---

# 先确定分析对象，再决定检验（`audit-group-stats`）

## 首屏四件事

1. **何时调用 / 何时绕开**：
   - **调用**：对科研 CSV/TSV 或只读 SQLite 实测数据执行组间均值/秩/配对统计比较、双源对账、独立复算效应量与区间并生成一致图注与结构化结论。
   - **绕开**：不得按数据集名称猜任务、按固定行号改 Iris、把 Concrete 自动回归或中位数二分、把 Wine 类别当连续结局、自动删除强影响点或穷举统计方法。仅做实验设计或文本润色时不触发。
2. **先读哪些真实文件**：
   - `/input/case.json`、`task.md`、资源清单、字段字典、原始 CSV/TSV 与 SQLite 库（只读查询）。先核实实际字段、版本、行数快照（不强制补删）、观测单位与独立单位、比较方向、`case_id` 及 `output_contract` 字段与类型。
3. **最短可运行命令**（详见 [SUBMISSION.md](SUBMISSION.md) 与 `example.json`）：
   ```sh
   cd /app/work
   python -B /skills/weekly-skill/scripts/run.py plan.json /app/output/primary
   ```
4. **检查点、落盘与停止纪律（64 次请求 / 900 秒 / 16,384 tokens）**：
   - **≤ 6 次或 ~120 秒**：读清原件、表头/无表头列序、字典与 SQLite 结构，确认估计目标、检验族与必交字段。
   - **~24 次或 ~420 秒**：在 `/app/work` 运行 `run.py`，在 `/app/output` 落盘 `analysis.json`、图表与诚实阶段 `result.json`。
   - **~44 次或 ~650 秒**：停止扩功能，回读磁盘终稿与图像，核对独立复算与排除流守恒。
   - **~56 次或 ~800 秒**：冻结内容，执行**一次批量检查 → 一次定点修复 → 一次复核**。存在未定主源的双源差异或关键缺项时如实标 `partial` 并说明局限后停止，禁止输出确定性总论。

---

## 核心口径与护栏

1. **输入解析护栏**：
   - 有明示列序时才支持 `"header": false` + `"columns": [...]`（保留首行数据，原样保留前导零 ID）；纯空行单独记账至 `blank_lines`；分隔符构成的全空记录（`empty_delimited_lines`）和坏行（报精确行号）绝不静默跳过。
2. **SQLite 只读对账与主源门控**：
   - `reconcile_sources` 先校验 `compare` 是否覆盖本次所用的组别、结局、键、受试者、筛选列与协变量；缺失任何分析列即报 `missing_from_compare` 并阻断正式推断。
   - 按多重集合比较（乱序不变），支持字典缺失码与显式数值容差（`compare_atol`/`compare_rtol`）；双源不拼接，不因特征重复而删样本。
   - 指定 `primary_source`（`"csv"`/`"database"`）时按主源分析并报告差异；未指定主源且差异或漏列存在时，保留 `provisional_by_source` 与差异清单，暂停正式推断（`status="partial"`、`conclusion_frame.definitive=false`）。
3. **分母守恒、防静默漏组与独立复算**：
   - 核验排除流守恒（`sum(flow.values()) == len(raw)`），区分 `raw_rows`、`distinct_units`、`included_rows`、`valid_pairs`；未声明组别落入 `outside_levels` 时在 `undeclared_groups` 与 `undeclared_group_notice` 显式列出。
   - `infer.py` 保留 Welch、classic、rank、paired、Holm 与敏感性分析，自动用 `scipy.stats` 独立复算首组主对比（`independent_check`），并提供跨端点统一校正函数 `adjust_holm(p_values)`。
   - `figure_caption` 与 `conclusion_frame` 从同一份 `primary` 结果生成，明示单位、分母、单项双侧 95% 区间（不写成同时区间）与适用限制。明确需要连续关系、分类检验或自定义 SQL 时，在 `/app/work` 编写短脚本补充。
