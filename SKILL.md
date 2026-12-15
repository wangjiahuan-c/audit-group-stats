---
name: audit-group-stats
description: 对科研表格（有表头或明示列序无表头）和只读 SQLite 实测记录做统计分析与结果解读。将“主源绑定”与“副源对账”彻底解耦，执行唯一键优先、无键乱序不变容差核对与多列歧义显式挂起，独立复算组间/配对/连续关系主效应、区间与 Holm 校正，输出同口径图注与三要素结果解释。
---

# 先锁定主源与分析对象，再决定统计检验（`audit-group-stats`）

## 首屏四件事

1. **何时调用 / 何时绕开**：
   - **调用**：对科研 CSV/TSV 或只读 SQLite 实测数据执行组间比较（`welch`/`classic`/`rank`/`paired`）、连续变量关系分析（`continuous`，不强制分组）、双源对账、独立复算主效应与区间并生成同口径图注与结构化结论。
   - **绕开**：不得按数据集名称猜任务、按固定行号改 Iris、把连续变量强行中位数二分、把分类结局当连续量、自动删强影响点或穷举方法。仅做实验设计或文本润色时不触发。
2. **先读哪些真实文件**：
   - `/input/case.json`、`task.md`、资源清单、字段字典、原始 CSV/TSV 与 SQLite 库（只读 `?mode=ro` + `PRAGMA query_only=ON`）。先核实实际字段、版本、行数快照、指定 `primary_source`、观测与独立单位、比较方向、`case_id` 与 `output_contract`。
3. **最短可运行命令**（详见 [SUBMISSION.md](SUBMISSION.md) 与 `example.json`）：
   ```sh
   cd /app/work
   python -B /skills/weekly-skill/scripts/run.py plan.json /app/output/primary
   ```
4. **检查点、落盘与停止纪律（64 次请求 / 900 秒 / 16,384 tokens）**：
   - **≤ 6 次或 ~120 秒**：读清原件、表头/无表头列序、字典、SQLite 结构与主源归属，确定估计目标、检验族与必交字段。
   - **~24 次或 ~420 秒**：在 `/app/work` 运行 `run.py`，在 `/app/output` 落盘 `analysis.json`、图表与诚实阶段 `result.json`。
   - **~44 次或 ~650 秒**：停止扩功能，回读磁盘终稿与图像，核对未舍入独立复算与排除流守恒。
   - **~56 次或 ~800 秒**：冻结内容，执行**一次集中检查 → 一次定点修复 → 一次复核**。主源不可用或存在未定主源冲突时如实标 `partial`、`conclusion_frame.definitive=false`、保留分源描述与恢复步骤后停止。

---

## 核心口径与护栏

1. **主源绑定与副源对账严格解耦**：
   - 先绑定工单指定的 `primary_source`（`"database"` 或 `"csv"`），**即使副源在容差内对账通过也绝不换源**（估计量始终由指定主源决定）。
   - 指定主源不可用（如指定 `database` 但缺表或查询失败）时，立即阻断正式推断（`status="partial"`、`primary_source_available=false`、`conclusion_frame.definitive=false`），保留可用副源的分源描述、`query_error` 与 `recovery_steps`。
   - 未指定主源且双源冲突或漏比分析列时同样阻断正式推断并保留 `provisional_by_source`。
2. **乱序不变双源对账（杜绝行序贪心裁决）**：
   - 先校验 `compare` 覆盖所有分析列（漏列报 `missing_from_compare`）。
   - 优先按在双源均已证实非空唯一的 `key` 对齐（`unique_key`）。
   - 无键先做精确多重集相减（`exact_multiset`）；含容差时单数值列在同非数值组内升序排序后对称逐项核对（`keyless_sorted_1d_tolerance`，100% 乱序不变）；多数值列存在多候选配对歧义时绝不按行顺序贪心裁决，直接列入 `ambiguous_unresolved` 并标未通过。
3. **输入解析、分母守恒与独立复算**：
   - 有明示列序时才支持 `"header": false` + `"columns": [...]`（保留首行与前导零 ID）；纯空行记 `blank_lines`，坏行报精确行号。
   - 核验排除流守恒与 `raw_rows`/`distinct_units`/`included_rows`/`valid_pairs` 四分母；配对设计排除未配对主体并明示。
   - `infer.py` 支持 `welch`/`classic`/`rank`/`paired`/`continuous` 与 `adjust_holm`，用 `scipy.stats`/`numpy` 在未舍入值上独立复算样本量、方向、效应量、自由度、p 与 95% CI（`independent_check.ok`）。
4. **同口径图注与三要素结果解释**：
   - `figure_caption` 与 `conclusion_frame` 从同一份未舍入 `primary` 结果生成，明确**差多少（`effect_magnitude`）、精度怎样（`precision`：单项双侧 95% CI 与 `p_holm`）、样本能支持什么（`evidence_support`）**；不显著（`p >= 0.05`）明确提示**不等同于等效**。
