# 主源绑定、乱序不变对账与可复核统计解读 · `audit-group-stats` 2.1（`challenge-c0e1e220`）

## 好任务

双源科研统计分析（CSV/TSV 与只读 SQLite 并存）中最隐蔽的三类错误是：
1. **主源与对账耦合导致静默换源**：指定 `primary_source="database"` 且在容差 `0.1` 内对账通过时，旧逻辑误把 CSV 送入推断，使估计量按副源而非指定主源算出；
2. **主源不可用却输出确定性推断**：指定 `primary_source="database"` 但库内缺表时，旧逻辑虽标 `partial` 却仍用 CSV 跑出 `conclusion_frame.definitive=true`；
3. **无键容差对账依赖行序**：贪心首次匹配使同组 `[1.0, 1.2]` 与 `[1.1, 0.9]`（`atol=0.11`）逆序前不通过、逆序后变成通过。

本作品将“哪份数据驱动估计量”与“副源是否一致”彻底分开，用顺序无关的对账与未舍入独立复算守护统计结论。

## 好作品

依赖 Python 3.10+、NumPy、pandas、SciPy、Matplotlib 与标准库 SQLite（无需联网）。入口见 [`SKILL.md`](SKILL.md)，最小复跑命令：

```sh
python -B scripts/run.py example.json demo-output
```

### 核心机制（v1.0 → v2.1）
1. **主源严格绑定与不可用门控**：先绑定工单指定的 `primary_source`（`"database"` 或 `"csv"`），对账通过也绝不换源；指定主源不可用或未定主源且双源冲突时，强制 `status="partial"`、`conclusion_frame.definitive=false`，保留 `provisional_by_source` 与 `recovery_steps`。
2. **乱序不变对账**：已证实唯一键按 `unique_key` 对齐；无键先做精确多重集相减，单数值列容差在同非数值组内排序后对称逐项核对（`keyless_sorted_1d_tolerance`），多数值列存在配对歧义时列出 `ambiguous_unresolved` 而不按行序裁决。
3. **按设计选法与未舍入独立复算**：支持 `welch`、`classic`、`rank`、`paired` 与连续关系 `continuous`（不强制分组）；自动以 `scipy.stats`/`numpy` 在未舍入值上复算有效样本量、方向、效应、区间、自由度与 p（`independent_check.ok`），提供 `adjust_holm` 检验族校正。
4. **同口径图注与三要素解释**：`figure_caption` 与 `conclusion_frame` 共用同一未舍入主结果，明确“差多少（`effect_magnitude`）、精度怎样（`precision`）、样本能支持什么（`evidence_support`）”，不显著时明确声明**不等同于等效**。

### 示例与手算核对（[example.csv](example.csv)、[example.json](example.json)，示意非正式案例）
10 行数据经去重（1 条）与缺失排除（1 条）得有效 A=`[1,2,3,4]`、B=`[2,3,4,5]`（单位 mm），Welch 均值差 A−B = `−1.00` mm，t(6) = `−1.0954`，双侧 p = `0.3153`，单项 95% CI `[−3.2337, 1.2337]` mm，`independent_check.ok = true`，结论明确说明不显著不等同于等效。

**适用边界与恢复**：适合预指定的组间/配对比较与双变量连续关系分析及双源核对；不按数据集名猜任务，不强制分组连续关系；遇主源缺失、列漏比、多列无键歧义或零方差时诚实输出 `partial` 与恢复步骤。

## 好效果

> 声明：以下为本地同输入离线 A/B 对照结果（未实测基础 Agent，未运行平台隐藏案例，不虚构平台分）。

| 同输入验证场景 | 旧版（#159529 / v2 前） | 候选版 B（v2.1） |
|---|---|---|
| **指定 `primary_source=database` 但库内缺表** | v2 前输出 `partial` 却仍给 `definitive=true` 并用 CSV 报 A−B=`−4.66667` | 输出 `partial`、`primary_source_available=false`、**`definitive=false`**，暂停正式推断并保留 CSV 分源描述与 `recovery_steps` |
| **指定 `primary_source=database`、`atol=0.1`**（CSV A=`2,3,4`，库内 `2.05,3.05,4.05`，B=`6,8,9`） | 对账通过后仍用 CSV 报 A−B=`−4.66667` | 保持绑定指定数据库主源，报 **A−B=`−4.61667`**，`reconciliation.ok=true`，`independent_check.ok=true` |
| **无键同组 `[1.0,1.2]` vs `[1.1,0.9]`（`atol=0.11`）正逆序 + 多列歧义 + 唯一键** | 贪心匹配正序 `ok=false`、逆序 `ok=true` | 正逆序均 **`ok=true`**（`keyless_sorted_1d_tolerance` 100% 乱序不变）；多数值列歧义记入 `ambiguous_unresolved` 拒按行序裁决；唯一键按 `unique_key` 精确对齐 |
| **正常双源、未定主源冲突、合法无表头首行、缺失配对、连续关系与 `example.json`** | 不支持无表头/连续关系或无完整三要素解释 | 全部通过；配对排除未配对项且 `ttest_rel` 独立复算通过；连续关系无需强分组且 OLS/Pearson/Spearman 独立复算通过 |

**当前限制**：多变量回归、广义线性模型、生存分析或列联表 Fisher/卡方检验仍需按 `SKILL.md` 在 `/app/work` 编写案例专用短脚本补充并独立复算。
