# 可复核的组间比较与双源对账门控 · `audit-group-stats` 2.0（`challenge-c0e1e220`）

## 好任务

科研统计分析中最容易导致错误结论的决策是：**把无表头数据的首行误读成列名丢失样本、因纯空行中断解析、SQLite 对账漏比结局列而误报一致，或在主源未定且 CSV/SQLite 结局存在冲突时仍输出正式推断 p 值与确定性结论**。本作品确保先确定分析对象与双源一致性，再执行预指定检验与独立复算。

## 好作品

依赖 Python 3.10+、NumPy、pandas、SciPy、Matplotlib 与标准库 SQLite（无需联网）。入口见 [`SKILL.md`](SKILL.md)，最小复跑命令：

```sh
python -B scripts/run.py example.json demo-output
```

### 核心改进（v1.0 → v2.0）
1. **明示列序的无表头与空行/坏行分离**：支持 `"header": false` + `"columns": [...]`（保留第 1 行记录与前导零 ID）；纯空行单独记账至 `blank_lines` 而不误报 `Ragged row`；分隔符全空记录入 `empty_delimited_lines`，真正错列坏行报告精确行号并失败退出。
2. **SQLite 对账列覆盖与主源门控**：自动校验 `compare` 是否覆盖组别、结局、键、受试者、筛选列与协变量（漏列报 `missing_from_compare`）；支持声明的缺失码与数值容差（`compare_atol`/`compare_rtol`），按多重集合乱序不变比对；指定 `primary_source` 时依主源分析并报差异，未指定主源且存在差异/漏列时暂停正式推断，仅保留 `provisional_by_source` 与差异清单，禁止输出确定性结论。
3. **分母守恒与防静默漏组**：记录 `denominators`（`raw_rows`、`distinct_units`、`included_rows`、`valid_pairs`），显式披露 `undeclared_groups`。
4. **独立复算与同源图注/结论**：`infer.py` 自动用 `scipy.stats` 在未舍入值上独立交叉复算主对比（`independent_check`），新增跨端点统一校正函数 `adjust_holm(p_values)`；从同一结果生成 `figure_caption` 与 `conclusion_frame`，明确单位、分母及“单项双侧 95% 区间（非同时区间）”。

### 示例与手算核对（[example.csv](example.csv)、[example.json](example.json)，示意非正式案例）
10 行数据经去重（1 条）与缺失排除（1 条）得有效 A=`[1,2,3,4]`、B=`[2,3,4,5]`（单位 mm），Welch 均值差 A−B = `−1.00` mm，t(6) = `−1.0954`，双侧 p = `0.3153`，单项 95% CI `[−3.2337, 1.2337]` mm，`independent_check.ok = true`。

**适用边界与恢复**：适合预指定的连续结局组间/配对比较与双源核对；不按数据集名猜任务，不自动二分连续变量或删影响点；遇数据库失败、漏比列、未定主源差异或零方差时诚实输出 `status: "partial"` 与具体原因。

## 好效果

> 声明：以下为本地同输入离线对照（Windows、Python 3.12、SciPy 1.18.1、statsmodels/scikit-learn 交叉验证；未实测基础 Agent，未运行平台隐藏案例，不虚构平台分）。

| 相同输入测试项 | 旧版 v1.0 | 新版 v2.0 |
|---|---|---|
| 6 行无表头数据（A=`1,2,4`, B=`5,7,8`）与含尾空行 6 行数据 | 无表头首行被当列名导致失败；尾空行触发 `Ragged row` 崩溃 | 两者均准确读出 **6 条**（保留前导零 ID，尾空行记 `blank_lines=[8]`）；真坏行报精确 `line 3` |
| A=`1,2,4` vs B=`5,7,8` 精确 Welch 独立复算（两轮干净目录） | 无内置独立复算校验 | A−B = `−4.333333333333334`（`−13/3`），`df = 4.0`，双侧 `p = 0.02548148`，95% CI `[−7.79617, −0.87050]`，`independent_check.ok = true` |
| SQLite 同组改一结局 `8→9` 且 `compare` 漏比结局列 | 报 `status="ok"`，差异 `0` | 检出 `missing_from_compare=["response"]`，标 `partial` 并暂停正式推断 |
| SQLite 同组改一结局 `8→9` 且未指定主源 / 重复 1 条记录 / 乱序 | 报 `partial` 却仍输出完整 `contrasts` 推断量 | 乱序保持 `ok`；改结局与重复记录均检出，未定主源时**暂停推断**并保留 `provisional_by_source`；显式指定 `primary_source="csv"` 时才按主源推断并披露差异 |
| 原有回归（示例、scikit-learn Iris 150 非 bezdek 结构冒烟、Wine 178、Synthetic Concrete 1030 结构冒烟、冲突/缺失/配对/Holm） | 全通过 | **全通过（零退步）** |

**当前未解决的限制**：默认脚本仅直接执行连续指标的组间/配对比较（`describe`/`welch`/`classic`/`rank`/`paired`）；若案例工单明确要求多元回归、广义线性模型、生存分析或列联表 Fisher/卡方检验，仍需按 `SKILL.md` 指引在 `/app/work` 编写案例专用短脚本补充并独立复算。
