"""Run one pre-specified group comparison, keeping input, reconciliation, and row provenance."""
import csv
import hashlib
import json
import platform
import shutil
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from infer import analyse


def save(path, obj):
    def plain(x):
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)):
            return [plain(v) for v in x]
        if isinstance(x, np.generic):
            x = x.item()
        return None if isinstance(x, float) and not np.isfinite(x) else x
    path.write_text(json.dumps(plain(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def query(path, table, out, log):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        log["tables"] = tables
        if table not in tables:
            raise ValueError("Check table name against tables")
        q = '"' + table.replace('"', '""') + '"'
        sql = f"PRAGMA table_info({q});\nSELECT COUNT(*) FROM {q};\nSELECT * FROM {q};"
        (out / "query.sql").write_text(sql, encoding="utf8")
        log["schema"] = db.execute(f"PRAGMA table_info({q})").fetchall()
        log["count"] = db.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0]
        # Preserve original ID text verbatim by reading raw SQLite values as objects/strings
        cur = db.execute(f"SELECT * FROM {q}")
        col_names = [d[0] for d in cur.description]
        rows = [["" if v is None else str(v) for v in r] for r in cur.fetchall()]
        frame = pd.DataFrame(rows, columns=col_names)
        frame.to_csv(out / "sql_rows.csv", index=False)
        return frame


def read_delimited(src, p, log):
    """Read UTF-8 delimited file; supports header:false ONLY with explicit columns; tracks blank lines cleanly."""
    sep = p.get("sep", ",")
    has_header = p.get("header", True)
    explicit_cols = p.get("columns")
    if not has_header:
        if not isinstance(explicit_cols, list) or not explicit_cols or not all(isinstance(c, str) and c.strip() for c in explicit_cols):
            raise ValueError("header:false requires explicit non-empty columns list")
        if len(set(explicit_cols)) != len(explicit_cols):
            raise ValueError("Duplicate column names in explicit columns")

    blank_lines = []
    empty_delimited_lines = []
    rows = []
    header = list(explicit_cols) if not has_header else None

    with src.open(encoding=p.get("encoding", "utf-8-sig"), newline="") as fh:
        reader = csv.reader(fh, delimiter=sep)
        for line_no, row in enumerate(reader, start=1):
            if len(row) == 0:
                blank_lines.append(line_no)
                continue
            if header is None:
                if len(set(row)) != len(row) or not all(c.strip() for c in row):
                    raise ValueError(f"Check duplicate or empty column names at line {line_no}")
                header = row
                continue
            if len(row) != len(header):
                raise ValueError(f"Ragged row at line {line_no}: expected {len(header)} columns, got {len(row)}")
            if all(not c.strip() for c in row):
                empty_delimited_lines.append(line_no)
            rows.append(row)

    if header is None:
        raise ValueError("Empty input file; no header found")
    log["header"] = bool(has_header)
    log["blank_lines"] = blank_lines
    log["blank_line_count"] = len(blank_lines)
    log["empty_delimited_lines"] = empty_delimited_lines
    return pd.DataFrame(rows, columns=header)


def _normalize_cell(col, val, missing_map, numeric_cols):
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s == "" or s in missing_map.get(col, []):
        return None
    if col in numeric_cols:
        try:
            f = float(s)
            return None if not np.isfinite(f) else f
        except ValueError:
            return s
    return s


def reconcile_sources(raw, db, p):
    """Compare CSV and SQLite as multisets over required analysis columns with declared tolerances."""
    cols = list(p.get("compare") or [])
    required_cols = []
    for c in [p.get("group"), p.get("value"), p.get("subject")] + list(p.get("key") or []) + list(p.get("filter_cols") or []) + list(p.get("covariates") or []):
        if c and c not in required_cols:
            required_cols.append(c)
    missing_from_compare = [c for c in required_cols if c not in cols]

    missing_map = p.get("missing", {})
    numeric_cols = set(p.get("numeric", []))
    atol = float(p.get("compare_atol", 0.0))
    rtol = float(p.get("compare_rtol", 0.0))

    def build_tuples(df):
        out_t = []
        for row in df[cols].itertuples(index=False, name=None):
            out_t.append(tuple(_normalize_cell(c, v, missing_map, numeric_cols) for c, v in zip(cols, row)))
        return out_t

    ta, tb = build_tuples(raw), build_tuples(db)
    if atol == 0.0 and rtol == 0.0:
        a, b = Counter(ta), Counter(tb)
        csv_only = sum((a - b).values())
        db_only = sum((b - a).values())
        examples = [list((a - b).items())[:3], list((b - a).items())[:3]]
    else:
        # Tolerance-aware multiset matching: exact on non-numeric slots, np.isclose on numeric slots
        unmatched_b = list(tb)
        csv_only_items = []
        for row_a in ta:
            found_idx = None
            for idx, row_b in enumerate(unmatched_b):
                ok = True
                for c, va, vb in zip(cols, row_a, row_b):
                    if va is None or vb is None:
                        if va != vb:
                            ok = False
                            break
                    elif c in numeric_cols and isinstance(va, float) and isinstance(vb, float):
                        if not np.isclose(va, vb, rtol=rtol, atol=atol):
                            ok = False
                            break
                    elif va != vb:
                        ok = False
                        break
                if ok:
                    found_idx = idx
                    break
            if found_idx is not None:
                unmatched_b.pop(found_idx)
            else:
                csv_only_items.append(row_a)
        csv_only = len(csv_only_items)
        db_only = len(unmatched_b)
        examples = [list(Counter(csv_only_items).items())[:3], list(Counter(unmatched_b).items())[:3]]

    ok = (csv_only == 0 and db_only == 0 and not missing_from_compare)
    return dict(
        ok=ok,
        columns=cols,
        required_analysis_columns=required_cols,
        missing_from_compare=missing_from_compare,
        tolerance=dict(atol=atol, rtol=rtol),
        csv_only=csv_only,
        db_only=db_only,
        examples=examples,
    )


def _build_caption_and_conclusion(primary, p, flow, denominators, blocked_reasons):
    unit = p.get("unit") or "?"
    y_col = p["value"]
    g_col = p["group"]
    grp_n = ", ".join(f"{k} (n={v.get('n', 0)})" for k, v in (primary.get("groups") or {}).items())
    caption = f"Distribution of {y_col} ({unit}) by {g_col}: {grp_n}. Box: Q1-Q3 with median; whiskers: 1.5 IQR; all included observations shown."
    if blocked_reasons or "contrasts" not in primary:
        return caption, dict(
            definitive=False,
            unit=unit,
            denominators=denominators,
            summary=f"Provisional descriptive summary only ({grp_n}); definitive inference withheld pending resolution of: {blocked_reasons or primary.get('blocked')}.",
            limits="Do not interpret provisional summaries as formal inferential conclusions until flagged issues are resolved.",
        )
    c0 = primary["contrasts"][0]
    direction = f"{c0['first']} - {c0['second']}"
    if "mean_difference" in c0:
        summary = (
            f"{c0['method']} ({direction}): mean difference = {c0['mean_difference']:.6g} {unit}, "
            f"individual 95% CI [{c0['ci95'][0]:.6g}, {c0['ci95'][1]:.6g}] {unit}, "
            f"t({c0['df']:.4g}) = {c0['t']:.4g}, two-sided p = {c0['p']:.6g} (p_holm = {c0['p_holm']:.6g}). "
            f"Sample sizes: {grp_n}."
        )
    else:
        summary = (
            f"{c0['method']} ({direction}): U = {c0['U']:.6g}, two-sided p = {c0['p']:.6g} "
            f"(p_holm = {c0['p_holm']:.6g}), Cliff delta = {c0['cliffs_delta']['value']:.4g}. Sample sizes: {grp_n}."
        )
    return caption, dict(
        definitive=True,
        direction=direction,
        unit=unit,
        denominators=denominators,
        ci_note="95% CI is an individual two-sided interval for each contrast, not a simultaneous family-wide interval.",
        summary=summary,
        limits="Inference depends on the stated design_basis and sample scope; non-significance does not establish equivalence.",
    )


def clean(raw, p, out, log, recon_blocks_inference=False):
    y, g = p["value"], p["group"]
    names = [str(v) for v in p["levels"]]
    method = p["method"]
    if method not in ("describe", "welch", "classic", "rank", "paired"):
        raise ValueError("Unsupported method")
    if len(set(names)) != len(names) or not names or (method == "paired" and len(names) != 2):
        raise ValueError("Check levels")
    if y == g or not len(raw):
        raise ValueError("Need distinct group and outcome and nonempty data")
    f = raw.astype("string").apply(lambda s: s.str.strip())
    for col in f:
        f[col] = f[col].mask(f[col].isin([""] + p.get("missing", {}).get(col, [])))
    log["missing"] = f.isna().sum().to_dict()
    log["raw_duplicate_excess"] = int(raw.duplicated().sum())
    log["raw_duplicate_members"] = int(raw.duplicated(keep=False).sum())
    v = pd.to_numeric(f[y], errors="coerce").astype(float)
    bad = ~np.isfinite(v) & f[y].notna()
    a = pd.DataFrame(dict(record=np.arange(1, len(f) + 1), group=f[g], value=v,
                          raw_duplicate=raw.duplicated(keep=False), reason="", outlier=False))

    def exclude(mask, reason):
        a.loc[mask & a.reason.eq(""), "reason"] = reason

    key = p.get("key", [])
    if key:
        exclude(f[key].isna().any(axis=1), "missing_key")
        variants = f.drop_duplicates()
        conflicting = variants[variants.duplicated(key, keep=False)]
        conflict = pd.MultiIndex.from_frame(f[key]).isin(pd.MultiIndex.from_frame(conflicting[key]))
        exclude(conflict, "conflicting_key")
        exclude(f.duplicated(key), "repeat_key")
    elif p.get("drop_exact", False):
        exclude(raw.duplicated(), "exact_repeat")
    exclude(f[g].isna(), "missing_group")
    outside_mask = a.reason.eq("") & (~f[g].isin(names))
    if outside_mask.any():
        log["undeclared_groups"] = f.loc[outside_mask, g].value_counts().to_dict()
    else:
        log["undeclared_groups"] = {}
    exclude(~f[g].isin(names), "outside_levels")
    log["by_level_before_value_filter"] = a[a.reason.eq("")].group.value_counts().to_dict()
    exclude(f[y].isna(), "missing_value")
    exclude(bad, "invalid_value")
    if "range" in p:
        exclude(~v.between(*p["range"]), "outside_dictionary_range")
    if method == "paired":
        person = f[p["subject"]]
        a["subject"] = person
        exclude(person.isna(), "missing_subject")
        active = a[a.reason.eq("")]
        duplicates = active[active.duplicated(["subject", "group"], keep=False)]
        exclude(person.isin(duplicates.subject), "ambiguous_pair")
        active = a[a.reason.eq("")]
        exclude(~person.isin(active.subject.value_counts().loc[lambda s: s == 2].index), "unmatched")
    a["included"] = a.reason.eq("")
    log["flow"] = a.reason.replace("", "included").value_counts().to_dict()
    assert sum(log["flow"].values()) == len(raw), "exclusion flow conservation violated"

    distinct_units = (
        int(f[key].dropna().drop_duplicates().shape[0]) if key
        else (int(f[p["subject"]].dropna().nunique()) if method == "paired" and p.get("subject") in f else len(raw))
    )
    valid_pairs = int(a[a.included]["subject"].nunique()) if (method == "paired" and "subject" in a) else None
    denominators = dict(
        raw_rows=len(raw),
        distinct_units=distinct_units,
        included_rows=int(a.included.sum()),
        valid_pairs=valid_pairs,
    )
    log["denominators"] = denominators

    log["iqr_fences"] = {}

    def fences(series):
        l, h = series.quantile([.25, .75])
        return [l - 1.5 * (h - l), h + 1.5 * (h - l)]

    for name in names:
        mask = a.included & a.group.eq(name)
        if mask.sum() >= 4:
            bounds = fences(v[mask])
            log["iqr_fences"][name] = bounds
            a.loc[mask & ~v.between(*bounds), "outlier"] = True
    if method == "paired" and a.included.sum() >= 8:
        wide = a[a.included].pivot(index="subject", columns="group", values="value")
        diff = wide[names[0]] - wide[names[1]]
        log["difference_fences"] = fences(diff)
        unusual = diff[~diff.between(*log["difference_fences"])]
        a["difference_flag"] = a.included & a.subject.isin(unusual.index)
        log["unusual_pairs_retained"] = len(unusual)
        a["outlier"] |= a.difference_flag
    log["outliers_retained"] = int(a.outlier.sum())
    a.to_csv(out / "audit.csv", index=False)
    used = a[a.included].copy()
    used.to_csv(out / "clean.csv", index=False)
    if method == "paired":
        used = used.sort_values("subject")

    def vectors(d):
        return {name: d.loc[d.group.eq(name), "value"].to_numpy() for name in names}

    groups = vectors(used)
    assert sum(map(len, groups.values())) == len(used)
    blocked = []
    if str(p.get("unit") or "").strip().lower() in ("", "?", "unknown", "未知"):
        blocked.append("Verify measurement unit")
    if any(k in log["flow"] for k in ("conflicting_key", "ambiguous_pair", "invalid_value")):
        blocked.append("Resolve key or value errors")
    if not p.get("design_basis") and method != "describe":
        blocked.append("Document design and independence before inference")
    for name, n in log["by_level_before_value_filter"].items():
        retained = len(groups[name])
        if retained < n * .5:
            blocked.append("More than half lost in " + name + "; assess selection bias")
    if recon_blocks_inference:
        blocked.append("Unresolved dual-source discrepancy without designated primary_source")
    if blocked:
        log["review"] = blocked
        method = "describe"
    if log["undeclared_groups"] and not p.get("allow_outside_levels", False):
        log["undeclared_group_notice"] = (
            f"Excluded undeclared group level(s) outside declared levels {names}: {log['undeclared_groups']}"
        )
    log["primary"] = analyse(groups, method)
    caption, conclusion = _build_caption_and_conclusion(log["primary"], p, log["flow"], denominators, blocked)
    log["figure_caption"] = caption
    log["conclusion_frame"] = conclusion
    if used.outlier.any():
        keep = ~used.outlier
        if p["method"] == "paired":
            keep = ~used.subject.isin(used[used.outlier].subject)
        log["sensitivity_no_flags"] = analyse(vectors(used[keep]), method)
    if not len(used) or any(not len(x) for x in groups.values()) or blocked or "blocked" in log["primary"]:
        log["status"] = "partial"
    if len(used):
        plot(groups, p, out, log)


def plot(groups, p, out, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log["versions"]["matplotlib"] = matplotlib.__version__
    groups = {k: x for k, x in groups.items() if len(x)}
    fig, ax = plt.subplots(figsize=(max(6, len(groups) * 1.25), 4.5), layout="constrained")
    if p["method"] == "paired":
        ax.plot([1, 2], np.stack(list(groups.values())), color="#39728a", alpha=.28)
    ax.boxplot(list(groups.values()), showfliers=False, widths=.42,
               medianprops=dict(color="#b33e13", linewidth=2))
    rng = np.random.default_rng(1729)
    for i, x in enumerate(groups.values(), 1):
        offset = 0 if p["method"] == "paired" else rng.uniform(-.15, .15, len(x))
        ax.scatter(np.full(len(x), i) + offset, x, s=12, alpha=.48, color="#156979")
    ax.set_xticks(range(1, len(groups) + 1), [f"{k}\nn={len(x)}" for k, x in groups.items()])
    label, unit = p["value"], p.get("unit") or "?"
    ax.set_ylabel(label if label.endswith(f"({unit})") else f"{label} ({unit})")
    ax.set_xlabel(p["group"])
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "distribution.png", dpi=160)
    plt.close(fig)


def run(plan, out):
    out.mkdir(parents=True, exist_ok=False)
    log = dict(status="ok", versions=dict(python=platform.python_version(), numpy=np.__version__,
               pandas=pd.__version__, scipy=scipy.__version__, sqlite=sqlite3.sqlite_version),
               seed=1729, sources={})
    try:
        p = json.loads(plan.read_text(encoding="utf-8-sig"))
        log["case_id"] = p["case_id"]
        for script in ["run.py", "infer.py"]:
            shutil.copyfile(Path(__file__).with_name(script), out / script)
        save(out / "plan.json", p)

        def snapshot(name, key):
            path = Path(name)
            dest = out / (key + path.suffix)
            shutil.copyfile(path, dest)
            log["sources"][key] = dict(path=str(path), sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
            return dest

        src = snapshot(p["file"], "source")
        if src.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            raw = query(src, p["table"], out, log)
        else:
            raw = read_delimited(src, p, log)
        log["dimensions"] = raw.shape
        log["columns"] = list(raw.columns)
        raw.to_csv(out / "raw.csv", index=False)
        save(out / "analysis.json", dict(log, status="partial"))

        recon_blocks_inference = False
        analysis_frame = raw
        primary_src = str(p.get("primary_source") or "").strip().lower()
        if "database" in p:
            try:
                db = query(snapshot(p["database"], "database"), p["table"], out, log)
                recon = reconcile_sources(raw, db, p)
                log["reconciliation"] = recon
                if not recon["ok"]:
                    log["status"] = "partial"
                    if primary_src == "database":
                        analysis_frame = db
                        log["primary_source_used"] = "database"
                    elif primary_src == "csv":
                        analysis_frame = raw
                        log["primary_source_used"] = "csv"
                    else:
                        recon_blocks_inference = True
                        # Provide per-source provisional descriptive snapshots without claiming definitive inference
                        def _quick_desc(df):
                            gcol, ycol = p["group"], p["value"]
                            if gcol not in df.columns or ycol not in df.columns:
                                return {}
                            f_tmp = df[[gcol, ycol]].astype("string").apply(lambda s: s.str.strip())
                            vals = pd.to_numeric(f_tmp[ycol], errors="coerce")
                            out_d = {}
                            for lv in [str(x) for x in p["levels"]]:
                                arr = vals[f_tmp[gcol].eq(lv)].dropna().to_numpy(dtype=float)
                                out_d[lv] = dict(n=len(arr), mean=float(arr.mean()) if len(arr) else None)
                            return out_d
                        log["provisional_by_source"] = dict(csv=_quick_desc(raw), database=_quick_desc(db))
            except (OSError, sqlite3.Error, ValueError, KeyError, pd.errors.DatabaseError) as err:
                log.update(status="partial", query_error=str(err))
                if not primary_src:
                    recon_blocks_inference = True
        clean(analysis_frame, p, out, log, recon_blocks_inference=recon_blocks_inference)
    except Exception as err:
        log.update(status="failed", error=f"{type(err).__name__}: {err}")
        raise
    finally:
        save(out / "analysis.json", log)
    print(log["status"], out / "analysis.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
