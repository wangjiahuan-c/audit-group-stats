"""Run one pre-specified analysis, keeping input and row provenance."""
import csv
import hashlib
import json
import platform
import re
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from infer import analyse, analyse_continuous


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
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        log["tables"] = tables
        if table not in tables:
            log["query_error"] = f"Table {table!r} not found"
            return None
        q = '"'+table.replace('"', '""')+'"'
        sql = f"PRAGMA table_info({q});\nSELECT COUNT(*) FROM {q};\nSELECT * FROM {q};"
        (out/"query.sql").write_text(sql, encoding="utf8")
        log["schema"] = db.execute(f"PRAGMA table_info({q})").fetchall()
        log["count"] = db.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0]
        cur = db.execute(f"SELECT * FROM {q}")
        rows = [[None if v is None else str(v) for v in row] for row in cur]
        frame = pd.DataFrame(rows, columns=[c[0] for c in cur.description])
        frame.to_csv(out/"sql_rows.csv", index=False)
        return frame


def read_delimited(src, p, log):
    header = None
    if not p.get("header", True):
        header = p["columns"]
        if not isinstance(header, list) or not header:
            raise ValueError("header=false requires an ordered columns list")
    rows, blanks = [], []
    with src.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh, delimiter=p.get("sep", ","), strict=True)
        for row in reader:
            if not row:
                blanks.append(reader.line_num)
            elif header is None:
                header = row
            elif len(row) != len(header):
                raise ValueError(f"Ragged row ending at line {reader.line_num}")
            else:
                rows.append(row)
    if not header or len(set(header)) != len(header) or not all(c.strip() for c in header):
        raise ValueError("Check duplicate or empty column names")
    log.update(blank_lines=blanks, blank_line_count=len(blanks))
    return pd.DataFrame(rows, columns=header)


def level(v, p):
    g = p.get("group")
    if g in p.get("numeric", []) and g not in p.get("key", []):
        return re.sub(r"^(-?\d+)\.0+$", r"\1", str(v))
    return str(v)


def normalize(raw, p):
    f = raw.astype("string").apply(lambda s: s.str.strip())
    for col in f:
        f[col] = f[col].mask(f[col].isin([""] + p.get("missing", {}).get(col, [])))
        if col == p.get("group"):
            f[col] = f[col].map(lambda v: level(v, p), na_action="ignore")
    return f


def required(p):
    cols = [p["value"], p["predictor"] if p.get("method") == "continuous" else p["group"]]
    if p.get("method") == "paired":
        cols.append(p["subject"])
    return set(cols + p.get("key", []))


def reconcile_sources(raw, db, p):
    cols, key = p.get("compare", []), p.get("key", [])
    numeric = set(p.get("numeric", [])) - set(key) - {p.get("group"), p.get("subject")}
    atol = p.get("atol", p.get("compare_atol", 0))
    rtol = p.get("rtol", p.get("compare_rtol", 0))
    if not (0 <= atol < np.inf and 0 <= rtol < 1):
        raise ValueError("Check tolerances")
    result = dict(ok=False, columns=cols, tolerance=dict(atol=atol, rtol=rtol),
                  missing_from_compare=sorted(required(p)-set(cols)),
                  missing_in_csv=sorted(set(cols)-set(raw)),
                  missing_in_database=sorted(set(cols)-set(db)))
    if any(result[k] for k in ("missing_from_compare", "missing_in_csv", "missing_in_database")):
        return dict(result, matching_strategy="schema_mismatch")

    def cell(c, s):
        if c in numeric and s is not None:
            try:
                x = float(s)
                if np.isfinite(x):
                    return x
            except ValueError:
                pass
        return s

    def rows(d):
        values = normalize(d[cols], p).to_numpy(dtype=object, na_value=None)
        return [tuple(cell(c, s) for c, s in zip(cols, row)) for row in values]

    def close(a, b):
        if isinstance(a, float) and isinstance(b, float):
            return abs(a-b) <= atol + rtol*max(abs(a), abs(b))
        return a == b

    def match(x, y):
        return all(close(a, b) for a, b in zip(x, y))

    def finish(strategy, left, right, ambiguous=()):
        return dict(result, matching_strategy=strategy, ok=not (left or right or ambiguous),
                    csv_only=len(left), db_only=len(right), ambiguous_count=len(ambiguous),
                    ambiguous_unresolved=ambiguous[:20],
                    examples=[sorted(Counter(side).items(), key=repr)[:3] for side in (left, right)])

    a, b = rows(raw), rows(db)
    if key:
        idx = [cols.index(k) for k in key]
        def indexed(rows):
            return {tuple(r[i] for i in idx): r for r in rows if all(r[i] is not None for i in idx)}
        x, y = indexed(a), indexed(b)
        if len(x) == len(a) and len(y) == len(b):
            same = {k for k in x.keys() & y.keys() if match(x[k], y[k])}
            return finish("unique_key", [x[k] for k in x.keys()-same], [y[k] for k in y.keys()-same])

    ca, cb = Counter(a), Counter(b)
    left, right = list((ca-cb).elements()), list((cb-ca).elements())
    nums = [i for i, c in enumerate(cols) if c in numeric]
    if not (atol or rtol) or not nums or not (left and right):
        return finish("exact_multiset", left, right)

    if len(nums) == 1:
        # Keep common values in the sorted pass: cancelling them can break a valid pairing.
        i = nums[0]
        buckets = defaultdict(lambda: ([], []))
        unmatched = ([], [])
        for side, items in enumerate((a, b)):
            for r in items:
                if isinstance(r[i], float):
                    buckets[r[:i]+r[i+1:]][side].append(r)
        for x, y in buckets.values():
            for items in (x, y):
                items.sort(key=lambda r: r[i], reverse=True)
            while x and y:
                if close(x[-1][i], y[-1][i]):
                    x.pop()
                    y.pop()
                elif x[-1][i] < y[-1][i]:
                    unmatched[0].append(x.pop())
                else:
                    unmatched[1].append(y.pop())
            unmatched[0].extend(x)
            unmatched[1].extend(y)
        for side, items in enumerate((left, right)):
            unmatched[side].extend(r for r in items if not isinstance(r[i], float))
        return finish("keyless_sorted_1d_tolerance", *unmatched)

    # With several numeric columns accept only mutually unique residual matches.
    left.sort(key=repr)
    right.sort(key=repr)
    counts = [[0]*len(left), [0]*len(right)]
    partner = {}
    for i, x in enumerate(left):
        for j, y in enumerate(right):
            if match(x, y):
                counts[0][i] += 1
                counts[1][j] += 1
                partner[0, i], partner[1, j] = j, i
    unresolved, only = [], ([], [])
    for side, items in enumerate((left, right)):
        for i, r in enumerate(items):
            n = counts[side][i]
            if not n:
                only[side].append(r)
            elif n > 1 or counts[1-side][partner[side, i]] > 1:
                unresolved.append(dict(side=("csv", "database")[side], row=r, candidate_matches=n))
    method = "keyless_multicolumn_ambiguous" if unresolved else "keyless_multicolumn_tolerance"
    return finish(method, *only, unresolved)


def clean(raw, p, out, log):
    method = p["method"]
    continuous = method == "continuous"
    y, g = p["value"], p["predictor"] if continuous else p["group"]
    names = [] if continuous else [level(v, p) for v in p["levels"]]
    if method not in ("describe", "welch", "classic", "rank", "paired", "continuous"):
        raise ValueError("Unsupported method")
    if not continuous and (not names or len(set(names)) != len(names) or method == "paired" and len(names) != 2):
        raise ValueError("Check levels")
    if y == g:
        raise ValueError("Need distinct variables")
    f = normalize(raw, p)
    log["missing"] = f.isna().sum().to_dict()
    log["raw_duplicate_excess"] = int(raw.duplicated().sum())
    log["raw_duplicate_members"] = int(raw.duplicated(keep=False).sum())
    v = pd.to_numeric(f[y], errors="coerce").astype(float)
    bad = ~np.isfinite(v) & f[y].notna()
    a = pd.DataFrame(dict(record=np.arange(1, len(f)+1), value=v,
                          raw_duplicate=raw.duplicated(keep=False), reason="", outlier=False))

    def exclude(mask, reason):
        a.loc[mask & a.reason.eq(""), "reason"] = reason

    key = p.get("key", [])
    if key:
        exclude(f[key].isna().any(axis=1), "missing_key")
        # A key can have multiple kinds of repeated rows.
        variants = f.drop_duplicates()
        conflicting = variants[variants.duplicated(key, keep=False)]
        conflict = pd.MultiIndex.from_frame(f[key]).isin(pd.MultiIndex.from_frame(conflicting[key]))
        exclude(conflict, "conflicting_key")
        exclude(f.duplicated(key), "repeat_key")
    elif p.get("drop_exact", False):
        exclude(raw.duplicated(), "exact_repeat")
    if continuous:
        x = pd.to_numeric(f[g], errors="coerce").astype(float)
        a["predictor"] = x
        exclude(f[g].isna(), "missing_predictor")
        exclude(~np.isfinite(x), "invalid_predictor")
    else:
        counts = f[g].value_counts()
        log["by_level_raw"] = counts.to_dict()
        outside = counts[~counts.index.isin(names)]
        log["outside_levels"] = outside.to_dict()
        a.insert(1, "group", f[g])
        exclude(f[g].isna(), "missing_group")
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
    assert sum(log["flow"].values()) == len(raw)
    units = len(f[key].dropna().drop_duplicates()) if key else None
    if method == "paired":
        units = person.nunique()
    n = int(a.included.sum())
    log["denominators"] = dict(raw_rows=len(raw), distinct_units=units, included_rows=n,
                               valid_pairs=n//2 if method == "paired" else None)
    log["iqr_fences"] = {}
    def fences(series):
        l, h = series.quantile([.25, .75])
        return [l-1.5*(h-l), h+1.5*(h-l)]

    for name in ([g, y] if continuous else names):
        mask = a.included if continuous else a.included & a.group.eq(name)
        values = x if continuous and name == g else v
        if mask.sum() >= 4:
            bounds = fences(values[mask])
            log["iqr_fences"][name] = bounds
            a.loc[mask & ~values.between(*bounds), "outlier"] = True
    if method == "paired" and a.included.sum() >= 8:
        wide = a[a.included].pivot(index="subject", columns="group", values="value")
        diff = wide[names[0]]-wide[names[1]]
        log["difference_fences"] = fences(diff)
        unusual = diff[~diff.between(*log["difference_fences"])]
        a["difference_flag"] = a.included & a.subject.isin(unusual.index)
        log["unusual_pairs_retained"] = len(unusual)
        a["outlier"] |= a.difference_flag
    log["outliers_retained"] = int(a.outlier.sum())
    used = a[a.included].copy()
    if method == "paired":
        used = used.sort_values("subject")
    def vectors(d):
        if continuous:
            return d
        return {name: d.loc[d.group.eq(name), "value"].to_numpy() for name in names}
    groups = vectors(used)
    blocked = list(log.get("review", []))
    if not continuous:
        assert sum(map(len, groups.values())) == len(used)
        if len(outside) and p.get("allow_outside_levels", False) is not True:
            blocked.append("Confirm excluded levels")
    if n < (len(raw) if continuous else len(raw)-outside.sum())*.5:
        blocked.append("More than half lost; assess selection bias")
    def unknown(unit):
        return str(unit or "").strip().lower() in ("", "?", "unknown", "未知")
    if unknown(p.get("unit")):
        blocked.append("Verify measurement unit")
    if any(k in log["flow"] for k in ("conflicting_key", "ambiguous_pair", "invalid_value", "invalid_predictor")):
        blocked.append("Resolve key or value errors")
    if not (p.get("design_basis") or "").strip() and method != "describe":
        blocked.append("Document design and independence before inference")
    for name in names:
        if len(groups[name]) < counts.get(name, 0)*.5:
            blocked.append("More than half lost in "+name+"; assess selection bias")
    if blocked:
        log["review"] = blocked
        method = "describe"

    def estimate(d):
        if continuous:
            return analyse_continuous(d.predictor.to_numpy(), d.value.to_numpy(), method == "describe")
        return analyse(d, method)
    log["primary"] = estimate(groups)
    if used.outlier.any():
        keep = ~used.outlier
        if p["method"] == "paired":
            keep = ~used.subject.isin(used[used.outlier].subject)
        log["sensitivity_no_flags"] = estimate(vectors(used[keep]))
    primary = log["primary"]
    if continuous and unknown(p.get("predictor_unit")):
        log.setdefault("review", []).append("Verify predictor unit")
    if "continuous" in primary:
        fit = primary["continuous"]
        a["fitted"] = fit["intercept"]+fit["slope"]*used.predictor
        a["residual"] = used.value-a.fitted
    a.to_csv(out/"audit.csv", index=False)
    a[a.included].to_csv(out/"clean.csv", index=False)
    if not primary.get("independent_check", {}).get("ok", True):
        log.setdefault("review", []).append("Check numerical disagreement")
    empty_group = any(not details["n"] for details in primary.get("groups", {}).values())
    if not len(used) or empty_group or log.get("review") or "blocked" in primary:
        log["status"] = "partial"
    if len(used):
        try:
            plot(groups, p, out, log)
        except (ImportError, RuntimeError, ValueError) as err:
            log.update(status="partial", plot_error=str(err))


def plot(groups, p, out, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log["versions"]["matplotlib"] = matplotlib.__version__
    if p["method"] == "continuous":
        fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
        ax.scatter(groups.predictor, groups.value, s=15, alpha=.55, color="#156979")
        fit = log["primary"].get("continuous")
        if fit:
            xs = np.array([groups.predictor.min(), groups.predictor.max()])
            ax.plot(xs, fit["intercept"]+fit["slope"]*xs, color="#b33e13")
        ax.set_xlabel(f"{p['predictor']} ({p.get('predictor_unit') or '?'})")
    else:
        groups = {k: x for k, x in groups.items() if len(x)}
        fig, ax = plt.subplots(figsize=(max(6, len(groups)*1.25), 4.5), layout="constrained")
        if p["method"] == "paired":
            ax.plot([1, 2], np.stack(list(groups.values())), color="#39728a", alpha=.28)
        ax.boxplot(list(groups.values()), showfliers=False, widths=.42,
                   medianprops=dict(color="#b33e13", linewidth=2))
        rng = np.random.default_rng(1729)
        for i, x in enumerate(groups.values(), 1):
            offset = 0 if p["method"] == "paired" else rng.uniform(-.15, .15, len(x))
            ax.scatter(np.full(len(x), i)+offset, x, s=12, alpha=.48, color="#156979")
        ax.set_xticks(range(1, len(groups)+1), [f"{k}\nn={len(x)}" for k, x in groups.items()])
        ax.set_xlabel(p["group"])
    label, unit = p["value"], p.get("unit") or "?"
    ax.set_ylabel(label if label.endswith(f"({unit})") else f"{label} ({unit})")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out/"distribution.png", dpi=160)
    plt.close(fig)


def conclude(log, p):
    t = log["primary"]
    frame = dict(definitive=False, primary_source_used=log["primary_source_used"])
    if log["status"] != "ok" or not ("continuous" in t or "contrasts" in t):
        return frame
    if "continuous" in t:
        row = t["continuous"]
        effect = dict(slope=row["slope"], unit=f"{p['unit']}/{p.get('predictor_unit') or '?'}",
                      pearson_r=row["pearson_r"], spearman_rho=row["spearman_rho"])
        precision = dict(slope_ci95=row["slope_ci95"], df=row["df"], p=row["slope_p"])
        n = t["n"]
        prob = row["slope_p"]
    elif "omnibus" in t:
        row = t["omnibus"]
        prob = row["p"]
        n = {k: v["n"] for k, v in t["groups"].items()}
        effect = dict(eta2_H=row["eta2_H"]) if "eta2_H" in row else dict(descriptive_eta2=t["descriptive_eta2"])
        pairs = [{k: r[k] for k in ("first", "second", "p_holm")} for r in t["contrasts"] if r["p_holm"] < .05]
        precision = dict(omnibus=row, group_n=n, significant_holm=pairs, family_size=len(t["contrasts"]))
    else:
        row = t["contrasts"][0]
        effect = dict(first=row["first"], second=row["second"])
        prob = row["p_holm"]
        precision = dict(p=row["p"], p_holm=prob, family_size=len(t["contrasts"]))
        n = [t["groups"][k]["n"] for k in (row["first"], row["second"])]
        if "cliffs_delta" in row:
            effect.update(cliffs_delta=row["cliffs_delta"]["value"])
            precision.update(ci95=row["cliffs_delta"]["bootstrap_ci95"])
        else:
            effect.update(mean_difference=row["mean_difference"], unit=p["unit"])
            precision.update(ci95=row["ci95"], df=row["df"])
    note = ("Non-significance does NOT establish equivalence." if prob >= .05 else
            "Significance alone establishes neither practical importance nor causality.")
    if "omnibus" in t:
        note = f"{row['method']} p={prob:.4g}. {len(pairs)} pairs with Holm p<0.05. {note}"
    return dict(frame, definitive=True, method=row["method"], effect_magnitude=effect, precision=precision,
                evidence_support=f"n={n}. {p['design_basis']} (alpha=0.05). {note}", summary=note)


def run(plan, out):
    out.mkdir(parents=True, exist_ok=False)
    log = dict(status="ok", versions=dict(python=platform.python_version(), numpy=np.__version__,
               pandas=pd.__version__, scipy=scipy.__version__, sqlite=sqlite3.sqlite_version),
               seed=1729, sources={})
    try:
        p = json.loads(plan.read_text(encoding="utf-8-sig"))
        log["case_id"] = p["case_id"]
        for script in ["run.py", "infer.py"]:
            shutil.copyfile(Path(__file__).with_name(script), out/script)
        save(out/"plan.json", p)
        def snapshot(name, key):
            path = Path(name)
            dest = out/(key+path.suffix)
            shutil.copyfile(path, dest)
            log["sources"][key] = dict(path=str(path), sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
            return dest
        single_db = Path(p["file"]).suffix.lower() in (".db", ".sqlite", ".sqlite3")
        paths = {"database" if single_db else "csv": p["file"]}
        if "database" in p:
            if single_db:
                raise ValueError("Dual input requires a delimited file plus database")
            paths["database"] = p["database"]
        declared = p.get("primary_source")
        if declared not in (None, "csv", "database"):
            raise ValueError("Check primary_source")
        frames, issues = {}, []
        for name, path in paths.items():
            try:
                src = snapshot(path, "source" if path == p["file"] else "database")
                data = query(src, p["table"], out, log) if name == "database" else read_delimited(src, p, log)
                if data is None:
                    issues.append(log["query_error"])
                else:
                    frames[name] = data
            except (OSError, sqlite3.Error, ValueError, csv.Error) as err:
                log["query_error" if name == "database" else "csv_error"] = str(err)
                issues.append(f"{name}: {err}")
                if len(paths) == 1:
                    raise
        if not frames and len(paths) > 1:
            raise ValueError("No readable input")
        chosen = declared or next(iter(paths))
        needed = required(p)
        usable = {k for k, d in frames.items() if needed <= set(d) and len(d)}
        available = chosen in usable
        if not available:
            issues.append(f"Check {chosen} source, rows and columns {sorted(needed)}")
        if len(frames) == 2:
            rec = reconcile_sources(frames["csv"], frames["database"], p)
            log["reconciliation"] = rec
            if not rec["ok"]:
                issues.append("Resolve source differences or missing comparison columns")
        if issues:
            log.update(status="partial", recovery_steps=issues + ["Verify inputs, table and primary_source before rerunning"])
            provisional = {}
            for k, d in frames.items():
                if p["value"] in d:
                    f = normalize(d, p)
                    v = pd.to_numeric(f[p["value"]], errors="coerce").astype(float)
                    v = v[np.isfinite(v)]
                    provisional[k] = dict(n=len(v), mean=v.mean() if len(v) else None)
            log["provisional_by_source"] = provisional
            if not available or not declared:
                log["review"] = issues
        bound = available and (not issues or bool(declared))
        log.update(primary_source_declared=declared, primary_source_available=available,
                   primary_source_used=chosen if bound else None, primary={})
        source = chosen if available else next(iter(usable), None)
        if source:
            raw = frames[source]
            log.update(raw_source=source, dimensions=raw.shape, columns=list(raw.columns))
            raw.to_csv(out/"raw.csv", index=False)
            save(out/"analysis.json", dict(log, status="partial"))
            clean(raw, p, out, log)
        log["conclusion_frame"] = conclude(log, p)
    except Exception as err:
        log.update(status="failed", error=f"{type(err).__name__}: {err}")
        raise
    finally:
        save(out/"analysis.json", log)
    print(log["status"], out/"analysis.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
