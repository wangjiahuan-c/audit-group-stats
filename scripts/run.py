"""Run one pre-specified group comparison, keeping input and row provenance."""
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
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        log["tables"] = tables
        if table not in tables:
            raise ValueError("Check table name against tables")
        q = '"'+table.replace('"', '""')+'"'
        sql = f"PRAGMA table_info({q});\nSELECT COUNT(*) FROM {q};\nSELECT * FROM {q};"
        (out/"query.sql").write_text(sql, encoding="utf8")
        log["schema"] = db.execute(f"PRAGMA table_info({q})").fetchall()
        log["count"] = db.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0]
        frame = pd.read_sql_query(f"SELECT * FROM {q}", db)
        frame.to_csv(out/"sql_rows.csv", index=False)
        return frame


def clean(raw, p, out, log):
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
    a = pd.DataFrame(dict(record=np.arange(1, len(f)+1), group=f[g], value=v,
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
    log["iqr_fences"] = {}
    def fences(series):
        l, h = series.quantile([.25, .75])
        return [l-1.5*(h-l), h+1.5*(h-l)]

    for name in names:
        mask = a.included & a.group.eq(name)
        if mask.sum() >= 4:
            bounds = fences(v[mask])
            log["iqr_fences"][name] = bounds
            a.loc[mask & ~v.between(*bounds), "outlier"] = True
    if method == "paired" and a.included.sum() >= 8:
        wide = a[a.included].pivot(index="subject", columns="group", values="value")
        diff = wide[names[0]]-wide[names[1]]
        log["difference_fences"] = fences(diff)
        unusual = diff[~diff.between(*log["difference_fences"])]
        a["difference_flag"] = a.included & a.subject.isin(unusual.index)
        log["unusual_pairs_retained"] = len(unusual)
        a["outlier"] |= a.difference_flag
    log["outliers_retained"] = int(a.outlier.sum())
    a.to_csv(out/"audit.csv", index=False)
    used = a[a.included].copy()
    used.to_csv(out/"clean.csv", index=False)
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
        if retained < n*.5:
            blocked.append("More than half lost in "+name+"; assess selection bias")
    if blocked:
        log["review"] = blocked
        method = "describe"
    log["primary"] = analyse(groups, method)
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
    label, unit = p["value"], p.get("unit") or "?"
    ax.set_ylabel(label if label.endswith(f"({unit})") else f"{label} ({unit})")
    ax.set_xlabel(p["group"])
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out/"distribution.png", dpi=160)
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
            shutil.copyfile(Path(__file__).with_name(script), out/script)
        save(out/"plan.json", p)
        def snapshot(name, key):
            path = Path(name)
            dest = out/(key+path.suffix)
            shutil.copyfile(path, dest)
            log["sources"][key] = dict(path=str(path), sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
            return dest
        src = snapshot(p["file"], "source")
        if src.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            raw = query(src, p["table"], out, log)
        else:
            sep = p.get("sep", ",")
            with src.open(encoding="utf-8-sig", newline="") as fh:
                records = csv.reader(fh, delimiter=sep)
                header = next(records)
                if len(set(header)) != len(header) or not all(header):
                    raise ValueError("Check duplicate or empty column names")
                rows = list(records)
                if any(len(row) != len(header) for row in rows):
                    raise ValueError("Ragged row; check delimiter and quoting")
            raw = pd.DataFrame(rows, columns=header)
        log["dimensions"] = raw.shape
        log["columns"] = list(raw.columns)
        raw.to_csv(out/"raw.csv", index=False)
        save(out/"analysis.json", dict(log, status="partial"))
        if "database" in p:
            try:
                db = query(snapshot(p["database"], "database"), p["table"], out, log)
                cols = p["compare"]
                def counts(d):
                    return Counter(tuple(None if pd.isna(v) or v == "" else
                                         float(v) if c in p.get("numeric", []) else str(v)
                                         for c, v in zip(cols, row))
                                   for row in d[cols].itertuples(index=False, name=None))
                a, b = counts(raw), counts(db)
                log["reconciliation"] = dict(columns=cols, csv_only=sum((a-b).values()),
                    db_only=sum((b-a).values()), examples=[list((x-y).items())[:3] for x,y in [(a,b),(b,a)]])
                if a != b:
                    log["status"] = "partial"
            except (OSError, sqlite3.Error, ValueError, KeyError, pd.errors.DatabaseError) as err:
                log.update(status="partial", query_error=str(err))
        clean(raw, p, out, log)
    except Exception as err:
        log.update(status="failed", error=f"{type(err).__name__}: {err}")
        raise
    finally:
        save(out/"analysis.json", log)
    print(log["status"], out/"analysis.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
