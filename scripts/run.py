"""Run one pre-specified statistical analysis with strict primary-source binding,
order-invariant dual-source reconciliation, and row-level provenance."""
import csv
import hashlib
import json
import platform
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
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only = ON;")
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        log["tables"] = tables
        if table not in tables:
            raise ValueError(f"Table {table!r} not found in database; available tables: {tables}")
        q = '"' + table.replace('"', '""') + '"'
        sql = f"PRAGMA table_info({q});\nSELECT COUNT(*) FROM {q};\nSELECT * FROM {q};"
        (out / "query.sql").write_text(sql, encoding="utf8")
        log["schema"] = db.execute(f"PRAGMA table_info({q})").fetchall()
        log["count"] = db.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0]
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


def _num_close_sym(a, b, atol, rtol):
    """Symmetric tolerance check so left/right order never affects verdict."""
    return abs(a - b) <= (atol + rtol * max(abs(a), abs(b)))


def _tuples_close(row_a, row_b, cols, numeric_cols, atol, rtol):
    max_diff = 0.0
    for c, va, vb in zip(cols, row_a, row_b):
        if va is None or vb is None:
            if va != vb:
                return False, max_diff
        elif c in numeric_cols and isinstance(va, float) and isinstance(vb, float):
            d = abs(va - vb)
            if not _num_close_sym(va, vb, atol, rtol):
                return False, max_diff
            if d > max_diff:
                max_diff = d
        elif va != vb:
            return False, max_diff
    return True, max_diff


def reconcile_sources(raw, db, p):
    """Order-invariant dual-source reconciliation:
    1. Align by proven unique key when declared & verified unique in both sources.
    2. Without a proven unique key: subtract exact multiset matches first.
       - If atol=rtol=0 -> exact multiset verdict.
       - If single numeric column with tolerance -> sort within each non-numeric group bucket
         and match deterministically (100% invariant to row order).
       - If multiple numeric columns with tolerance and ambiguous candidate pairings -> do NOT
         adjudicate by row order; report explicit unresolved ambiguous items and set ok=False.
    """
    cols = list(p.get("compare") or [])
    required_cols = []
    for c in [p.get("group"), p.get("predictor"), p.get("value"), p.get("subject")] + list(p.get("key") or []) + list(p.get("filter_cols") or []) + list(p.get("covariates") or []):
        if c and c not in required_cols:
            required_cols.append(c)
    missing_from_compare = [c for c in required_cols if c not in cols]

    missing_map = p.get("missing", {})
    numeric_cols = set(p.get("numeric", []))
    atol = float(p.get("compare_atol", 0.0))
    rtol = float(p.get("compare_rtol", 0.0))

    missing_in_raw = [c for c in cols if c not in raw.columns]
    missing_in_db = [c for c in cols if c not in db.columns]
    if missing_in_raw or missing_in_db:
        return dict(
            ok=False,
            matching_strategy="schema_mismatch",
            columns=cols,
            required_analysis_columns=required_cols,
            missing_from_compare=missing_from_compare,
            missing_in_csv=missing_in_raw,
            missing_in_database=missing_in_db,
            tolerance=dict(atol=atol, rtol=rtol),
            csv_only=len(raw),
            db_only=len(db),
            ambiguous_unresolved=[],
            max_numeric_diff=None,
            examples=[],
        )

    def build_tuples(df):
        out_t = []
        for row in df[cols].itertuples(index=False, name=None):
            out_t.append(tuple(_normalize_cell(c, v, missing_map, numeric_cols) for c, v in zip(cols, row)))
        return out_t

    ta, tb = build_tuples(raw), build_tuples(db)
    key_cols = [c for c in (p.get("key") or []) if c in cols]
    max_num_diff = 0.0
    ambiguous_unresolved = []

    # Strategy 1: Proven unique key alignment (100% order-invariant)
    key_proven = False
    if key_cols:
        k_idx = [cols.index(kc) for kc in key_cols]
        ka = [tuple(r[i] for i in k_idx) for r in ta]
        kb = [tuple(r[i] for i in k_idx) for r in tb]
        a_valid = all(None not in k for k in ka) and len(set(ka)) == len(ka)
        b_valid = all(None not in k for k in kb) and len(set(kb)) == len(kb)
        if a_valid and b_valid:
            key_proven = True
            map_a = dict(zip(ka, ta))
            map_b = dict(zip(kb, tb))
            only_a = sorted(set(map_a) - set(map_b))
            only_b = sorted(set(map_b) - set(map_a))
            val_diffs = []
            for k in sorted(set(map_a) & set(map_b)):
                ok_row, d = _tuples_close(map_a[k], map_b[k], cols, numeric_cols, atol, rtol)
                if d > max_num_diff:
                    max_num_diff = d
                if not ok_row:
                    val_diffs.append(dict(key=list(k), csv=list(map_a[k]), database=list(map_b[k])))
            csv_only = len(only_a) + len(val_diffs)
            db_only = len(only_b) + len(val_diffs)
            ok = (csv_only == 0 and db_only == 0 and not missing_from_compare)
            return dict(
                ok=ok,
                matching_strategy="unique_key",
                key_columns=key_cols,
                columns=cols,
                required_analysis_columns=required_cols,
                missing_from_compare=missing_from_compare,
                tolerance=dict(atol=atol, rtol=rtol),
                csv_only=csv_only,
                db_only=db_only,
                key_value_mismatches=len(val_diffs),
                ambiguous_unresolved=[],
                max_numeric_diff=max_num_diff,
                examples=[only_a[:3], only_b[:3], val_diffs[:3]],
            )

    # Strategy 2: Keyless reconciliation — start with exact multiset subtraction (100% order-invariant)
    ca, cb = Counter(ta), Counter(tb)
    rem_a_ctr = ca - cb
    rem_b_ctr = cb - ca

    if atol == 0.0 and rtol == 0.0 or (not rem_a_ctr and not rem_b_ctr):
        csv_only = sum(rem_a_ctr.values())
        db_only = sum(rem_b_ctr.values())
        ok = (csv_only == 0 and db_only == 0 and not missing_from_compare)
        return dict(
            ok=ok,
            matching_strategy="exact_multiset",
            columns=cols,
            required_analysis_columns=required_cols,
            missing_from_compare=missing_from_compare,
            tolerance=dict(atol=atol, rtol=rtol),
            csv_only=csv_only,
            db_only=db_only,
            ambiguous_unresolved=[],
            max_numeric_diff=0.0,
            examples=[list(rem_a_ctr.items())[:3], list(rem_b_ctr.items())[:3]],
        )

    # Tolerance-aware keyless reconciliation grouped by exact non-numeric key
    num_indices = [i for i, c in enumerate(cols) if c in numeric_cols]
    non_num_indices = [i for i, c in enumerate(cols) if c not in numeric_cols]

    rem_a = list(rem_a_ctr.elements())
    rem_b = list(rem_b_ctr.elements())
    buckets_a = defaultdict(list)
    buckets_b = defaultdict(list)
    for r in rem_a:
        buckets_a[tuple(r[i] for i in non_num_indices)].append(r)
    for r in rem_b:
        buckets_b[tuple(r[i] for i in non_num_indices)].append(r)

    csv_only_items = []
    db_only_items = []

    if len(num_indices) == 1:
        # 1D numeric tolerance: sort ascending within each non-numeric group (mathematically order-invariant!)
        ni = num_indices[0]
        strategy = "keyless_sorted_1d_tolerance"
        for bkey in sorted(set(buckets_a) | set(buckets_b), key=str):
            la = buckets_a.get(bkey, [])
            lb = buckets_b.get(bkey, [])
            # Split float vs non-float (None / unparsed string) — non-floats only match exact (already subtracted)
            fa = sorted([r for r in la if isinstance(r[ni], float)], key=lambda r: r[ni])
            fb = sorted([r for r in lb if isinstance(r[ni], float)], key=lambda r: r[ni])
            csv_only_items.extend([r for r in la if not isinstance(r[ni], float)])
            db_only_items.extend([r for r in lb if not isinstance(r[ni], float)])
            i = j = 0
            while i < len(fa) and j < len(fb):
                va, vb = fa[i][ni], fb[j][ni]
                if _num_close_sym(va, vb, atol, rtol):
                    max_num_diff = max(max_num_diff, abs(va - vb))
                    i += 1
                    j += 1
                elif va < vb:
                    csv_only_items.append(fa[i])
                    i += 1
                else:
                    db_only_items.append(fb[j])
                    j += 1
            csv_only_items.extend(fa[i:])
            db_only_items.extend(fb[j:])
    else:
        # Multi-column numeric tolerance without a unique key: match ONLY unambiguous 1-to-1 pairs;
        # flag any ambiguous multi-partner component as unresolved instead of adjudicating by row order!
        strategy = "keyless_multicolumn_tolerance"
        for bkey in sorted(set(buckets_a) | set(buckets_b), key=str):
            la = sorted(buckets_a.get(bkey, []), key=lambda r: tuple("" if x is None else str(x) for x in r))
            lb = sorted(buckets_b.get(bkey, []), key=lambda r: tuple("" if x is None else str(x) for x in r))
            if not la:
                db_only_items.extend(lb)
                continue
            if not lb:
                csv_only_items.extend(la)
                continue
            adj_a = [[] for _ in la]
            adj_b = [[] for _ in lb]
            for ia, ra in enumerate(la):
                for ib, rb in enumerate(lb):
                    ok_pair, d = _tuples_close(ra, rb, cols, numeric_cols, atol, rtol)
                    if ok_pair:
                        adj_a[ia].append((ib, d))
                        adj_b[ib].append((ia, d))
            matched_a, matched_b = set(), set()
            for ia, nbrs in enumerate(adj_a):
                if len(nbrs) == 1:
                    ib, d = nbrs[0]
                    if len(adj_b[ib]) == 1:
                        matched_a.add(ia)
                        matched_b.add(ib)
                        max_num_diff = max(max_num_diff, d)
            rem_ia = [ia for ia in range(len(la)) if ia not in matched_a]
            rem_ib = [ib for ib in range(len(lb)) if ib not in matched_b]
            for ia in rem_ia:
                if adj_a[ia]:
                    ambiguous_unresolved.append(dict(group=list(bkey), side="csv", row=list(la[ia]), candidate_matches=len(adj_a[ia])))
                else:
                    csv_only_items.append(la[ia])
            for ib in rem_ib:
                if adj_b[ib]:
                    ambiguous_unresolved.append(dict(group=list(bkey), side="database", row=list(lb[ib]), candidate_matches=len(adj_b[ib])))
                else:
                    db_only_items.append(lb[ib])
        if ambiguous_unresolved:
            strategy = "keyless_multicolumn_ambiguous"

    csv_only = len(csv_only_items)
    db_only = len(db_only_items)
    ok = (csv_only == 0 and db_only == 0 and not ambiguous_unresolved and not missing_from_compare)
    return dict(
        ok=ok,
        matching_strategy=strategy,
        columns=cols,
        required_analysis_columns=required_cols,
        missing_from_compare=missing_from_compare,
        tolerance=dict(atol=atol, rtol=rtol),
        csv_only=csv_only,
        db_only=db_only,
        ambiguous_unresolved=ambiguous_unresolved[:20],
        ambiguous_count=len(ambiguous_unresolved),
        max_numeric_diff=max_num_diff,
        examples=[list(Counter(csv_only_items).items())[:3], list(Counter(db_only_items).items())[:3]],
    )


def _quick_desc(df, p):
    gcol, ycol = p.get("group"), p["value"]
    if ycol not in df.columns:
        return {}
    if p.get("method") == "continuous" or not gcol or gcol not in df.columns:
        vals = pd.to_numeric(df[ycol].astype("string").str.strip(), errors="coerce").dropna().to_numpy(dtype=float)
        return dict(overall=dict(n=len(vals), mean=float(vals.mean()) if len(vals) else None))
    f_tmp = df[[gcol, ycol]].astype("string").apply(lambda s: s.str.strip())
    vals = pd.to_numeric(f_tmp[ycol], errors="coerce")
    out_d = {}
    for lv in [str(x) for x in p.get("levels", [])]:
        arr = vals[f_tmp[gcol].eq(lv)].dropna().to_numpy(dtype=float)
        out_d[lv] = dict(n=len(arr), mean=float(arr.mean()) if len(arr) else None)
    return out_d


def _build_caption_and_conclusion(primary, p, flow, denominators, blocked_reasons, primary_source_used=None):
    unit = p.get("unit") or "?"
    y_col = p["value"]
    src_tag = f" [primary_source={primary_source_used}]" if primary_source_used else ""

    if p.get("method") == "continuous":
        x_col = p["predictor"]
        x_unit = p.get("predictor_unit") or ""
        n_inc = primary.get("n", 0)
        caption = f"Continuous relationship between {y_col} ({unit}) and {x_col}{f' ({x_unit})' if x_unit else ''} (n={n_inc}{src_tag}). Scatter with OLS fit and 95% confidence band; no artificial grouping."
        if blocked_reasons or "continuous" not in primary:
            return caption, dict(
                definitive=False,
                primary_source_used=primary_source_used,
                unit=unit,
                denominators=denominators,
                summary=f"Provisional descriptive summary only (n={n_inc}); definitive inference withheld pending: {blocked_reasons or primary.get('blocked')}.",
                limits="Do not interpret provisional summaries as formal inferential conclusions until flagged issues are resolved.",
            )
        ct = primary["continuous"]
        sig_note = (
            "Non-significant result does NOT establish absence of relationship or equivalence; interpret the 95% CI bounds."
            if ct["pearson_p"] >= 0.05
            else "Statistical significance reflects sample evidence against zero linear association, not causal proof."
        )
        return caption, dict(
            definitive=True,
            primary_source_used=primary_source_used,
            direction=ct["direction"],
            unit=unit,
            denominators=denominators,
            effect_magnitude=dict(slope=ct["slope"], pearson_r=ct["pearson_r"], spearman_rho=ct["spearman_rho"], r2=ct["r2"]),
            precision=dict(slope_se=ct["slope_se"], slope_ci95=ct["slope_ci95"], pearson_ci95=ct["pearson_ci95"], df=ct["df"], pearson_p=ct["pearson_p"], spearman_p=ct["spearman_p"]),
            evidence_support=f"Based on n={ct['n']} complete observations ({p.get('design_basis')}). {sig_note}",
            summary=(
                f"OLS slope = {ct['slope']:.6g} {unit}/unit (95% CI [{ct['slope_ci95'][0]:.6g}, {ct['slope_ci95'][1]:.6g}], "
                f"df={ct['df']}), Pearson r = {ct['pearson_r']:.4g} (two-sided p = {ct['pearson_p']:.6g}), "
                f"Spearman rho = {ct['spearman_rho']:.4g} (p = {ct['spearman_p']:.6g}), n={ct['n']}{src_tag}."
            ),
            limits=sig_note,
        )

    g_col = p["group"]
    grp_n = ", ".join(f"{k} (n={v.get('n', 0)})" for k, v in (primary.get("groups") or {}).items())
    caption = f"Distribution of {y_col} ({unit}) by {g_col}: {grp_n}{src_tag}. Box: Q1-Q3 with median; whiskers: 1.5 IQR; all included observations shown."
    if blocked_reasons or "contrasts" not in primary:
        return caption, dict(
            definitive=False,
            primary_source_used=primary_source_used,
            unit=unit,
            denominators=denominators,
            summary=f"Provisional descriptive summary only ({grp_n}{src_tag}); definitive inference withheld pending resolution of: {blocked_reasons or primary.get('blocked')}.",
            limits="Do not interpret provisional summaries as formal inferential conclusions until flagged issues are resolved.",
        )
    c0 = primary["contrasts"][0]
    m_fam = len(primary["contrasts"])
    direction = f"{c0['first']} - {c0['second']}"
    non_sig = c0["p_holm"] >= 0.05
    sig_note = (
        "Two-sided p >= 0.05 indicates insufficient evidence to reject equal centers; non-significance does NOT establish equivalence — inspect the 95% CI bounds for plausible effect sizes."
        if non_sig
        else "Inference depends on the stated design_basis and sample scope; evaluate practical magnitude alongside the 95% CI."
    )
    if "mean_difference" in c0:
        eff_mag = dict(
            direction=direction,
            mean_difference=c0["mean_difference"],
            cohen_d=c0.get("cohen_d"),
            hedges_g_approx=c0.get("hedges_g_approx"),
            dz=c0.get("dz"),
            unit=unit,
        )
        prec = dict(
            se=c0["se"],
            ci95=c0["ci95"],
            ci95_width=c0["ci95"][1] - c0["ci95"][0],
            df=c0["df"],
            t=c0["t"],
            p=c0["p"],
            p_holm=c0["p_holm"],
            family_size=m_fam,
        )
        summary = (
            f"{c0['method']} ({direction}{src_tag}): mean difference = {c0['mean_difference']:.6g} {unit}, "
            f"individual 95% CI [{c0['ci95'][0]:.6g}, {c0['ci95'][1]:.6g}] {unit}, "
            f"t({c0['df']:.4g}) = {c0['t']:.4g}, two-sided p = {c0['p']:.6g} (Holm p = {c0['p_holm']:.6g}, m={m_fam}). "
            f"Sample sizes: {grp_n}. {sig_note}"
        )
    else:
        eff_mag = dict(direction=direction, cliffs_delta=c0["cliffs_delta"]["value"], unit=unit)
        prec = dict(U=c0["U"], p=c0["p"], p_holm=c0["p_holm"], family_size=m_fam, cliffs_delta_ci95=c0["cliffs_delta"].get("bootstrap_ci95"))
        summary = (
            f"{c0['method']} ({direction}{src_tag}): U = {c0['U']:.6g}, two-sided p = {c0['p']:.6g} "
            f"(Holm p = {c0['p_holm']:.6g}, m={m_fam}), Cliff delta = {c0['cliffs_delta']['value']:.4g}. "
            f"Sample sizes: {grp_n}. {sig_note}"
        )
    return caption, dict(
        definitive=True,
        primary_source_used=primary_source_used,
        direction=direction,
        unit=unit,
        denominators=denominators,
        effect_magnitude=eff_mag,
        precision=prec,
        evidence_support=f"Sample sizes: {grp_n} ({p.get('design_basis')}). {sig_note}",
        ci_note="95% CI is an individual two-sided interval for each contrast, not a simultaneous family-wide interval.",
        summary=summary,
        limits=sig_note,
    )


def clean_and_analyze_continuous(raw, p, out, log, block_reasons):
    x_col, y_col = p["predictor"], p["value"]
    if x_col == y_col or not len(raw):
        raise ValueError("Need distinct predictor and outcome and nonempty data")
    f = raw.astype("string").apply(lambda s: s.str.strip())
    for col in f:
        f[col] = f[col].mask(f[col].isin([""] + p.get("missing", {}).get(col, [])))
    log["missing"] = f.isna().sum().to_dict()
    xv = pd.to_numeric(f[x_col], errors="coerce").astype(float)
    yv = pd.to_numeric(f[y_col], errors="coerce").astype(float)
    bad_x = ~np.isfinite(xv) & f[x_col].notna()
    bad_y = ~np.isfinite(yv) & f[y_col].notna()
    a = pd.DataFrame(dict(record=np.arange(1, len(f) + 1), predictor=xv, value=yv, reason=""))

    def exclude(mask, reason):
        a.loc[mask & a.reason.eq(""), "reason"] = reason

    exclude(f[x_col].isna(), "missing_predictor")
    exclude(bad_x, "invalid_predictor")
    exclude(f[y_col].isna(), "missing_value")
    exclude(bad_y, "invalid_value")
    a["included"] = a.reason.eq("")
    log["flow"] = a.reason.replace("", "included").value_counts().to_dict()
    assert sum(log["flow"].values()) == len(raw), "exclusion flow conservation violated"
    denominators = dict(raw_rows=len(raw), distinct_units=len(raw), included_rows=int(a.included.sum()), valid_pairs=int(a.included.sum()))
    log["denominators"] = denominators
    a.to_csv(out / "audit.csv", index=False)
    used = a[a.included].copy()
    used.to_csv(out / "clean.csv", index=False)

    blocked = list(block_reasons)
    if str(p.get("unit") or "").strip().lower() in ("", "?", "unknown", "未知"):
        blocked.append("Verify measurement unit")
    if any(k in log["flow"] for k in ("invalid_predictor", "invalid_value")):
        blocked.append("Resolve invalid numeric tokens")
    if not p.get("design_basis"):
        blocked.append("Document design and independence before inference")
    if blocked:
        log["review"] = blocked
        log["primary"] = dict(x=analyse_continuous(used["predictor"].to_numpy(), used["value"].to_numpy())["x"],
                              y=analyse_continuous(used["predictor"].to_numpy(), used["value"].to_numpy())["y"],
                              n=len(used))
    else:
        log["primary"] = analyse_continuous(used["predictor"].to_numpy(), used["value"].to_numpy())
    caption, conclusion = _build_caption_and_conclusion(log["primary"], p, log["flow"], denominators, blocked, log.get("primary_source_used"))
    log["figure_caption"] = caption
    log["conclusion_frame"] = conclusion
    if not len(used) or blocked or "blocked" in log["primary"]:
        log["status"] = "partial"
    if len(used) >= 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        log["versions"]["matplotlib"] = matplotlib.__version__
        fig, ax = plt.subplots(figsize=(6.2, 4.5), layout="constrained")
        ax.scatter(used["predictor"], used["value"], s=18, alpha=0.6, color="#156979")
        if "continuous" in log["primary"]:
            ct = log["primary"]["continuous"]
            xs = np.linspace(used["predictor"].min(), used["predictor"].max(), 100)
            ax.plot(xs, ct["intercept"] + ct["slope"] * xs, color="#b33e13", linewidth=1.8)
        ax.set_xlabel(x_col)
        unit = p.get("unit") or "?"
        ax.set_ylabel(y_col if y_col.endswith(f"({unit})") else f"{y_col} ({unit})")
        ax.spines[["right", "top"]].set_visible(False)
        fig.savefig(out / "distribution.png", dpi=160)
        plt.close(fig)


def clean(raw, p, out, log, block_reasons=None):
    block_reasons = list(block_reasons or [])
    if p["method"] == "continuous":
        return clean_and_analyze_continuous(raw, p, out, log, block_reasons)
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
    blocked = list(block_reasons)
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
    if blocked:
        log["review"] = blocked
        method = "describe"
    if log["undeclared_groups"] and not p.get("allow_outside_levels", False):
        log["undeclared_group_notice"] = (
            f"Excluded undeclared group level(s) outside declared levels {names}: {log['undeclared_groups']}"
        )
    log["primary"] = analyse(groups, method)
    caption, conclusion = _build_caption_and_conclusion(log["primary"], p, log["flow"], denominators, blocked, log.get("primary_source_used"))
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
        is_single_db = src.suffix.lower() in (".db", ".sqlite", ".sqlite3")
        if is_single_db:
            raw = query(src, p["table"], out, log)
        else:
            raw = read_delimited(src, p, log)
        log["dimensions"] = raw.shape
        log["columns"] = list(raw.columns)
        raw.to_csv(out / "raw.csv", index=False)
        save(out / "analysis.json", dict(log, status="partial"))

        # Separate (A) primary-source binding from (B) secondary-source reconciliation!
        primary_src = str(p.get("primary_source") or "").strip().lower()
        block_reasons = []
        recovery_steps = []
        analysis_frame = raw
        log["primary_source_declared"] = primary_src or None
        log["primary_source_used"] = "database" if is_single_db else "csv"
        log["primary_source_available"] = True

        if "database" in p:
            db_frame = None
            db_err = None
            try:
                db_frame = query(snapshot(p["database"], "database"), p["table"], out, log)
            except (OSError, sqlite3.Error, ValueError, KeyError, pd.errors.DatabaseError) as err:
                db_err = str(err)
                log["query_error"] = db_err

            # Step A: Bind designated primary source FIRST (never switch sources because reconciliation passed!)
            if primary_src == "database":
                if db_frame is not None:
                    analysis_frame = db_frame
                    log["primary_source_used"] = "database"
                    log["primary_source_available"] = True
                else:
                    log["status"] = "partial"
                    log["primary_source_available"] = False
                    log["primary_source_used"] = "csv_provisional_fallback"
                    block_reasons.append(f"Designated primary_source='database' unavailable ({db_err})")
                    recovery_steps.extend([
                        f"Inspect available SQLite tables ({log.get('tables', [])}) and correct `table` in plan.json.",
                        "Re-run once the authoritative database table is accessible, or obtain workorder confirmation before switching primary_source.",
                    ])
                    log["provisional_by_source"] = dict(csv=_quick_desc(raw, p), database=None)
            elif primary_src == "csv":
                analysis_frame = raw
                log["primary_source_used"] = "csv"
                log["primary_source_available"] = True
                if db_err is not None:
                    log["status"] = "partial"
                    recovery_steps.append(f"Secondary database reconciliation failed ({db_err}); verify table name {p.get('table')!r} against {log.get('tables', [])}.")
                    log["provisional_by_source"] = dict(csv=_quick_desc(raw, p), database=None)
            else:
                # No primary_source declared
                if db_err is not None:
                    log["status"] = "partial"
                    block_reasons.append(f"Dual-source database check failed without designated primary_source ({db_err})")
                    recovery_steps.append(f"Verify SQLite table {p.get('table')!r} against {log.get('tables', [])} and specify primary_source.")
                    log["provisional_by_source"] = dict(csv=_quick_desc(raw, p), database=None)

            # Step B: Secondary-source reconciliation (independent of primary binding)
            if db_frame is not None:
                recon = reconcile_sources(raw, db_frame, p)
                log["reconciliation"] = recon
                if not recon["ok"]:
                    log["status"] = "partial"
                    log["provisional_by_source"] = dict(csv=_quick_desc(raw, p), database=_quick_desc(db_frame, p))
                    if not primary_src:
                        block_reasons.append("Unresolved dual-source discrepancy without designated primary_source")
                        recovery_steps.append("Resolve source differences or declare an authorized primary_source ('csv' or 'database') in plan.json.")
                    else:
                        recovery_steps.append(
                            f"Secondary source differs from primary_source={primary_src!r} (csv_only={recon['csv_only']}, db_only={recon['db_only']}, ambiguous={recon.get('ambiguous_count', 0)}); audit discrepancy."
                        )
                elif not primary_src and (recon.get("max_numeric_diff") or 0.0) > 0.0:
                    log["provisional_by_source"] = dict(csv=_quick_desc(raw, p), database=_quick_desc(db_frame, p))
                    log["dual_source_tolerance_notice"] = (
                        f"CSV and database agree within tolerance (max_numeric_diff={recon['max_numeric_diff']}); "
                        "declare primary_source explicitly to lock estimator provenance."
                    )

        if recovery_steps:
            log["recovery_steps"] = recovery_steps
        clean(analysis_frame, p, out, log, block_reasons=block_reasons)
    except Exception as err:
        log.update(status="failed", error=f"{type(err).__name__}: {err}")
        raise
    finally:
        save(out / "analysis.json", log)
    print(log["status"], out / "analysis.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
