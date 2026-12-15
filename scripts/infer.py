"""Two-sided inference for continuous endpoints (group comparisons & continuous relationships)."""
from itertools import combinations
import numpy as np
from scipy import stats as st


def describe(x):
    n = len(x)
    if not n:
        return dict(n=0)
    q = np.percentile(x, [0, 25, 50, 75, 100])
    out = dict(n=n, mean=x.mean(), min=q[0], q1=q[1], median=q[2], q3=q[3],
               max=q[4], iqr=q[3]-q[1], sd=x.std(ddof=1) if n > 1 else None)
    if n > 1:
        margin = st.t.ppf(.975, n-1)*out["sd"]/np.sqrt(n)
        out["mean_ci95_t"] = [x.mean()-margin, x.mean()+margin]
    if n > 2 and np.ptp(x):
        out["skew"] = st.skew(x, bias=False)
        if n <= 5000:
            w, p = st.shapiro(x)
            out.update(shapiro_W=w, shapiro_p=p)
    return out


def welch(groups):
    n = np.array(list(map(len, groups)))
    m = np.array([x.mean() for x in groups])
    w = n / np.array([x.var(ddof=1) for x in groups])
    k = len(n)
    b = np.sum((1-w/w.sum())**2/(n-1))/(k*k-1)
    f = np.sum(w*(m-np.average(m, weights=w))**2)/((k-1)*(1+2*(k-2)*b))
    df = 1/(3*b)
    return dict(method="Welch ANOVA", F=f, df1=k-1, df2=df, p=st.f.sf(f, k-1, df))


def eta(groups):
    mean = np.concatenate(groups).mean()
    between = sum(len(x)*(x.mean()-mean)**2 for x in groups)
    total = sum(np.sum((x-mean)**2) for x in groups)
    return between / total if total else np.nan


def delta(x, y):
    sy = np.sort(y)
    return (np.searchsorted(sy, x).mean()+np.searchsorted(sy, x, side="right").mean())/len(y)-1


def standardized(groups):
    if len(groups) == 1:
        d = groups[0]
        return d.mean()/d.std(ddof=1) if np.ptp(d) else np.nan
    x, y = groups
    df = len(x)+len(y)-2
    pooled = ((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/df
    return (x.mean()-y.mean())/np.sqrt(pooled) if pooled else np.nan


def resample(groups, fn, rng):
    vals = np.array([fn([rng.choice(x, len(x)) for x in groups]) for _ in range(2000)])
    valid = vals[np.isfinite(vals)]
    return dict(value=fn(groups), valid=len(valid),
                bootstrap_ci95=np.percentile(valid, [2.5, 97.5]) if len(valid) >= 1900 else None)


def adjust_holm(p_values):
    """Unified Holm-Bonferroni adjustment from raw p-values (for within- or cross-endpoint families)."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, min(1.0, (m - rank) * float(p_values[idx])))
        adjusted[idx] = prev
    return adjusted


def contrast(x, y, method, rng):
    if method == "rank":
        u, p = st.mannwhitneyu(x, y, alternative="two-sided", method="auto")
        return dict(method="Mann-Whitney", U=u, p=p,
                    cliffs_delta=resample([x, y], lambda a: delta(*a), rng))
    diff = x.mean()-y.mean()
    if method == "paired":
        d = x-y
        diff = d.mean()
        df = len(d)-1
        se = st.sem(d)
        effect = dict(dz=standardized([d]), dz_uncertainty=resample([d], standardized, rng))
    else:
        nx, ny = len(x), len(y)
        vx, vy = x.var(ddof=1), y.var(ddof=1)
        pooled = ((nx-1)*vx+(ny-1)*vy)/(nx+ny-2)
        d = standardized([x, y])
        effect = dict(cohen_d=d, hedges_g_approx=d*(1-3/(4*(nx+ny-2)-1)),
                      d_uncertainty=resample([x, y], standardized, rng))
        if method == "classic":
            se, df = np.sqrt(pooled*(1/nx+1/ny)), nx+ny-2
        else:
            a, b = vx/nx, vy/ny
            se, df = np.sqrt(a+b), (a+b)**2/(a*a/(nx-1)+b*b/(ny-1))
    t = diff/se
    h = st.t.ppf(.975, df)*se
    return dict(method=method+" t", mean_difference=diff, se=se, t=t, df=df,
                p=2*st.t.sf(abs(t), df), ci95=[diff-h, diff+h],
                ci95_type="individual_two_sided_95", **effect)


def independent_verify_contrast(x, y, method, computed, atol=1e-12, rtol=1e-9):
    """Independently recompute primary contrast via scipy.stats to cross-check exact unrounded values."""
    if method == "rank":
        u_ref, p_ref = st.mannwhitneyu(x, y, alternative="two-sided", method="auto")
        ok = bool(np.isclose(computed["U"], u_ref, rtol=rtol, atol=atol)
                  and np.isclose(computed["p"], p_ref, rtol=rtol, atol=atol))
        return dict(ok=ok, method="scipy.stats.mannwhitneyu", n_first=len(x), n_second=len(y),
                    U_ref=float(u_ref), p_ref=float(p_ref), atol=atol, rtol=rtol)
    if method == "paired":
        res = st.ttest_rel(x, y)
    elif method == "classic":
        res = st.ttest_ind(x, y, equal_var=True)
    else:
        res = st.ttest_ind(x, y, equal_var=False)
    ci_ref = res.confidence_interval(confidence_level=0.95)
    diff_ref = float(np.mean(x - y)) if method == "paired" else float(np.mean(x) - np.mean(y))
    checks = [
        np.isclose(computed["mean_difference"], diff_ref, rtol=rtol, atol=atol),
        np.isclose(computed["t"], float(res.statistic), rtol=rtol, atol=atol),
        np.isclose(computed["df"], float(res.df), rtol=rtol, atol=atol),
        np.isclose(computed["p"], float(res.pvalue), rtol=rtol, atol=atol),
        np.isclose(computed["ci95"][0], float(ci_ref.low), rtol=rtol, atol=atol),
        np.isclose(computed["ci95"][1], float(ci_ref.high), rtol=rtol, atol=atol),
    ]
    return dict(
        ok=all(bool(c) for c in checks),
        method=f"scipy.stats.{'ttest_rel' if method == 'paired' else 'ttest_ind'}",
        n_first=len(x),
        n_second=len(y),
        direction="positive" if diff_ref > 0 else ("negative" if diff_ref < 0 else "zero"),
        mean_difference_ref=diff_ref,
        t_ref=float(res.statistic),
        df_ref=float(res.df),
        p_ref=float(res.pvalue),
        ci95_ref=[float(ci_ref.low), float(ci_ref.high)],
        atol=atol,
        rtol=rtol,
    )


def analyse_continuous(x, y):
    """Continuous predictor-outcome analysis without artificial grouping (Pearson, Spearman, OLS slope + 95% CI)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    out = dict(x=describe(x), y=describe(y), n=n)
    if n < 3 or not np.ptp(x) or not np.ptp(y):
        return dict(out, blocked="Need n >= 3 with non-zero variance in both predictor and outcome")
    lr = st.linregress(x, y)
    df = n - 2
    t_crit = float(st.t.ppf(0.975, df))
    slope = float(lr.slope)
    se_slope = float(lr.stderr)
    slope_ci95 = [slope - t_crit * se_slope, slope + t_crit * se_slope]
    pr, pp = st.pearsonr(x, y)
    sr, sp = st.spearmanr(x, y)
    # Fisher-z 95% CI for Pearson r when n >= 4 and |r| < 1
    if n >= 4 and abs(pr) < 1.0:
        z = float(np.arctanh(pr))
        z_se = 1.0 / np.sqrt(n - 3)
        r_ci95 = [float(np.tanh(z - 1.959963984540054 * z_se)), float(np.tanh(z + 1.959963984540054 * z_se))]
    else:
        r_ci95 = None
    # Independent cross-check via numpy polyfit / cov
    cov_xy = float(np.cov(x, y, ddof=1)[0, 1])
    var_x = float(np.var(x, ddof=1))
    slope_ref = cov_xy / var_x
    r_ref = cov_xy / np.sqrt(var_x * float(np.var(y, ddof=1)))
    indep_ok = bool(np.isclose(slope, slope_ref, rtol=1e-9, atol=1e-12) and np.isclose(pr, r_ref, rtol=1e-9, atol=1e-12))
    out["continuous"] = dict(
        method="OLS + Pearson/Spearman",
        n=n,
        df=df,
        slope=slope,
        slope_se=se_slope,
        slope_ci95=slope_ci95,
        intercept=float(lr.intercept),
        r2=float(pr * pr),
        pearson_r=float(pr),
        pearson_ci95=r_ci95,
        pearson_p=float(pp),
        spearman_rho=float(sr),
        spearman_p=float(sp),
        direction="positive" if slope > 0 else ("negative" if slope < 0 else "zero"),
    )
    out["independent_check"] = dict(
        ok=indep_ok,
        method="numpy_cov_slope_and_r",
        n=n,
        slope_ref=slope_ref,
        pearson_r_ref=float(r_ref),
    )
    return out


def analyse(data, method):
    names, groups = list(data), list(data.values())
    out = dict(groups={k: describe(x) for k, x in data.items()})
    k = len(groups)
    if method == "describe":
        return out
    if k < 2 or min(map(len, groups)) < 2:
        return dict(out, blocked="Need at least two groups with n >= 2 each")
    if method == "paired":
        diff = groups[0]-groups[1]
        out["paired_difference"] = describe(diff)
        if not np.ptp(diff):
            return dict(out, blocked="Constant paired differences")
    else:
        if any(not np.ptp(x) for x in groups):
            return dict(out, blocked="Constant group: review variance and design")
        if any(np.ptp(np.abs(x-np.median(x))) for x in groups):
            w, p = st.levene(*groups, center="median")
            out["brown_forsythe"] = dict(F=w, p=p, df=[k-1, sum(map(len, groups))-k])
        else:
            out["brown_forsythe"] = dict(unavailable="No within-group variation of absolute deviations")
    rng = np.random.default_rng(1729)
    if k > 2:
        n = sum(map(len, groups))
        if method == "rank":
            h, p = st.kruskal(*groups)
            out["omnibus"] = dict(method="Kruskal-Wallis", H=h, df=k-1, p=p,
                                   eta2_H=(h-k+1)/(n-k))
        else:
            if method == "classic":
                f, p = st.f_oneway(*groups)
                out["omnibus"] = dict(method="ANOVA", F=f, df1=k-1, df2=n-k, p=p)
            else:
                out["omnibus"] = welch(groups)
            out["descriptive_eta2"] = resample(groups, eta, rng)
    pairs = [dict(first=names[i], second=names[j], **contrast(groups[i], groups[j], method, rng))
             for i, j in combinations(range(k), 2)]
    holms = adjust_holm([r["p"] for r in pairs])
    for row, hp in zip(pairs, holms):
        row["p_holm"] = hp
    out["contrasts"] = pairs
    if pairs:
        c0 = pairs[0]
        out["independent_check"] = independent_verify_contrast(data[c0["first"]], data[c0["second"]], method, c0)
    return out
