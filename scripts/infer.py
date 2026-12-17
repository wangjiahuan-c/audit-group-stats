"""Two-sided inference for a continuous endpoint. Each vector is one group."""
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
                p=2*st.t.sf(abs(t), df), ci95=[diff-h, diff+h], **effect)


def verify(x, y, method, row):
    if method == "rank":
        u = st.rankdata(np.r_[x, y])[:len(x)].sum()-len(x)*(len(x)+1)/2
        actual = [row["U"], row["cliffs_delta"]["value"]]
        ref = [u, 2*u/(len(x)*len(y))-1]
    else:
        t = st.ttest_rel(x, y) if method == "paired" else st.ttest_ind(x, y, equal_var=method == "classic")
        diff = (x-y).mean() if method == "paired" else x.mean()-y.mean()
        actual = [row["mean_difference"], row["t"], row["df"], row["p"], *row["ci95"]]
        ref = [diff, t.statistic, t.df, t.pvalue, *t.confidence_interval()]
    return np.allclose(actual, ref, rtol=1e-9, atol=1e-12)


def analyse_continuous(x, y, describe_only):
    n = len(x)
    out = dict(n=n, x=describe(x), y=describe(y))
    if describe_only:
        return out
    if n < 3 or not np.ptp(x) or not np.ptp(y):
        return dict(out, blocked="Need n >= 3 and variation in both variables")
    fit = st.linregress(x, y)
    h = st.t.ppf(.975, n-2)*fit.stderr
    r = st.pearsonr(x, y)
    rho, p = st.spearmanr(x, y)
    out["continuous"] = dict(method="OLS + Pearson/Spearman", n=n, df=n-2,
        slope=fit.slope, intercept=fit.intercept, slope_se=fit.stderr, slope_p=fit.pvalue,
        slope_ci95=[fit.slope-h, fit.slope+h], r2=r.statistic**2,
        pearson_r=r.statistic, pearson_p=r.pvalue,
        pearson_ci95=list(r.confidence_interval()) if n >= 4 and abs(r.statistic) < 1 else None,
        spearman_rho=rho, spearman_p=p)
    a, b = x-x.mean(), y-y.mean()
    ref = [a@b/(a@a), a@b/np.sqrt((a@a)*(b@b)), np.corrcoef(st.rankdata(x), st.rankdata(y))[0, 1]]
    out["independent_check"] = dict(method="centered slope, Pearson and rank correlation",
        ok=np.allclose([fit.slope, r.statistic, rho], ref, rtol=1e-9, atol=1e-12))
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
    prev = 0.
    for i, row in enumerate(sorted(pairs, key=lambda r: r["p"])):
        prev = max(prev, min(1., (len(pairs)-i)*row["p"]))
        row["p_holm"] = prev
    out["contrasts"] = pairs
    checks = [verify(data[r["first"]], data[r["second"]], method, r) for r in pairs]
    out["independent_check"] = dict(method="rank sums" if method == "rank" else "SciPy t tests",
                                    comparisons=len(checks), ok=all(checks))
    return out
