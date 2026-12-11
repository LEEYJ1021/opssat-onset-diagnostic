from rev_seg_common import *
from rev_common import load_onsets, CHANNELS

STATS = [f"{r}_{s}" for r in ("lv", "d1", "d2") for s in ("dpool", "dpre", "R")]
IDX = {"level": [0, 1, 2], "d1": [3, 4, 5], "d2": [6, 7, 8], "all": list(range(9))}

def load_raw(value_col=None):
    s = pd.read_csv(BASE / "segments.csv")
    if value_col is None:
        for c in ("value", "values", "val", "x"):
            if c in s.columns: value_col = c; break
        else:
            skip = {"channel", "segment", "timestamp", "anomaly", "train", "sampling", "label"}
            value_col = [c for c in s.columns if c not in skip and pd.api.types.is_numeric_dtype(s[c])][0]
    print(f"[load_raw] columns={list(s.columns)} -> value column = '{value_col}'", flush=True)
    ser = {}
    for (ch, sg), g in s.groupby(["channel", "segment"]):
        if "timestamp" in g.columns: g = g.sort_values("timestamp")
        ser[(ch, int(sg))] = (g[value_col].to_numpy(float), int(g["anomaly"].iloc[0]))
    return ser

def window_stats(x, tau, W):
    """W=None: 피벗 양쪽 잔여 전체. 반환: 9개 통계(level,d1,d2 각각 [pooled |d|, pre-scaled |d|, log var ratio])."""
    n = len(x)
    lo = 0 if W is None else max(0, tau - W); hi = n if W is None else min(n, tau + W)
    pre, post = x[lo:tau], x[tau:hi]
    if len(pre) < 5 or len(post) < 5: return [np.nan] * 9
    out = []
    for k in (0, 1, 2):
        a = np.diff(pre, k) if k else pre; b = np.diff(post, k) if k else post
        if len(a) < 3 or len(b) < 3: out += [np.nan] * 3; continue
        va, vb = a.var(ddof=1), b.var(ddof=1); md = abs(b.mean() - a.mean())
        out.append(md / np.sqrt((va + vb) / 2) if va + vb > 0 else np.nan)
        out.append(md / np.sqrt(va) if va > 0 else np.nan)
        out.append(np.log(vb / va) if va > 0 and vb > 0 else np.nan)
    return out

def boot_ci(y, p, B, rng):
    n = len(y); v = np.array([auc_fast(y[i], p[i]) for i in rng.integers(0, n, (B, n))])
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)
