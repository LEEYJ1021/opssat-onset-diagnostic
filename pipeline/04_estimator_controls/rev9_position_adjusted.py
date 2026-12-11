import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import argparse
from rev_common import *
ap = argparse.ArgumentParser(); ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--estimators", default="KF_BOCPD,PELT3,PELT5,CUSUM")
args = ap.parse_args()
store = load_store(); cache = pd.read_csv(OUT / "rev4_onsets.csv")
t_on, _, _ = load_onsets(False); p_on, _, _ = load_onsets(True)
BINS = [0, .3, .45, .6, .75, 1.0001]

def get(est):
    if est == "KF_BOCPD": return t_on, p_on
    f = lambda a: {(c, int(s)): int(o) for c, s, o in
                   cache[(cache.estimator == est) & (cache.anomaly == a)].dropna(subset=["onset"])[["channel", "segment", "onset"]].itertuples(index=False)}
    return f(1), f(0)

def strat_A(t, p, col):
    tb = pd.cut(t.ratio, BINS, labels=False, right=False); pb = pd.cut(p.ratio, BINS, labels=False, right=False)
    num = den = used = 0
    for b in range(len(BINS) - 1):
        a = t[col][tb == b].dropna().to_numpy(); c = p[col][pb == b].dropna().to_numpy()
        if len(a) >= 3 and len(c) >= 3:
            w = len(a) * len(c); num += w * auc_A(a, c); den += w; used += len(a)
    return (num / den if den else np.nan), used

def reg_beta(t, p, col):
    d = pd.concat([t.assign(g=1), p.assign(g=0)]).dropna(subset=[col, "ratio"])
    if len(d) < 10: return np.nan
    X = np.c_[np.ones(len(d)), d.g, d.ratio, d.ratio ** 2]
    return float(np.linalg.lstsq(X, d[col].to_numpy(float), rcond=None)[0][1])

rows = []; rng = np.random.default_rng(7)
for est in args.estimators.split(","):
    ton, pon = get(est)
    for ch in CHANNELS:
        T = onset_table(store, ton, 1, channel=ch); P = onset_table(store, pon, 0, channel=ch)
        if len(T) < 5 or len(P) < 5: continue
        for col in ["d1_lv", "d2_lv", "level_lv"]:
            A0 = auc_A(T[col], P[col]); As, used = strat_A(T, P, col); b0 = reg_beta(T, P, col)
            bs_A, bs_b = [], []
            for _ in range(args.n_boot):
                t = T.iloc[rng.integers(0, len(T), len(T))]; p = P.iloc[rng.integers(0, len(P), len(P))]
                bs_A.append(strat_A(t, p, col)[0]); bs_b.append(reg_beta(t, p, col))
            q = lambda v: np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).any() else (np.nan, np.nan)
            la, ha = q(np.array(bs_A)); lb, hb = q(np.array(bs_b))
            rows.append(dict(estimator=est, channel=ch, stat=col, n_true=len(T), n_pseudo=len(P),
                             A_crude=A0, A_pos_strat=As, A_lo=la, A_hi=ha, true_used_frac=used / len(T),
                             beta_group=b0, beta_lo=lb, beta_hi=hb))
R = pd.DataFrame(rows); R.to_csv(OUT / "rev9_position_adjusted.csv", index=False)
print(R.round(3).to_string(index=False))
print("\n판독: A_pos_strat의 CI가 0.5를 포함하고 beta_group CI가 0을 포함하면 '위치 보정 후에도 true/pseudo 구분 없음'. "
      "true_used_frac이 낮으면(예: <0.6) 위치 겹침이 부족해 판단 보류.")
