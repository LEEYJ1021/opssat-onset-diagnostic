import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import argparse
from rev_seg_common import *
ap = argparse.ArgumentParser()
ap.add_argument("--gap", type=float, default=600.0)   # 초: 이 간격 이내의 세그먼트는 같은 군집
ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()
seg = pd.read_csv(BASE / "segments.csv", usecols=["channel", "segment", "timestamp", "anomaly"], parse_dates=["timestamp"])
g = (seg.groupby(["channel", "segment"]).agg(start=("timestamp", "min"), end=("timestamp", "max"),
     anomaly=("anomaly", "first")).reset_index().sort_values(["channel", "start"]))
out = []
for ch, s in g.groupby("channel"):
    s = s.copy()
    s["gap_prev"] = (s.start - s.end.shift()).dt.total_seconds().clip(lower=0)
    s["gap_next"] = (s.start.shift(-1) - s.end).dt.total_seconds().clip(lower=0)
    s["nearest"] = s[["gap_prev", "gap_next"]].min(axis=1)
    s["cluster"] = ((s.gap_prev > args.gap) | s.gap_prev.isna()).cumsum()
    out.append(s)
G = pd.concat(out)
G.to_csv(OUT / "rev10_segment_times.csv", index=False)
print(f"[1] 최근접 이웃 세그먼트까지의 간격(초), 군집 기준 gap={args.gap:.0f}s")
t = G[G.channel.isin(CH6)].groupby(["channel", "anomaly"]).agg(
    n=("nearest", "size"), median_gap=("nearest", "median"),
    frac_within_gap=("nearest", lambda x: (x <= args.gap).mean())).round(3)
print(t.to_string())
cl = G[G.channel.isin(CH6)].groupby(["channel", "cluster"]).agg(n=("segment", "size"), n_anom=("anomaly", "sum")).reset_index()
print("\n[2] 채널별 군집 수 / 이상 세그먼트가 2개 이상 든 군집 수 / 이상·정상이 섞인 군집 수")
print(cl.groupby("channel").apply(lambda x: pd.Series(dict(
    n_clusters=len(x), multi_anomaly=int((x.n_anom >= 2).sum()),
    mixed=int(((x.n_anom >= 1) & (x.n_anom < x.n)).sum())))).to_string())

feats = load_feats().merge(G[["channel", "segment", "cluster"]], on=["channel", "segment"], how="left")
rows = []
for ch in CH6:
    d0 = feats[feats.channel == ch]
    for seed in range(args.seeds):
        m = match(d0, np.random.default_rng(seed), "quartile")
        y = m.anomaly.to_numpy(int)
        for mn in ("LR", "RF"):
            for s in ("cov", "level", "deriv"):
                X = m[SETS[s]].to_numpy(float)
                a0 = auc_fast(y, oof(X, y, mn, seed))
                try: a1 = auc_fast(y, oof(X, y, mn, seed, groups=m.cluster.to_numpy()))
                except Exception: a1 = np.nan
                rows.append(dict(channel=ch, seed=seed, model=mn, set=s, auc_random_cv=a0, auc_cluster_cv=a1))
R = pd.DataFrame(rows); R.to_csv(OUT / "rev10_cluster_cv.csv", index=False)
print("\n[3] 길이 매칭(quartile) 후 AUC: 일반 CV vs 시간 군집 CV (시드 중앙값)")
print(R.groupby(["channel", "model", "set"])[["auc_random_cv", "auc_cluster_cv"]].median().round(3).to_string())
