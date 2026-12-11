import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import argparse, time
from rev_seg_common import *
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--modes", default="quartile,decile,caliper,caliper_exact")
ap.add_argument("--models", default="LR,RF")
ap.add_argument("--cal", type=float, default=0.1)
args = ap.parse_args()
feats = load_feats()
CON = [("deriv-level", "deriv", "level"), ("deriv-cov", "deriv", "cov"), ("deriv-dist", "deriv", "dist")]

def boot(y, P, B, rng):
    n = len(y); idx = rng.integers(0, n, (B, n))
    A = {s: np.array([auc_fast(y[i], P[s][i]) for i in idx]) for s in ("deriv", "level", "cov", "dist")}
    out = {}
    for c, a, b in CON:
        v = A[a] - A[b]; v = v[np.isfinite(v)]
        out[c] = (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)
    return out

rows = []
for mode in args.modes.split(","):
    base = mode.replace("_exact", ""); exact = mode.endswith("_exact")
    for ch in CH6:
        d0 = feats[feats.channel == ch]
        for seed in range(args.seeds):
            t0 = time.time(); rng = np.random.default_rng(seed)
            m = match(d0, rng, base, exact, args.cal)
            if (m.anomaly == 1).sum() < 8: continue
            y = m.anomaly.to_numpy(int)
            for mn in args.models.split(","):
                P = {s: oof(m[cols].to_numpy(float), y, mn, seed) for s, cols in SETS.items()}
                A = {s: auc_fast(y, P[s]) for s in SETS}
                ci = boot(y, P, args.n_boot, np.random.default_rng(1000 + seed))
                r = dict(mode=mode, channel=ch, seed=seed, model=mn, n_pairs=int(y.sum()),
                         len_smd=float((np.log(m.loc[y == 1, "len"]).mean() - np.log(m.loc[y == 0, "len"]).mean())),
                         **{f"auc_{s}": A[s] for s in SETS})
                for c, a, b in CON: r[c] = A[a] - A[b]; r[c + "_lo"], r[c + "_hi"] = ci[c]
                rows.append(r)
        print(f"[{mode}] {ch} 완료 ({time.time()-t0:.0f}s/seed)", flush=True)

R = pd.DataFrame(rows); R.to_csv(OUT / "rev8_matching_sensitivity.csv", index=False)
g = R.groupby(["mode", "channel", "model"])
S = g.agg(n_pairs=("n_pairs", "median"), len_logdiff=("len_smd", "median"),
          auc_cov_med=("auc_cov", "median"), auc_cov_max=("auc_cov", "max"), auc_deriv=("auc_deriv", "median"),
          d_level=("deriv-level", "median"), d_level_lo=("deriv-level_lo", "median"),
          d_dist=("deriv-dist", "median"), d_dist_lo=("deriv-dist_lo", "median")).round(3)
S["frac_seeds_lo>0(level)"] = g.apply(lambda x: (x["deriv-level_lo"] > 0).mean()).round(2)
S["frac_seeds_lo>0(dist)"] = g.apply(lambda x: (x["deriv-dist_lo"] > 0).mean()).round(2)
S.to_csv(OUT / "rev8_matching_summary.csv")
print("\n[1] 요약 (시드 중앙값; cov=공변량만 AUC, d_level=derivative-level, d_dist=derivative-distributed)")
print(S.to_string())

q = S.reset_index(); q = q[(q["mode"] == "quartile") & q.channel.isin(CH6[:4] + [CH6[3]]) & ~q.channel.isin(["CADC0892", "CADC0894"])]
print("\n[2] 초록 수정용: 네 채널(872/873/874/888, quartile) derivative-distributed 증분")
print(q[["channel", "model", "d_dist", "d_dist_lo"]].to_string(index=False))
print("범위: %.3f ~ %.3f" % (q.d_dist.min(), q.d_dist.max()))
print("\n[3] CADC0892: 매칭 방식별 공변량 AUC와 derivative-level")
print(S.reset_index().query("channel=='CADC0892'")[["mode", "model", "n_pairs", "auc_cov_med", "auc_cov_max", "d_level", "d_level_lo"]].to_string(index=False))
