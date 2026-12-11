import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import argparse
from rev_win_common import *
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); args = ap.parse_args()
ser = load_raw(); ton, _, _ = load_onsets(False); rows = []
for ch in CHANNELS:
    A = [(c, g, int(t), len(ser[(c, g)][0])) for (c, g), t in ton.items()
         if c == ch and (c, g) in ser and ser[(c, g)][1] == 1 and t >= 5 and len(ser[(c, g)][0]) - t >= 5]
    rel = [t / n for _, _, t, n in A]
    allk = sorted(k for k, (x, a) in ser.items() if k[0] == ch and a == 0 and len(x) > 14)
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        keys = allk if len(allk) <= 300 else [allk[i] for i in rng.choice(len(allk), 300, replace=False)]
        N = []
        for k in keys:
            n = len(ser[k][0]); N.append((k[0], k[1], int(min(max(round(rng.choice(rel) * n), 10), n - 5)), n))
        S = A + N; y = np.r_[np.ones(len(A)), np.zeros(len(N))].astype(int)
        for W in (8, 15, 30, 50, None):
            X = np.array([window_stats(ser[(c, g)][0], t, W) for c, g, t, n in S], float)
            for mn in ("LR", "RF"):
                for st, ix in (("all", IDX["all"]), ("level", IDX["level"]), ("deriv", IDX["d1"] + IDX["d2"])):
                    rows.append(dict(channel=ch, seed=seed, W="full" if W is None else str(W), model=mn, set=st,
                                     n_pos=len(A), n_neg=len(N), auc=auc_fast(y, oof(X[:, ix], y, mn, seed))))
    print(f"[rev17] {ch} 완료", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "rev17_window_by_channel.csv", index=False)
for mn in ("LR", "RF"):
    t = R[(R.model == mn) & (R.set == "all")].pivot_table(index="channel", columns="W", values="auc", aggfunc="median")[["8", "15", "30", "50", "full"]].round(3)
    t["n_pos"] = R[R.model == mn].groupby("channel").n_pos.first()
    print(f"\n[채널별 / {mn} / all 통계] 시드 중앙값 AUC"); print(t.to_string())
    t = R[(R.model == mn) & (R.set == "level")].pivot_table(index="channel", columns="W", values="auc", aggfunc="median")[["8", "15", "30", "50", "full"]].round(3)
    print(f"[채널별 / {mn} / level만]"); print(t.to_string())
