import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import faulthandler, sys, traceback
faulthandler.enable()
from rev_win_common import *
ser = load_raw(); ton, _, _ = load_onsets(False); rows = []
print("[rev17b] 온셋 수:", len(ton), flush=True)
for ch in CHANNELS:
    try:
        A = [(c, g, int(t), len(ser[(c, g)][0])) for (c, g), t in ton.items()
             if c == ch and (c, g) in ser and ser[(c, g)][1] == 1 and t >= 5 and len(ser[(c, g)][0]) - t >= 5]
        rel = [t / n for _, _, t, n in A]
        allk = sorted(k for k, (x, a) in ser.items() if k[0] == ch and a == 0 and len(x) > 14)
        print(f"[rev17b] {ch}: 이상 {len(A)}, 정상 후보 {len(allk)}", flush=True)
        if len(A) < 8 or len(allk) < 8: print("  표본 부족, 건너뜀", flush=True); continue
        for seed in range(3):
            rng = np.random.default_rng(seed)
            keys = allk if len(allk) <= 300 else [allk[i] for i in rng.choice(len(allk), 300, replace=False)]
            N = [(k[0], k[1], int(min(max(round(rng.choice(rel) * len(ser[k][0])), 10), len(ser[k][0]) - 5)), len(ser[k][0])) for k in keys]
            S = A + N; y = np.r_[np.ones(len(A)), np.zeros(len(N))].astype(int)
            for W in (8, 15, 30, 50, None):
                X = np.array([window_stats(ser[(c, g)][0], t, W) for c, g, t, n in S], float)
                for mn in ("LR", "RF"):
                    for st, ix in (("all", IDX["all"]), ("level", IDX["level"])):
                        rows.append(dict(channel=ch, seed=seed, W="full" if W is None else str(W), model=mn, set=st,
                                         n_pos=len(A), n_neg=len(N), auc=auc_fast(y, oof(X[:, ix], y, mn, seed))))
        pd.DataFrame(rows).to_csv(OUT / "rev17_window_by_channel.csv", index=False)
        print(f"[rev17b] {ch} 완료", flush=True)
    except Exception:
        traceback.print_exc(); sys.stdout.flush()
R = pd.DataFrame(rows)
if len(R):
    for mn in ("LR", "RF"):
        for st in ("all", "level"):
            t = R[(R.model == mn) & (R.set == st)].pivot_table(index="channel", columns="W", values="auc", aggfunc="median")
            t = t[[c for c in ["8", "15", "30", "50", "full"] if c in t.columns]].round(3)
            t["n_pos"] = R[R.model == mn].groupby("channel").n_pos.first()
            print(f"\n[채널별 / {mn} / {st}] 시드 중앙값 AUC"); print(t.to_string())
print("[rev17b] END")
