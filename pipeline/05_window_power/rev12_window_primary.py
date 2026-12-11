import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import argparse
from rev_win_common import *
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--n-boot", type=int, default=300)
ap.add_argument("--value-col", default=None)
args = ap.parse_args()
ser = load_raw(args.value_col); ton, _, _ = load_onsets(False)
A, relpos, bad = [], {c: [] for c in CHANNELS}, 0
for (ch, sg), tau in ton.items():
    if ch not in CHANNELS or (ch, int(sg)) not in ser: continue
    x, a = ser[(ch, int(sg))]; n = len(x); tau = int(tau)
    if a != 1: continue
    if tau < 5 or n - tau < 5: bad += 1; continue
    A.append((ch, int(sg), tau, n)); relpos[ch].append(tau / n)
print(f"[rev12] 주 추정기 온셋을 가진 이상 세그먼트: {len(A)} (피벗 양쪽 5틱 미만 제외 {bad})",
      {c: len(v) for c, v in relpos.items()}, flush=True)
WS = [8, 10, 15, 20, 30, 50, None]; rows = []
for seed in range(args.seeds):
    rng = np.random.default_rng(seed); N = []
    for ch in CHANNELS:
        keys = sorted(k for k, (x, a) in ser.items() if k[0] == ch and a == 0 and len(x) > 14)
        if len(keys) > 300: keys = [keys[i] for i in rng.choice(len(keys), 300, replace=False)]
        for k in keys:
            n = len(ser[k][0]); rho = rng.choice(relpos[ch]); N.append((k[0], k[1], int(min(max(round(rho * n), 10), n - 5)), n))
    S = A + N; y_all = np.r_[np.ones(len(A)), np.zeros(len(N))].astype(int)
    tau_a = np.array([s[2] for s in S]); n_a = np.array([s[3] for s in S])
    for W in WS:
        X_all = np.array([window_stats(ser[(c, g)][0], t, W) for c, g, t, n in S], float)
        for mode in ("clip", "strict"):
            keep = np.ones(len(S), bool) if (mode == "clip" or W is None) else ((tau_a >= W) & (n_a - tau_a >= W))
            y = y_all[keep]
            if y.sum() < 10 or (1 - y).sum() < 10: continue
            X = X_all[keep]; grp = np.arange(len(y))
            for mn in ("LR", "RF"):
                for st, ix in IDX.items():
                    p = oof(X[:, ix], y, mn, seed, groups=grp); lo, hi = boot_ci(y, p, args.n_boot, np.random.default_rng(seed))
                    rows.append(dict(seed=seed, mode=mode, W="full" if W is None else W, model=mn, set=st,
                                     n_pos=int(y.sum()), n_neg=int((1 - y).sum()), auc=auc_fast(y, p), lo=lo, hi=hi))
    print(f"[rev12] seed {seed} 완료", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "rev12_window_primary.csv", index=False)
R["W"] = R["W"].astype(str)
order = [str(w) for w in WS[:-1]] + ["full"]
for (mode, mn), g in R.groupby(["mode", "model"]):
    t = g.pivot_table(index="W", columns="set", values="auc", aggfunc="median").reindex(order).round(3)
    t["n_pos"] = g.groupby("W").n_pos.median().reindex(order); t["n_neg"] = g.groupby("W").n_neg.median().reindex(order)
    t["all_lo"] = g[g.set == "all"].groupby("W").lo.median().reindex(order).round(3)
    t["all_hi"] = g[g.set == "all"].groupby("W").hi.median().reindex(order).round(3)
    print(f"\n[{mode} / {mn}] 시드 중앙값 AUC (clip=표본 고정, 윈도는 세그먼트 경계에서 절단 / strict=윈도가 온전히 들어가는 세그먼트만)")
    print(t.to_string())
print("\n판독: clip에서도 짧은 윈도(±8~50) 대비 full의 격차가 유지되면 '표본 구성 차이' 설명은 배제됩니다. "
      "주 추정기에서도 격차가 유지되면 'PELT/CUSUM의 위치 오차 때문'이라는 설명도 약해집니다.")
