import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
from rev_win_common import *
ser = load_raw(); RH = [.1, .2, .3, .4, .5, .6, .7, .8, .9]; rng = np.random.default_rng(3)
rows = []
for (ch, sg), (x, a) in ser.items():
    if a != 0 or ch not in CHANNELS or len(x) < 30: continue
    n = len(x)
    for r in RH:
        s = window_stats(x, int(min(max(round(r * n), 10), n - 5)), None)
        rows.append(dict(channel=ch, segment=sg, rho=r, R0=s[2], R1=s[5], R2=s[8]))
D = pd.DataFrame(rows); D.to_csv(OUT / "rev16_position_raw.csv", index=False)
out = []
for ch, g in list(D.groupby("channel")) + [("POOLED", D)]:
    for stat in ("R0", "R1", "R2"):
        M = g.pivot_table(index=["channel", "segment"], columns="rho", values=stat).to_numpy()
        n = len(M); med = np.nanmedian(M, axis=0)
        bs = np.array([np.nanmedian(M[rng.integers(0, n, n)], axis=0) for _ in range(1000)])
        lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
        for i, r in enumerate(RH): out.append(dict(channel=ch, stat=stat, rho=r, n_seg=n, median=med[i], lo=lo[i], hi=hi[i]))
O = pd.DataFrame(out); O.to_csv(OUT / "rev16_position_dependence.csv", index=False)
O["txt"] = O["median"].round(2).astype(str) + " [" + O.lo.round(2).astype(str) + "," + O.hi.round(2).astype(str) + "]"
for stat in ("R1", "R2", "R0"):
    print(f"\n[{stat}] 정상 세그먼트, 상대 위치(rho)별 중앙값 [95% 세그먼트 군집 부트스트랩]")
    print(O[O.stat == stat].pivot(index="channel", columns="rho", values="txt").to_string())
print("\n판독: 중앙값이 rho에 따라 0에서 체계적으로 벗어나면 위치 의존이 있는 것이며, 위치 비보정 pseudo-onset 비교는 교란됩니다.")
