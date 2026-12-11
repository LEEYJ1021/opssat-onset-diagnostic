import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import argparse
from rev_win_common import *
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--value-col", default=None)
args = ap.parse_args()
ser = load_raw(args.value_col)

def robust_sigma(x): d = np.diff(x); return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) + 1e-12

def inject(x, tau, kind, g, rng):
    x = x.astype(float).copy(); post = x[tau:]
    if kind == "hf_const_var":          # 고주파 성분을 g배, 저주파 성분을 줄여 총분산 유지
        k = 9; lp = np.convolve(np.pad(post, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
        hp = post - lp; mu = lp.mean(); vt, vl, vh = post.var(), lp.var(), hp.var()
        if vl <= 0 or vh <= 0: return x
        a = np.sqrt(max(vt - g ** 2 * vh, 0.05 * vt) / vl); x[tau:] = mu + a * (lp - mu) + g * hp
    elif kind == "noise":               # 기존 방식에 가까운 잡음 추가(R0도 오름)
        x[tau:] = post + rng.normal(0, 2 * robust_sigma(x), len(post))
    return x

CONDS = [("control", None, 0), ("hf_const_var", "hf_const_var", 2), ("hf_const_var", "hf_const_var", 3),
         ("hf_const_var", "hf_const_var", 5), ("noise_sd2sigma", "noise", 0)]
rows = []
for seed in range(args.seeds):
    rng = np.random.default_rng(seed); items = []
    for ch in CHANNELS:
        keys = sorted(k for k, (x, a) in ser.items() if k[0] == ch and a == 0 and len(x) >= 30)
        if len(keys) > 300: keys = [keys[i] for i in rng.choice(len(keys), 300, replace=False)]
        items += keys
    n = len(items); inj = np.zeros(n, int); inj[rng.permutation(n)[: n // 2]] = 1
    taus = [int(round(rng.uniform(.4, .6) * len(ser[k][0]))) for k in items]
    for name, kind, g in CONDS:
        xs = [inject(ser[k][0], t, kind, g, rng) if (kind and inj[i]) else ser[k][0] for i, (k, t) in enumerate(zip(items, taus))]
        for W in (15, 30, None):
            X = np.array([window_stats(x, t, W) for x, t in zip(xs, taus)], float); y = inj
            r = dict(seed=seed, cond=f"{name}" + (f" x{g}" if g else ""), W="full" if W is None else W, n=n,
                     R0_inj=np.nanmedian(X[y == 1, 2]), R0_ctl=np.nanmedian(X[y == 0, 2]),
                     R1_inj=np.nanmedian(X[y == 1, 5]), R1_ctl=np.nanmedian(X[y == 0, 5]),
                     R2_inj=np.nanmedian(X[y == 1, 8]), R2_ctl=np.nanmedian(X[y == 0, 8]),
                     A_R0=auc_fast(y, np.nan_to_num(X[:, 2])), A_R1=auc_fast(y, np.nan_to_num(X[:, 5])), A_R2=auc_fast(y, np.nan_to_num(X[:, 8])))
            for mn in ("LR", "RF"): r[f"auc_{mn}"] = auc_fast(y, oof(X, y, mn, seed))
            rows.append(r)
    print(f"[rev14] seed {seed} 완료", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "rev14_inject_hf.csv", index=False); R["W"] = R["W"].astype(str)
cols = ["R0_inj", "R0_ctl", "R1_inj", "R1_ctl", "R2_inj", "R2_ctl", "A_R0", "A_R1", "A_R2", "auc_LR", "auc_RF"]
print("\n[주입 결과] 시드 중앙값. R0/R1/R2 = 로그 분산비(주입군/미주입군), A_* = 확률적 우위, auc = 9개 통계 교차검증 AUC")
print(R.groupby(["cond", "W"])[cols].median().round(3).to_string())
print("판독: hf_const_var에서 R0_inj가 R0_ctl과 비슷(A_R0≈0.5)하고 R1·R2만 크게 오르면 관측 서명을 모사한 것입니다. "
      "그때 auc가 높으면 파이프라인이 그 서명에 민감하다는 근거가 됩니다. 총분산 유지가 안 되면(R0 상승) 그 조건은 해석에서 제외하세요.")
