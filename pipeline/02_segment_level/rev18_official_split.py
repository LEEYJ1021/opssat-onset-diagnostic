import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
from rev_seg_common import *
seg = pd.read_csv(BASE / "segments.csv", usecols=["channel", "segment", "train"]).drop_duplicates(["channel", "segment"])
f = load_feats().drop(columns=[c for c in ["train"] if c in load_feats().columns]).merge(seg, on=["channel", "segment"], how="left")
rng = np.random.default_rng(5); rows = []
for ch in CH6:
    d = f[f.channel == ch]; tr, te = d[d.train == 1], d[d.train == 0]
    ytr, yte = tr.anomaly.to_numpy(int), te.anomaly.to_numpy(int)
    info = dict(channel=ch, tr_pos=int(ytr.sum()), tr_neg=int((1 - ytr).sum()), te_pos=int(yte.sum()), te_neg=int((1 - yte).sum()))
    if min(info["te_pos"], info["te_neg"], info["tr_pos"], info["tr_neg"]) < 3: rows.append(dict(**info, note="분할 불가")); continue
    for mn in ("LR", "RF"):
        P = {}
        for s in ("cov", "level", "dist", "deriv"):
            P[s] = np.mean([make_model(mn, sd).fit(tr[SETS[s]].to_numpy(float), ytr).predict_proba(te[SETS[s]].to_numpy(float))[:, 1] for sd in range(3)], axis=0)
        bs = {s: [] for s in P}
        for _ in range(1000):
            i = rng.integers(0, len(yte), len(yte))
            for s in P: bs[s].append(auc_fast(yte[i], P[s][i]))
        r = dict(**info, model=mn)
        for s in P:
            v = np.array(bs[s]); v = v[np.isfinite(v)]
            r[s] = round(auc_fast(yte, P[s]), 3); r[s + "_ci"] = "[%.2f,%.2f]" % tuple(np.percentile(v, [2.5, 97.5])) if len(v) else "NA"
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "rev18_official_split.csv", index=False)
print("[공식 train/test 분할, 비매칭, 테스트 AUC (모델 시드 3회 평균 예측)]"); print(R.to_string(index=False))
print("주의: 비매칭이므로 cov 열이 높으면 길이 교란이 남아 있다는 뜻입니다. 매칭 결과와 구분해 보고하세요.")
