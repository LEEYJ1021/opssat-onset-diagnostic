import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import argparse
from rev_seg_common import *
ap = argparse.ArgumentParser(); ap.add_argument("--match-seeds", type=int, default=30)
args = ap.parse_args()
feats = load_feats()
MS = {"cov": (0.47, 0.59), "LR": (0.954, 0.980), "RF": (0.973, 0.993)}   # 원고 보고 범위(네 채널)

def mdl(name, seed, trees=300):
    pre = [SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=30, output_distribution="normal", random_state=seed)]
    clf = (LogisticRegression(class_weight="balanced", max_iter=3000) if name == "LR" else
           RandomForestClassifier(n_estimators=trees, max_depth=6, class_weight="balanced", random_state=seed, n_jobs=-1))
    return make_pipeline(*pre, clf)

def cv_auc(X, y, name, seed, repeats=3, pre_imputed=False):
    a = []
    for r in range(repeats):
        m = mdl(name, seed + r)
        p = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed + r), method="predict_proba")[:, 1]
        a.append(auc_fast(y, p))
    return float(np.mean(a))

def match_anom_edges(d, rng):   # 변형: 사분위 경계를 이상 세그먼트 길이로만 계산
    e = np.quantile(d.loc[d.anomaly == 1, "len"], [.25, .5, .75])
    d = d.assign(_k=np.digitize(d["len"], e)); keep = []
    for _, s in d.groupby("_k"):
        pos = s.index[s.anomaly == 1].to_numpy(); neg = s.index[s.anomaly == 0].to_numpy(); k = min(len(pos), len(neg))
        if k: keep += list(rng.choice(pos, k, replace=False)) + list(rng.choice(neg, k, replace=False))
    return d.loc[keep].reset_index(drop=True)

rows = []
for ch in CH6:
    d0 = feats[feats.channel == ch].reset_index(drop=True)
    for variant in ("pooled_edges", "anom_edges", "pooled_edges+wholechannel_impute"):
        for ms in range(args.match_seeds):
            rng = np.random.default_rng(ms if ms != 29 else 42)
            m = match_anom_edges(d0, rng) if variant == "anom_edges" else match(d0, rng, "quartile")
            if (m.anomaly == 1).sum() < 8: continue
            y = m.anomaly.to_numpy(int)
            Xc, Xd = m[SETS["cov"]].to_numpy(float), m[SETS["deriv"]].to_numpy(float)
            if variant.endswith("wholechannel_impute"):      # 대치를 채널 전체 중앙값으로(누설 형태의 변형)
                med = d0[SETS["cov"] + SETS["deriv"]].median()
                Xc = m[SETS["cov"]].fillna(med[SETS["cov"]]).to_numpy(float); Xd = m[SETS["deriv"]].fillna(med[SETS["deriv"]]).to_numpy(float)
            for mn in ("LR", "RF"):
                rows.append(dict(channel=ch, variant=variant, match_seed=ms, model=mn, n_pairs=int(y.sum()),
                                 auc_cov=cv_auc(Xc, y, mn, ms), auc_deriv=cv_auc(Xd, y, mn, ms)))
    print(f"[rev11] {ch} 완료", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUT / "rev11_repro.csv", index=False)
g = R.groupby(["variant", "channel", "model"]).agg(n_pairs=("n_pairs", "median"),
    cov_min=("auc_cov", "min"), cov_med=("auc_cov", "median"), cov_max=("auc_cov", "max"),
    frac_cov_le_059=("auc_cov", lambda x: (x <= 0.59).mean()),
    deriv_min=("auc_deriv", "min"), deriv_med=("auc_deriv", "median"), deriv_max=("auc_deriv", "max")).round(3)
print("\n[1] 변형별·채널별 AUC 분포 (매칭 시드 %d회; 시드 42 포함)" % args.match_seeds); print(g.to_string())
four = ["CADC0872", "CADC0873", "CADC0874", "CADC0888"]
q = R[(R.variant == "pooled_edges") & R.channel.isin(four)]
print("\n[2] 원고 범위 대조(pooled_edges, 네 채널)")
print("공변량 AUC 중앙값 범위: %.3f ~ %.3f (원고 0.47~0.59)" % (q.groupby(['channel','model']).auc_cov.median().min(), q.groupby(['channel','model']).auc_cov.median().max()))
for mn in ("LR", "RF"):
    s = q[q.model == mn].groupby("channel").auc_deriv.median()
    print(f"derivative {mn} 중앙값 범위: {s.min():.3f} ~ {s.max():.3f} (원고 {MS[mn][0]}~{MS[mn][1]})")
print("판독: frac_cov_le_059가 낮지 않은 시드 구간에 원고 값이 들어오면 '매칭 표본 추출의 차이'로 설명됩니다. "
      "어떤 변형·시드에서도 원고 범위에 못 미치면 특징 정의나 모델 설정이 다르다는 뜻이므로 원본 코드를 확인해야 합니다.")
