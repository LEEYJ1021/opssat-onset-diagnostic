import warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from rev_common import BASE, OUT
warnings.filterwarnings("ignore")

CH6 = ["CADC0872", "CADC0873", "CADC0874", "CADC0888", "CADC0892", "CADC0894"]
COV = ["len", "sampling", "duration"]
LEVEL = ["mean", "skew", "kurtosis", "half_shift", "abs_slope"]
DISP = ["var", "range", "iqr"]
DIST = ["diff_var", "diff2_var", "diff_peaks", "diff2_peaks"]       # 벤치마크 제공 파생 특징
DERIV = DIST + ["rough1", "rough2"]
SETS = {"cov": COV, "level": LEVEL, "disp": DISP, "dist": DIST, "deriv": DERIV,
        "all": COV + LEVEL + DISP + DERIV}

def load_feats():
    d = pd.read_csv(BASE / "paper2_outputs" / "p2_segment_features.csv")
    return d[d.channel.isin(CH6)].reset_index(drop=True)

def auc_fast(y, s):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 < 2 or n0 < 2: return np.nan
    r = rankdata(s); return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def match(d, rng, mode, exact=False, cal=0.1):
    """mode: quartile | decile | caliper(log-길이 차 <= cal, 1:1 비복원). exact=True면 sampling 간격 일치 요구."""
    d = d.reset_index(drop=True); keep = []
    if mode in ("quartile", "decile"):
        q = 4 if mode == "quartile" else 10
        d = d.assign(_k=pd.qcut(d["len"], q=q, duplicates="drop", labels=False))
        for _, sub in d.groupby(["_k", "sampling"] if exact else ["_k"]):
            pos = sub.index[sub.anomaly == 1].to_numpy(); neg = sub.index[sub.anomaly == 0].to_numpy()
            k = min(len(pos), len(neg))
            if k: keep += list(rng.choice(pos, k, replace=False)) + list(rng.choice(neg, k, replace=False))
    else:
        ll = np.log(d["len"].to_numpy(float)); sp = d["sampling"].to_numpy()
        pos = d.index[d.anomaly == 1].to_numpy(); neg = d.index[d.anomaly == 0].to_numpy()
        used = np.zeros(len(d), bool)
        for i in rng.permutation(pos):
            ok = (~used[neg]) & (np.abs(ll[neg] - ll[i]) <= cal)
            if exact: ok &= sp[neg] == sp[i]
            c = neg[ok]
            if len(c):
                j = c[np.argmin(np.abs(ll[c] - ll[i]))]; used[j] = True; keep += [i, j]
    return d.loc[keep].reset_index(drop=True)

def make_model(name, seed):
    # 대체/변환은 파이프라인 안(= 학습 fold에서만 적합)
    pre = [SimpleImputer(strategy="median"),
           QuantileTransformer(n_quantiles=30, output_distribution="normal", random_state=seed)]
    clf = (LogisticRegression(class_weight="balanced", max_iter=3000) if name == "LR" else
           RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced",
                                  random_state=seed, n_jobs=-1))
    return make_pipeline(*pre, clf)

def oof(X, y, name, seed, groups=None):
    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed); g = None
    else:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed); g = groups
    return cross_val_predict(make_model(name, seed), X, y, cv=cv, groups=g, method="predict_proba")[:, 1]
