import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
from rev_seg_common import *
from scipy.stats import ks_2samp
feats = load_feats(); bt, mt, st = [], [], []
for ch in CH6:
    d = feats[feats.channel == ch].reset_index(drop=True)
    d["_k"], edges = pd.qcut(d["len"], 4, duplicates="drop", labels=False, retbins=True)
    for k, s in d.groupby("_k"):
        npos, nneg = int((s.anomaly == 1).sum()), int((s.anomaly == 0).sum())
        bt.append(dict(channel=ch, bin=int(k), len_lo=s["len"].min(), len_hi=s["len"].max(), n_anom=npos, n_nom=nneg,
                       pairs=min(npos, nneg), anom_discarded=max(npos - nneg, 0), nom_discarded=max(nneg - npos, 0)))
    la, ln = np.log(d.loc[d.anomaly == 1, "len"]), np.log(d.loc[d.anomaly == 0, "len"])
    ps = np.sqrt((la.var() + ln.var()) / 2)
    row = dict(channel=ch, edges=np.round(edges, 1).tolist(), n_anom=len(la), n_nom=len(ln),
               len_med_anom_before=float(np.exp(la.median())), len_med_nom_before=float(np.exp(ln.median())),
               smd_before=float((la.mean() - ln.mean()) / ps), ks_p_before=float(ks_2samp(la, ln).pvalue))
    sm, kp, ma, mn_ = [], [], [], []
    for sd in range(10):
        m = match(d, np.random.default_rng(sd), "quartile"); a = np.log(m.loc[m.anomaly == 1, "len"]); b = np.log(m.loc[m.anomaly == 0, "len"])
        sm.append((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)); kp.append(ks_2samp(a, b).pvalue); ma.append(np.exp(a.median())); mn_.append(np.exp(b.median()))
    row.update(pairs=len(a), len_med_anom_after=float(np.mean(ma)), len_med_nom_after=float(np.mean(mn_)),
               smd_after_mean=float(np.mean(sm)), smd_after_absmax=float(np.max(np.abs(sm))), ks_p_after_min=float(np.min(kp)))
    mt.append(row)
    m0 = match(d, np.random.default_rng(0), "quartile")
    for lab, dd in (("before", d), ("after_seed0", m0)):
        c = dd.groupby(["anomaly", "sampling"]).size().unstack(fill_value=0); c.insert(0, "stage", lab); c.insert(0, "channel", ch)
        st.append(c.reset_index())
BT, MT, ST = pd.DataFrame(bt), pd.DataFrame(mt), pd.concat(st)
BT.to_csv(OUT / "rev13_bins.csv", index=False); MT.to_csv(OUT / "rev13_length_before_after.csv", index=False); ST.to_csv(OUT / "rev13_sampling.csv", index=False)
pd.set_option("display.width", 250)
print("[1] 채널·길이 사분위 bin별 이상/정상 수와 매칭 쌍 수 (anom_discarded = 짝을 못 찾아 버려진 이상 세그먼트)"); print(BT.round(1).to_string(index=False))
print("\n[2] 길이(로그) 매칭 전후: 중앙값, 표준화 평균차(SMD), KS P"); print(MT.drop(columns="edges").round(3).to_string(index=False))
print("\n[3] 샘플링 간격 분포(이상/정상 × 간격)"); print(ST.to_string(index=False))
print("\n[4] CADC0874 사유:"); print(BT[BT.channel == "CADC0874"].to_string(index=False))
print("판독: anom_discarded가 큰 bin이 69→40 손실의 원인입니다. 합계:", int(BT[BT.channel == "CADC0874"].anom_discarded.sum()))
