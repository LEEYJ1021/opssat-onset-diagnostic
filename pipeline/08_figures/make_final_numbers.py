import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import os, glob, io
import numpy as np, pandas as pd
from rev_common import OUT
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
buf = io.StringIO()
def P(*a):
    print(*a); print(*a, file=buf)
def rd(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else None
FOUR = ["CADC0872", "CADC0873", "CADC0874", "CADC0888"]

# 1. Fig.2 원본 코드 수치 (부트스트랩 2000 재실행본 우선)
src = "rev8b_segment_level_boot2000.csv" if (OUT / "rev8b_segment_level_boot2000.csv").exists() else "rev8b_segment_level_ORIG.csv"
r = rd(src); P(f"## 1. 원본 코드(rev8b) 길이 매칭 결과  (출처: {src})")
if r is not None:
    a = r[(r.kind == "auc") & (r.stratum == "len_matched") & r.name.isin(["cov_only", "level", "provided4", "deriv"])]
    P(a.pivot_table(index=["channel", "model"], columns="name", values="value")[["cov_only", "level", "provided4", "deriv"]].round(3).join(
        a.groupby(["channel", "model"])[["n_pos", "n_neg"]].first()).to_string())
    d = r[(r.kind == "delta") & (r.stratum == "len_matched") & (r.name == "deriv-provided4")]
    d = d[d.channel.isin(FOUR)].copy(); d["excl0"] = d.lo > 0
    P("\n[deriv - provided4, 네 채널]"); P(d[["channel", "model", "value", "lo", "hi", "excl0"]].round(3).to_string(index=False))
    P(f"범위 {d.value.min():.3f}~{d.value.max():.3f}; 구간이 0을 제외한 쌍 {int(d.excl0.sum())}/{len(d)}")
    d2 = r[(r.kind == "delta") & (r.stratum == "len_matched") & (r.name == "deriv-level") & r.channel.isin(FOUR)]
    P(f"deriv - level 네 채널 범위 {d2.value.min():.3f}~{d2.value.max():.3f}; 하한 최소 {d2.lo.min():.3f}")
    d3 = r[(r.kind == "delta") & (r.stratum == "len_matched") & (r.name == "deriv-provided4") & (r.channel == "CADC0892")]
    P("\n[CADC0892 deriv-provided4 (H1 하한 0.002 문제)]"); P(d3[["model", "value", "lo", "hi"]].round(4).to_string(index=False))
    d4 = r[(r.kind == "delta") & (r.stratum == "len_matched") & (r.name == "deriv-level")]
    h1 = d4.assign(ok=d4.lo > 0).groupby("model").ok.sum()
    P("\n[H1: deriv-level 하한>0 인 채널 수 (6채널 중, 기준 5)]"); P(h1.to_string())

# 2. 길이 매칭 표
for f, t in (("rev13_bins.csv", "## 2a. bin별 쌍 수"), ("rev13_length_before_after.csv", "## 2b. 길이 매칭 전후")):
    x = rd(f)
    if x is not None:
        P("\n" + t); P((x.drop(columns=["edges"], errors="ignore")).round(3).to_string(index=False))

# 3. 군집 CV (gap 300/3600; 600은 로그 참조)
P("\n## 3. 시간 군집 CV: derivative AUC 일반→군집 (시드 중앙값)")
for g in (300, 3600):
    x = rd(f"rev10_cluster_cv_gap{g}.csv")
    if x is None: continue
    t = x[x.set == "deriv"].groupby(["channel", "model"])[["auc_random_cv", "auc_cluster_cv"]].median()
    t["drop"] = t.auc_random_cv - t.auc_cluster_cv
    P(f"\n[gap={g}s]"); P(t.round(3).to_string())

# 4. caliper 민감도 (CADC0892)
P("\n## 4. CADC0892 caliper 민감도")
for c in ("0.2", "0.3", "0.5"):
    x = rd(f"rev8_summary_cal{c}.csv")
    if x is not None:
        P(f"\n[caliper {c}]"); P(x[x.channel == "CADC0892"][["model", "n_pairs", "auc_cov_med", "d_level", "d_level_lo"]].to_string(index=False))

# 5. 위치 보정 pseudo-onset
x = rd("rev9_position_adjusted.csv")
if x is not None:
    P("\n## 5. 위치 보정 pseudo-onset (d1_lv, d2_lv)")
    P(x[x.stat.isin(["d1_lv", "d2_lv"]) & x.channel.isin(["CADC0888", "CADC0894"])][
        ["estimator", "channel", "stat", "n_true", "n_pseudo", "A_crude", "A_pos_strat", "A_lo", "A_hi", "true_used_frac", "beta_group", "beta_lo", "beta_hi"]].round(3).to_string(index=False))

# 6. 정상 세그먼트 위치 의존성
x = rd("rev16_position_dependence.csv")
if x is not None:
    P("\n## 6. 정상 세그먼트 위치 의존성 (POOLED)")
    P(x[x.channel == "POOLED"].pivot(index="stat", columns="rho", values="median").round(2).to_string())

# 7. 주 추정기 윈도 스캔
x = rd("rev12_window_primary.csv")
if x is not None:
    x["W"] = x["W"].astype(str); order = ["8", "10", "15", "20", "30", "50", "full"]
    P("\n## 7. 주 추정기 윈도 스캔 (시드 중앙값, set=all)")
    P(x[x.set == "all"].pivot_table(index=["mode", "model"], columns="W", values="auc", aggfunc="median")[order].round(3).to_string())
    P("\n[level만]"); P(x[x.set == "level"].pivot_table(index=["mode", "model"], columns="W", values="auc", aggfunc="median")[order].round(3).to_string())
x = rd("rev17_window_by_channel.csv")
if x is not None:
    P("\n## 7b. 채널별 윈도 스캔 (set=all)")
    P(x[x.set == "all"].pivot_table(index=["channel", "model"], columns="W", values="auc", aggfunc="median").round(3).to_string())

# 8. 주입
x = rd("rev14_inject_hf.csv")
if x is not None:
    x["W"] = x["W"].astype(str)
    P("\n## 8. 고주파 주입 (시드 중앙값)")
    P(x.groupby(["cond", "W"])[["R0_inj", "R0_ctl", "R1_inj", "R2_inj", "A_R0", "A_R1", "A_R2", "auc_LR", "auc_RF"]].median().round(3).to_string())

# 9. 공식 분할
x = rd("rev18_official_split.csv")
if x is not None:
    P("\n## 9. 공식 train/test 분할 (비매칭)"); P(x.to_string(index=False))

open(OUT / "FINAL_NUMBERS.md", "w").write("```\n" + buf.getvalue() + "\n```\n")
print("\n작성 완료:", OUT / "FINAL_NUMBERS.md")
