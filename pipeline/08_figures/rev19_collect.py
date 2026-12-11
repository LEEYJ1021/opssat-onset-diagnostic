import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src" / "common"))
import os, time, pandas as pd
from rev_common import OUT
p = OUT / "rev8b_segment_level.csv"; print("rev8b CSV 수정 시각:", time.ctime(os.path.getmtime(p)), "(오늘이면 재실행 결과, 10월이면 원고 때 원본)")
r = pd.read_csv(p); pd.set_option("display.width", 250)
for st in ("len_matched", "all"):
    t = r[(r.kind == "auc") & (r.stratum == st) & r.name.isin(["cov_only", "level", "disp", "provided4", "deriv", "all"])]
    print(f"\n[AUC] stratum={st}")
    print(t.pivot_table(index=["channel", "model"], columns="name", values="value")[["cov_only", "level", "disp", "provided4", "deriv", "all"]].round(3).join(
        t.groupby(["channel", "model"])[["n_pos", "n_neg"]].first()).to_string())
d = r[(r.kind == "delta") & (r.stratum == "len_matched") & r.name.isin(["deriv-level", "deriv-provided4", "deriv-cov_only"])].copy()
d["txt"] = d.value.round(3).astype(str) + " [" + d.lo.round(3).astype(str) + "," + d.hi.round(3).astype(str) + "]"
print("\n[Δ AUC, 길이 매칭, 95% 부트스트랩(고정 OOF)]"); print(d.pivot_table(index=["channel", "model"], columns="name", values="txt", aggfunc="first").to_string())
four = d[(d.name == "deriv-provided4") & d.channel.isin(["CADC0872", "CADC0873", "CADC0874", "CADC0888"])]
print("\n[초록용] 네 채널 deriv-provided4 범위: %.3f ~ %.3f" % (four.value.min(), four.value.max()))
print(four[["channel", "model", "value", "lo", "hi"]].round(3).to_string(index=False))
a = r[(r.kind == "auc") & (r.stratum == "len_matched") & (r.name == "deriv") & r.channel.isin(["CADC0872", "CADC0873", "CADC0874", "CADC0888"])]
print("네 채널 derivative AUC 범위(모델별):", a.groupby("model").value.agg(["min", "max"]).round(3).to_dict())
c = r[(r.kind == "auc") & (r.stratum == "len_matched") & (r.name == "cov_only") & r.channel.isin(["CADC0872", "CADC0873", "CADC0874", "CADC0888"])]
print("네 채널 공변량 AUC 범위:", round(c.value.min(), 3), "~", round(c.value.max(), 3))
