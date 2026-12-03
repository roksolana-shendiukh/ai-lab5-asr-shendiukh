import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import FT_MODEL, FT_DIR
from metrics import bootstrap_ci
from asr_eval import evaluate, summary

TAG = FT_MODEL.split("/")[-1]
ds = pd.read_csv("data/dataset.csv").fillna({"keywords": "", "intent": ""})
test = ds[(ds.split == "test") & (ds.set == "commands")]
ctrl = ds[ds.set == "control"]

base = pd.read_csv("eval/asr_baseline.csv").fillna("")
res = pd.concat([base[base.system == TAG],
                 pd.read_csv("eval/asr_prompt.csv").fillna(""),
                 evaluate(FT_DIR, test, tag="finetuned")])
res.to_csv("eval/asr_final.csv", index=False)

s = summary(res)
ci = [bootstrap_ci(g) for _, g in res.groupby("system", sort=False)]
s["WER_lo"], s["WER_hi"] = zip(*ci)
print(s.round(3))
s.to_csv("eval/asr_final_summary.csv")
print(summary(res, ["system", "speaker"]).round(3))

ctl = pd.concat([evaluate(FT_MODEL, ctrl, tag=TAG),
                 evaluate(FT_DIR, ctrl, tag="finetuned")])
ctl.to_csv("eval/control.csv", index=False)
print("Control set:")
print(summary(ctl)[["WER", "CER"]])

per = summary(res, ["system", "speaker"]).reset_index()
x = np.arange(len(s))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].bar(x, s.WER, yerr=[s.WER - s.WER_lo, s.WER_hi - s.WER], capsize=5,
          color="lightsteelblue")
ax[1].bar(x, s.KWR, color="lightgreen")
for spk, mk in zip(per.speaker.unique(), "ov"):
    p = per[per.speaker == spk].set_index("system").loc[s.index]
    ax[0].plot(x, p.WER, mk, color="black", label=spk)
    ax[1].plot(x, p.KWR, mk, color="black", label=spk)
for a, t in zip(ax, ["WER (95 % CI)", "KWR"]):
    a.set_xticks(x, s.index, rotation=10)
    a.set_title(t)
    a.grid(axis="y", alpha=0.3)
ax[1].set_ylim(0, 1.05)
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig("reports/figures/07_before_after.png", dpi=150)
plt.close()
