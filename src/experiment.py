import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import bootstrap_ci
from asr_eval import evaluate, summary

DIALECT = "KSE-RESEARCH-Group/whisper-small-ukr-dialects"
ds = pd.read_csv("data/dataset.csv").fillna({"keywords": "", "intent": ""})
test = ds[(ds.split == "test") & (ds.set == "commands")]

final = pd.read_csv("eval/asr_final.csv").fillna("")
res = pd.concat([final[final.system.isin(["whisper-base", "finetuned"])],
                 evaluate("openai/whisper-small", test, tag="whisper-small"),
                 evaluate(DIALECT, test, tag="whisper-small-ukr-dialects")])
res.to_csv("eval/experiment_e13.csv", index=False)

s = summary(res)
ci = [bootstrap_ci(g) for _, g in res.groupby("system", sort=False)]
s["WER_lo"], s["WER_hi"] = zip(*ci)
s["params_M"] = [74, 74, 244, 244]
print(s.round(3))
s.to_csv("eval/experiment_e13_summary.csv")
print(summary(res, ["system", "speaker"]).round(3))

x = np.arange(len(s))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(x, s.WER, yerr=[s.WER - s.WER_lo, s.WER_hi - s.WER], capsize=5,
          color=["lightgrey", "steelblue", "lightgrey", "darkorange"])
ax[1].bar(x, s.KWR, color=["lightgrey", "steelblue", "lightgrey", "darkorange"])
for a, t in zip(ax, ["WER (95 % CI)", "KWR"]):
    a.set_xticks(x, s.index, rotation=12)
    a.set_title(t)
    a.grid(axis="y", alpha=0.3)
ax[1].set_ylim(0, 1.05)
plt.tight_layout()
plt.savefig("reports/figures/07b_e13_dialect_model.png", dpi=150)
plt.close()
