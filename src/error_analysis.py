from collections import Counter
import jiwer
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import FT_MODEL
from metrics import normalize
from asr import make_prompt
from asr_eval import evaluate, summary

TAG = FT_MODEL.split("/")[-1]
base = pd.read_csv("eval/asr_baseline.csv").fillna("")
base = base[base.system == TAG]

subs = Counter()
for r in base.itertuples():
    out = jiwer.process_words(normalize(r.ref), normalize(r.hyp))
    ref_w, hyp_w = out.references[0], out.hypotheses[0]
    for ch in out.alignments[0]:
        if ch.type == "substitute":
            for i in range(ch.ref_end_idx - ch.ref_start_idx):
                subs[(ref_w[ch.ref_start_idx + i], hyp_w[ch.hyp_start_idx + i])] += 1

print("Top 10 substitutions:")
for (ref, hyp), n in subs.most_common(10):
    print(f"  {ref} -> {hyp}: {n}")

prompt = make_prompt()
print("Prompt:", prompt)
ds = pd.read_csv("data/dataset.csv").fillna({"keywords": "", "intent": ""})
test = ds[(ds.split == "test") & (ds.set == "commands")]
prm = evaluate(FT_MODEL, test, prompt=prompt, tag=TAG + "+prompt")
prm.to_csv("eval/asr_prompt.csv", index=False)
both = pd.concat([base, prm])
print(summary(both))

split_kw = lambda ks: [normalize(k) for k in str(ks).split(";") if normalize(k)]
kws = sorted({k for ks in both.keywords for k in split_kw(ks)})
rows = []
for sys_name, g in both.groupby("system", sort=False):
    for k in kws:
        has = g.keywords.map(lambda ks: k in split_kw(ks))
        found = g.hyp.map(lambda t: f" {k} " in f" {normalize(t)} ")
        rows.append({"system": sys_name, "keyword": k, "n": int(has.sum()),
                     "recall": found[has].mean(),
                     "false_ins": int((found & ~has).sum())})
kw = pd.DataFrame(rows)
kw.to_csv("eval/keywords.csv", index=False)
print(kw.pivot(index="keyword", columns="system", values=["n", "recall", "false_ins"]))

p = kw.pivot(index="keyword", columns="system", values="recall")[kw.system.unique()]
p.plot.barh(figsize=(8, 0.45 * len(p) + 1.5), color=["lightgrey", "steelblue"])
plt.xlabel("Share of correctly recognised occurrences")
plt.xlim(0, 1)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/05_keywords.png", dpi=150)
plt.close()
