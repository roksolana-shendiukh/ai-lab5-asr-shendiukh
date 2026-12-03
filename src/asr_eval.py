import gc
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import ASR_MODELS
from metrics import utt_errors, keyword_hits


def evaluate(name, rows, prompt=None, tag=None, num_beams=1):
    from asr import load_asr
    transcribe = load_asr(name, prompt, num_beams)
    out = []
    for r in rows.itertuples():
        hyp, t, dur = transcribe(r.path)
        kh, kn = keyword_hits(r.keywords, hyp)
        out.append({"system": tag or name.split("/")[-1], "uid": r.uid,
                    "speaker": r.speaker, "intent": r.intent,
                    "keywords": r.keywords, "ref": r.text, "hyp": hyp,
                    **utt_errors(r.text, hyp),
                    "kw_hit": kh, "kw_n": kn, "t": t, "dur": dur})
    del transcribe
    gc.collect()
    return pd.DataFrame(out)


def summary(res, by="system"):
    g = res.groupby(by, sort=False)[["S", "D", "I", "N", "cE", "cN",
                                     "kw_hit", "kw_n", "t", "dur"]].sum()
    return pd.DataFrame({"WER": (g.S + g.D + g.I) / g.N, "CER": g.cE / g.cN,
                         "KWR": g.kw_hit / g.kw_n.where(g.kw_n > 0),
                         "RTF": g.t / g.dur, "S": g.S, "D": g.D, "I": g.I}).round(3)


if __name__ == "__main__":
    ds = pd.read_csv("data/dataset.csv").fillna({"keywords": "", "intent": ""})
    test = ds[(ds.split == "test") & (ds.set == "commands")]
    res = pd.concat([evaluate(m, test) for m in ASR_MODELS])
    res.to_csv("eval/asr_baseline.csv", index=False)
    s = summary(res)
    print(s)
    s.to_csv("eval/asr_baseline_summary.csv")

    per = summary(res, ["system", "speaker"]).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, m in zip(ax, ["WER", "CER"]):
        a.bar(s.index, s[m], color="lightsteelblue", label="all test recordings")
        for spk, mk in zip(per.speaker.unique(), "ov"):
            p = per[per.speaker == spk]
            a.plot(p.system, p[m], mk, color="black", label=spk)
        a.set_title(m)
        a.grid(axis="y", alpha=0.3)
        a.tick_params(axis="x", rotation=15)
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("reports/figures/03_wer_models.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.scatter(s.RTF, s.WER, s=60)
    for name, r in s.iterrows():
        plt.annotate(name, (r.RTF, r.WER), xytext=(5, 5),
                     textcoords="offset points", fontsize=8)
    plt.axvline(1.0, ls="--", color="grey")
    plt.xscale("log")
    plt.xlabel("RTF (lower = faster)")
    plt.ylabel("WER (lower = better)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("reports/figures/04_wer_rtf.png", dpi=150)
    plt.close()
