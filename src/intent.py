import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from config import MIN_P
from metrics import normalize


def train_intent_model():
    cmd = pd.read_csv("data/commands.csv")
    clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                        preprocessor=normalize),
                        LogisticRegression(max_iter=2000, C=10))
    return clf.fit(cmd.text, cmd.intent)


def predict(clf, text):
    proba = clf.predict_proba([text])[0]
    i = proba.argmax()
    return (clf.classes_[i] if proba[i] >= MIN_P else "unknown"), float(proba[i])


if __name__ == "__main__":
    clf = train_intent_model()
    res = pd.read_csv("eval/asr_final.csv").fillna("")
    first = res[res.system == res.system.iloc[0]]
    ref = first.assign(system="reference text", hyp=first.ref)
    res = pd.concat([ref, res])
    res["pred"] = [predict(clf, t)[0] for t in res.hyp]
    res["ok"] = res.pred == res.intent
    res.to_csv("eval/intents.csv", index=False)
    acc = res.groupby("system", sort=False).ok.mean()
    print("Intent accuracy:")
    print(acc.round(3))
    print("Errors of the finetuned system:")
    bad = res[(res.system == "finetuned") & ~res.ok]
    print(bad[["uid", "hyp", "intent", "pred"]].to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.4]})
    acc.plot.bar(ax=ax[0], color="steelblue", rot=15)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("Intent accuracy")
    ax[0].grid(axis="y", alpha=0.3)
    b = res[res.system == res.system.unique()[1]]
    ConfusionMatrixDisplay.from_predictions(b.intent, b.pred, ax=ax[1],
                                            colorbar=False, xticks_rotation=90)
    ax[1].set_title(f"Confusion matrix: {b.system.iloc[0]}", fontsize=10)
    plt.tight_layout()
    plt.savefig("reports/figures/08_intents.png", dpi=150)
    plt.close()
