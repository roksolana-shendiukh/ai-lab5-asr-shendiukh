import re, unicodedata
import numpy as np
import jiwer


def normalize(text):
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"[’ʼ`´‘]", "'", text)
    text = re.sub(r"[^\w' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def utt_errors(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    w = jiwer.process_words(r, h)
    c = jiwer.process_characters(r, h)
    return {"S": w.substitutions, "D": w.deletions, "I": w.insertions,
            "N": w.hits + w.substitutions + w.deletions,
            "cE": c.substitutions + c.deletions + c.insertions,
            "cN": c.hits + c.substitutions + c.deletions}


def keyword_hits(keywords, hyp):
    kws = [normalize(k) for k in str(keywords).split(";") if normalize(k)]
    h = f" {normalize(hyp)} "
    return sum(f" {k} " in h for k in kws), len(kws)


def wer(df):
    return (df.S + df.D + df.I).sum() / df.N.sum()


def cer(df):
    return df.cE.sum() / df.cN.sum()


def bootstrap_ci(df, stat=wer, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [stat(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(n)]
    return np.percentile(vals, [2.5, 97.5])
