import os, random, time
import numpy as np
import pandas as pd
import torch, librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from config import (FT_MODEL, FT_DIR, FREEZE_ENCODER, LR, EPOCHS, BATCH,
                    SEED, SR, LANG)
from metrics import utt_errors

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

proc = WhisperProcessor.from_pretrained(FT_MODEL, language=LANG, task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(FT_MODEL).float().to(DEV)
if FREEZE_ENCODER:
    model.model.encoder.requires_grad_(False)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {n_train / 1e6:.1f}M of {n_all / 1e6:.1f}M")

ds = pd.read_csv("data/dataset.csv")
ds = ds[ds.set == "commands"]
load = lambda df: [(librosa.load(p, sr=SR)[0], t) for p, t in zip(df.path, df.text)]
train, val = load(ds[ds.split == "train"]), load(ds[ds.split == "val"])
print(f"train: {len(train)}, val: {len(val)} recordings")


def make_batch(items):
    audio, text = zip(*items)
    feats = proc.feature_extractor(list(audio), sampling_rate=SR,
                                   return_tensors="pt").input_features.to(DEV)
    tok = proc.tokenizer(list(text), padding=True, return_tensors="pt")
    labels = tok.input_ids.masked_fill(tok.attention_mask == 0, -100)
    if (labels[:, 0] == model.config.decoder_start_token_id).all():
        labels = labels[:, 1:]
    return feats, labels.to(DEV), text


def evaluate_val():
    model.eval()
    losses, err, words = [], 0, 0
    for i in range(0, len(val), BATCH):
        feats, labels, text = make_batch(val[i:i + BATCH])
        with torch.no_grad():
            losses.append(model(input_features=feats, labels=labels).loss.item())
            ids = model.generate(feats, language=LANG, task="transcribe",
                                 max_new_tokens=64)
        for ref, hyp in zip(text, proc.batch_decode(ids, skip_special_tokens=True)):
            e = utt_errors(ref, hyp)
            err += e["S"] + e["D"] + e["I"]
            words += e["N"]
    return float(np.mean(losses)), err / words


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=LR, weight_decay=0.01)
vl, vw = evaluate_val()
log = [{"epoch": 0, "train_loss": np.nan, "val_loss": vl, "val_wer": vw, "epoch_s": np.nan}]
best = vw
print(log[-1])
os.makedirs(FT_DIR, exist_ok=True)

for epoch in range(1, EPOCHS + 1):
    t0 = time.perf_counter()
    model.train()
    random.shuffle(train)
    losses = []
    for i in range(0, len(train), BATCH):
        feats, labels, _ = make_batch(train[i:i + BATCH])
        loss = model(input_features=feats, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    epoch_s = time.perf_counter() - t0
    vl, vw = evaluate_val()
    log.append({"epoch": epoch, "train_loss": np.mean(losses),
                "val_loss": vl, "val_wer": vw, "epoch_s": epoch_s})
    print({k: round(v, 4) for k, v in log[-1].items()}, flush=True)
    if vw < best:
        best = vw
        model.save_pretrained(FT_DIR)
        proc.save_pretrained(FT_DIR)

log = pd.DataFrame(log)
log.to_csv("eval/train_log.csv", index=False)
best_ep = int(log.loc[log.val_wer.idxmin(), "epoch"])
print(log.round(4).to_string(index=False))
print(f"Best epoch: {best_ep}, val WER = {log.val_wer.min():.4f}")

fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(log.epoch, log.train_loss, "o-", label="train loss")
ax1.plot(log.epoch, log.val_loss, "s-", label="val loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax2 = ax1.twinx()
ax2.plot(log.epoch, log.val_wer, "^--", color="tab:red", label="val WER")
ax2.set_ylabel("val WER", color="tab:red")
ax1.axvline(best_ep, color="grey", ls=":")
ax1.legend(loc="upper left")
ax2.legend(loc="center right")
ax1.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/06_learning_curves.png", dpi=150)
plt.close()
