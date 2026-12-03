import numpy as np
import pandas as pd
import librosa, librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import SR, SEED, STUDENT_ID, TEST_SPEAKERS

meta = pd.read_csv("data/metadata.csv").fillna({"keywords": "", "intent": ""})
rows = []
for r in meta.itertuples():
    y, _ = librosa.load(r.path, sr=SR)
    speech, _ = librosa.effects.trim(y, top_db=35)
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    snr = 20 * np.log10(np.percentile(rms, 90) / (np.percentile(rms, 10) + 1e-9))
    rows.append({"uid": r.uid, "dur": len(y) / SR, "speech": len(speech) / SR,
                 "peak": float(np.abs(y).max()), "snr_db": float(snr)})
ds = meta.merge(pd.DataFrame(rows), on="uid")

ds["split"] = np.where(ds.speaker.isin(TEST_SPEAKERS), "test", "train")
train_cmd = ds[(ds.split == "train") & (ds.set == "commands")]
ds.loc[train_cmd.sample(frac=0.15, random_state=SEED).index, "split"] = "val"
ds.to_csv("data/dataset.csv", index=False)

to_min = lambda s: s.sum() / 60
print(ds.groupby(["split", "set"]).agg(files=("uid", "count"),
                                       minutes=("speech", to_min)).round(2))
n_clip = lambda p: int((p > 0.99).sum())
print(ds.groupby("speaker").agg(gender=("gender", "first"), files=("uid", "count"),
                                speech_s=("speech", "mean"),
                                snr_db=("snr_db", "median"),
                                clipped=("peak", n_clip)).round(2))

spk = sorted(ds.speaker.unique())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, col, label in zip(ax, ["speech", "snr_db"], ["Speech duration, s", "SNR estimate, dB"]):
    a.boxplot([ds[ds.speaker == s][col] for s in spk])
    a.set_xticks(range(1, len(spk) + 1), spk)
    a.set_ylabel(label)
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/01_audio_stats.png", dpi=150)
plt.close()

def plot_wave_mel(rec, ax_wave, ax_mel):
    y, _ = librosa.load(rec.path, sr=SR)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=400, hop_length=160, n_mels=80)
    librosa.display.waveshow(y, sr=SR, ax=ax_wave)
    ax_wave.set_title(f"{rec.uid} ({rec.gender}): «{rec.text}»", fontsize=9)
    return librosa.display.specshow(librosa.power_to_db(mel, ref=np.max), sr=SR,
                                    hop_length=160, x_axis="time", y_axis="mel", ax=ax_mel)

mine = ds[(ds.speaker == STUDENT_ID) & (ds.keywords != "")].iloc[0]
fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
img = plot_wave_mel(mine, ax[0], ax[1])
fig.colorbar(img, ax=ax, format="%+.0f dB")
plt.savefig("reports/figures/02_spectrogram.png", dpi=150)
plt.close()

pair = [ds[(ds.speaker == s) & (ds.phrase_id == mine.phrase_id)].iloc[0] for s in ["s01", "s03"]]
fig, ax = plt.subplots(2, 2, figsize=(12, 5))
for col, rec in enumerate(pair):
    img = plot_wave_mel(rec, ax[0, col], ax[1, col])
fig.colorbar(img, ax=ax, format="%+.0f dB")
plt.savefig("reports/figures/02b_spectrogram_compare.png", dpi=150)
plt.close()
