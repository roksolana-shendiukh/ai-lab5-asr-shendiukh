import os, re, sys, shutil
import librosa
import pandas as pd
import soundfile as sf
from config import SR

RAW = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/workspace/default/lab5/lab5_audio_raw"

cmd = pd.read_csv("data/commands.csv").fillna("")
ctl = pd.read_csv("data/control.csv")
ORDER = [("commands", r) for r in cmd.itertuples()] + \
        [("control", r) for r in ctl.itertuples()]

SPEAKERS = {
    "s01": ("f", "s01/voice_messages", 40, [(1, 30, 1, 0)]),
    "s02": ("m", "s02/voice_messages", 80, [(1, 40, 1, 0), (41, 70, 2, 0)]),
    "s03": ("m", "s03", 39, [(2, 29, 1, 2)]),
    "s04": ("m", "s04", 37, [(1, 19, 1, 0)]),
    "s05": ("f", "s05/voice_messages", 40, [(1, 40, 1, 0)]),
}

def sorted_audio(folder):
    files = [f for f in os.listdir(folder)
             if f.lower().endswith((".ogg", ".opus", ".m4a", ".mp3", ".wav"))]
    def key(f):
        m = re.match(r"audio_(\d+)@", f)
        return (int(m.group(1)), f) if m else (0, f)
    return sorted(files, key=key)

shutil.rmtree("data/audio", ignore_errors=True)
rows = []
for spk, (gender, sub, expected, rules) in SPEAKERS.items():
    files = sorted_audio(os.path.join(RAW, sub))
    assert len(files) == expected, f"{spk}: {len(files)} files, expected {expected}"
    os.makedirs(f"data/audio/{spk}", exist_ok=True)
    for first, last, take, start in rules:
        for n in range(first, last + 1):
            set_name, r = ORDER[start + n - first]
            uid = f"{spk}_{r.phrase_id}_t{take}"
            path = f"data/audio/{spk}/{uid}.wav"
            y, _ = librosa.load(os.path.join(RAW, sub, files[n - 1]), sr=SR, mono=True)
            sf.write(path, y, SR, subtype="PCM_16")
            rows.append({"uid": uid, "path": path, "speaker": spk, "gender": gender,
                         "set": set_name, "intent": getattr(r, "intent", ""),
                         "phrase_id": r.phrase_id, "take": take, "text": r.text,
                         "keywords": getattr(r, "keywords", ""), "source": files[n - 1]})

meta = pd.DataFrame(rows)
meta.to_csv("data/metadata.csv", index=False)
summary = meta.groupby(["speaker", "set", "take"]).size().rename("recordings").reset_index()
print(summary.to_string(index=False))
print(f"Total recordings: {len(meta)}")
