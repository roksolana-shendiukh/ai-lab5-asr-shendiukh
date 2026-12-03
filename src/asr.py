import time
import librosa
import pandas as pd
import torch
from transformers import (AutoProcessor, Wav2Vec2ForCTC, WhisperProcessor,
                          WhisperForConditionalGeneration, pipeline)
from config import SR, LANG

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def make_prompt():
    lex = pd.read_csv("data/lexicon.csv")
    return ", ".join(lex.word) + "."


def load_asr(name, prompt=None, num_beams=1):
    if "whisper" in name.lower():
        proc = WhisperProcessor.from_pretrained(name)
        model = WhisperForConditionalGeneration.from_pretrained(name).float().to(DEV).eval()
        p_ids = None
        if prompt:
            p_ids = proc.get_prompt_ids(prompt, return_tensors="pt").to(DEV)

        def run(audio):
            inp = proc(audio, sampling_rate=SR, return_tensors="pt")
            feats = inp.input_features.to(DEV)
            with torch.no_grad():
                ids = model.generate(feats, language=LANG, task="transcribe",
                                     prompt_ids=p_ids, num_beams=num_beams,
                                     max_new_tokens=64)
            text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if prompt and text.startswith(prompt):
                text = text[len(prompt):]
            return text
    elif "mms" in name.lower():
        proc = AutoProcessor.from_pretrained(name, target_lang="ukr")
        model = Wav2Vec2ForCTC.from_pretrained(name, target_lang="ukr",
                                               ignore_mismatched_sizes=True)
        pipe = pipeline("automatic-speech-recognition", model=model, device=DEV,
                        tokenizer=proc.tokenizer,
                        feature_extractor=proc.feature_extractor)
        run = lambda audio: pipe({"raw": audio, "sampling_rate": SR})["text"]
    else:
        pipe = pipeline("automatic-speech-recognition", model=name, device=DEV)
        pipe.model.float()
        run = lambda audio: pipe({"raw": audio, "sampling_rate": SR})["text"]

    def transcribe(path):
        audio, _ = librosa.load(path, sr=SR, mono=True)
        t0 = time.perf_counter()
        text = run(audio)
        return text.strip(), time.perf_counter() - t0, len(audio) / SR

    return transcribe
