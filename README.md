# Lab 5. Building a Voice Recognition Solution with AI

Course: AI Technologies in Data Engineering

| | |
|---|---|
| Student | Roksolana Yaroslavivna Shendiukh |
| Group | PZ-46 |
| Variant | 4 |
| Dialect, town | Hutsul dialect, Verkhovyna |
| Intent topic | Mountain routes |
| Model set | M4 |
| Additional experiment | E13 (dialect model) |

## Variant parameters

| Parameter | Value |
|---|---|
| ASR_MODELS | openai/whisper-base, openai/whisper-large-v3-turbo, Yehor/w2v-bert-uk |
| FT_MODEL | openai/whisper-base |
| FREEZE_ENCODER | True |
| LR, EPOCHS, BATCH | 3e-5, 8, 8 |
| MIN_P | 0.30 |
| SEED | 4 |
| TEST_SPEAKERS | s02, s05 |

Keywords: ґазда, плай, полонина, колиба, ватра, леґінь, Говерла, Піп Іван.

## Repository structure

    src/              Python modules
    data/             command scenario, lexicon, control phrases, metadata
    data/audio/       audio recordings (not published, see below)
    eval/             evaluation results (CSV)
    reports/figures/  plots
    docs/             UML diagrams

## Audio recordings

As agreed with the instructor, this repository is public, while the speakers'
audio recordings (`data/audio/`) are excluded from it, since voice is personal data.
The recordings are stored only on the student's device and provided to the
instructor separately.

## How to run

Computations run in Databricks (a Git folder linked to this repository).
All scripts run from the repository root.

    pip install -r requirements.txt
    python src/import_audio.py <raw_audio_dir>   # convert voice messages to WAV
    python src/audio_stats.py                    # audio analysis and train/val/test split

## Speakers

| Speaker | Gender | Age group | Region | Device | Role |
|---|---|---|---|---|---|
| s01 | f | 18-25 | — | smartphone (Telegram) | train (student) |
| s02 | m | 18-25 | — | smartphone (Telegram) | test |
| s03 | m | 40-60 | — | smartphone (WhatsApp) | train |
| s04 | m | 18-25 | — | smartphone (WhatsApp) | train |
| s05 | f | 40-60 | — | smartphone (Telegram) | test |

Recordings were sent by speakers as voice messages and converted to 16 kHz mono
16-bit WAV by `src/import_audio.py` (187 recordings in total).

- As agreed with the instructor, each speaker read the phrase list once;
  s02 read it twice (take 2 is used as the second take).
- Control phrases are used only for the test speakers (s02, s05).
- s03 recorded the first two phrases in a single voice message; this message is
  excluded and the remaining files are aligned starting from phrase 3 (phrases 3–30).
- s04 skipped some phrases, so only the recordings before the first long pause
  are used (phrases 1–19) to avoid misaligned labels.

Consent (each speaker agreed to this text):

> I agree to the recording of my voice for a lab assignment in the course
> "AI Technologies in Data Engineering". The recordings are stored only on the
> student's device, are not published, are not used for voice synthesis and may be
> deleted at my request.

## Forecast

Recorded before step 4 (baseline evaluation).

1. **Expected WER:** whisper-base 50–70 %, whisper-large-v3-turbo 15–30 %,
   w2v-bert-uk 20–35 %. whisper-base is small and weak on Ukrainian; large-v3-turbo
   has a much larger encoder; w2v-bert-uk is trained on Ukrainian but has no language
   model and may misspell rare dialect words.
2. **Hardest keywords:** «ґазда» and «леґінь» (rare words, the letter ґ is likely to be
   written as г), «Піп Іван» (two words, «піп» may be recognised as a common word or merged).
3. **Test speaker with higher WER:** s05 — clipping in 10 of 40 recordings, a wide SNR
   range, and only one female speaker (s01) in the training set.
4. **Effect of fine-tuning:** a moderate improvement of whisper-base, about 10–20 pp WER,
   mostly on keyword spelling; the encoder is frozen and the training set is very small
   (65 recordings, 2.6 min of speech).

## Error analysis and conclusions

### Three errors of the fine-tuned system

**1. s02_i03_2_t1** (intent: find_trail → unknown)
- Reference: Чи позначений цей плай фарбою
- whisper-base: Чипо значеней цей плай файдомир.
- Fine-tuned: Чи пустить найкрасивіша плай фармю
- What is heard: fast and quiet speech (1.98 s for 5 words, peak amplitude 0.22).
- Cause: hallucination of the fine-tuned decoder. The base model heard the beginning
  almost correctly, but the fine-tuned model replaced it with fragments of other
  training phrases («Чи пустить» from i08_3, «найкрасивіша» from i05_2).
- Fix: speed and volume augmentation of training recordings (0.9/1.1, ±6 dB),
  loudness normalisation before ASR, early stopping at an earlier epoch.

**2. s02_i10_3_t1** (intent: emergency → unknown)
- Reference: Потрібна допомога на плаю біля Говерли
- whisper-base: Потім надупомога нампла як бідео вверли.
- Fine-tuned: Подзвідно до полонина плайок біля Говерли
- What is heard: quiet recording (peak 0.22), the beginning of the phrase is unclear.
- Cause: the rare form «плаю» (one phrase in the scenario) and an unclear beginning;
  the fine-tuned model recognised «біля Говерли» but filled the start with familiar
  training fragments («Подзвони», «полонина»).
- Fix: more varied phrases with all keyword forms in the scenario; unfreezing the
  encoder so that the acoustic representation adapts to new voices.

**3. s02_i07_1_t2** (intent: find_guide → unknown)
- Reference: Знайди леґіня для походу в гори
- whisper-base: Найдилагіння для походу вора.
- Fine-tuned: Чи найближча для походу в гори
- What is heard: very fast second take (1.51 s for 6 words), «з» at the start is barely audible.
- Cause: unknown word «леґіня» in fast speech; the fine-tuned model lost the keyword
  and inserted «Чи найближча» from i04_1, so the classifier had no keyword for find_guide.
- Fix: speed augmentation and more training examples of the word «леґінь» in different
  forms; in the app, ask the user to repeat when p < MIN_P (already implemented).

### Conclusions

1. Among the baseline models, whisper-large-v3-turbo has the lowest WER (15.2 %) but
   RTF 10.1 on CPU; w2v-bert-uk (WER 18.7 %, RTF 0.95) is the best quality/speed trade-off.
2. The vocabulary prompt raised keyword recall of whisper-base from 21.2 % to 49.5 %,
   but WER fell by only 1 pp and insertions doubled (18 → 40).
3. Fine-tuning whisper-base with a frozen encoder on 65 recordings (2.6 min of speech)
   reduced test WER from 60.8 % to 4.5 % (95 % CI 2.0–7.3 %), raised KWR to 94.9 % and
   intent accuracy to 96.7 %, with no catastrophic forgetting (control WER 50.9 % → 48.2 %).
4. Test phrases coincide with training phrases, so this result reflects generalisation
   to new voices, not to new phrases: in the live test all 5 scenario commands were
   recognised correctly, but only 3 of 5 new formulations, and all three analysed errors
   contain fragments of memorised training phrases.
5. In experiment E13 the dialect model reduced WER compared to plain whisper-small from
   33.1 % to 22.4 % at the same size, but my fine-tuned whisper-base (4.5 %) was better on
   scenario phrases.
6. Compared to the forecast: the WER of whisper-base (60.8 %) and large-v3-turbo (15.2 %)
   fell within the predicted ranges, w2v-bert-uk was better than expected (18.7 %); the
   harder test speaker was s02, not s05 (fast second take mattered more than clipping);
   fine-tuning reduced WER by 56 pp instead of the predicted 10–20 pp because the test
   phrases were seen during training.

## Use of AI assistants

| # | AI tool | Step | Purpose | Verified or changed independently |
|---|---|---|---|---|
| 1 | Claude (Anthropic) | 1–3 | Theory explanations, work plan, draft of the command scenario, lexicon and control phrases, help with audio import and analysis scripts | |
