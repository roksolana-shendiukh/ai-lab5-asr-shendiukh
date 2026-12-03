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

_To be completed in step 9._

## Use of AI assistants

| # | AI tool | Step | Purpose | Verified or changed independently |
|---|---|---|---|---|
| 1 | Claude (Anthropic) | 1–3 | Theory explanations, work plan, draft of the command scenario, lexicon and control phrases, help with audio import and analysis scripts | |
