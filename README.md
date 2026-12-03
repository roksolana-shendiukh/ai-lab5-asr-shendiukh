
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


| Parameter | Value |
|---|---|
| ASR_MODELS | openai/whisper-base, openai/whisper-large-v3-turbo, Yehor/w2v-bert-uk |
| FT_MODEL | openai/whisper-base |
| FREEZE_ENCODER | True |
| LR, EPOCHS, BATCH | 3e-5, 8, 8 |
| MIN_P | 0.30 |
| SEED | 4 |

Keywords: ґазда, плай, полонина, колиба, ватра, леґінь, Говерла, Піп Іван.


    src/              Python modules
    data/             command scenario, lexicon, control phrases, metadata
    data/audio/       audio recordings (not published, see below)
    eval/             evaluation results (CSV)
    reports/figures/  plots
    docs/             UML diagrams


As agreed with the instructor, this repository is public, while the speakers'
audio recordings (`data/audio/`) are excluded from it, since voice is personal data.
The recordings are stored only on the student's device and provided to the
instructor separately.


Computations run in Databricks (a Git folder linked to this repository);
audio is recorded locally. All scripts run from the repository root.

    pip install -r requirements.txt
    python src/record.py s01 f          
    python src/audio_stats.py          



_To be completed in step 2._


_To be completed in step 3._


_To be completed in step 9._


|---|---|---|---|---|
| 1 | Claude (Anthropic) | 1 | Theory explanations, work plan, draft of the command scenario, lexicon and control phrases | |
