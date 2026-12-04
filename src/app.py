import csv, json, os, time
from datetime import datetime
import gradio as gr
from config import FT_DIR, VARIANT
from asr import load_asr
from intent import train_intent_model, predict

RESPONSES = json.load(open("data/responses.json", encoding="utf-8"))
transcribe = load_asr(FT_DIR)
clf = train_intent_model()


def handle(path):
    if path is None:
        return "", "", ""
    text, t_asr, dur = transcribe(path)
    t0 = time.perf_counter()
    intent, p = predict(clf, text)
    t_nlu = time.perf_counter() - t0
    answer = RESPONSES.get(intent, RESPONSES["unknown"])
    new = not os.path.exists("eval/live_log.csv")
    with open("eval/live_log.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "text", "intent", "p", "t_asr", "dur"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), text, intent,
                    round(p, 3), round(t_asr, 3), round(dur, 2)])
    timing = f"ASR: {t_asr:.2f} s (RTF {t_asr / dur:.2f}), intent: {t_nlu * 1000:.0f} ms"
    return text, f"{intent} (p = {p:.2f})", f"{answer}\n\n{timing}"


demo = gr.Interface(
    fn=handle,
    inputs=gr.Audio(sources=["microphone", "upload"], type="filepath",
                    label="Voice command"),
    outputs=[gr.Textbox(label="Recognised text"), gr.Textbox(label="Intent"),
             gr.Textbox(label="App response", lines=4)],
    title=f"Tourist voice assistant, variant {VARIANT}",
)
demo.launch(share=True)
