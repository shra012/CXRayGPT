"""CXRayGPT (G-ENC) research demo: Gradio UI over demo/engine.py.

Run (GPU job, one at a time):
  bash scripts/gpu_lock.sh env HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
       /home/shravan/venvs/xrb-demo/bin/python demo/app.py [--port 7860]

Examples are public IU X-ray images (Open-i). Research prototype, not for clinical use.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.engine import BANDS, Engine, to_stored_gray  # noqa: E402
from xraybench.report_metrics import LABELS  # noqa: E402

IU = REPO / "experiments" / "experiment7" / "runs" / "external" / "iu"
IU_STORED = REPO / "data" / "external" / "iu-xray-stored"
EXAMPLES = {"1": "IU 1 (normal)", "2": "IU 2 (cardiomegaly)", "73": "IU 73 (pleural effusion)",
            "4": "IU 4 (lung opacity)", "40": "IU 40 (support devices)", "64": "IU 64 (pneumothorax)"}
BAND_COLOR = {BANDS[0]: "#1a7f37", BANDS[1]: "#9a6700", BANDS[2]: "#cf222e"}
BAND_TEXT = {BANDS[0]: "Low estimated error risk: draft may be released for routine sign-off.",
             BANDS[1]: "Moderate risk: a radiologist must review before release.",
             BANDS[2]: "High risk: the system abstains; read the study without the draft."}

CSS = """
.band {border-radius:8px;padding:10px 14px;color:white;font-weight:600;font-size:15px}
.small {font-size:12px;color:#57606a}
"""


def _reference(sid: str) -> str:
    try:
        ref = pd.read_csv(IU / "reference_text.csv", dtype={"study_id": str}).set_index("study_id")
        return str(ref.loc[sid, "generated_report"]) if sid in ref.index else ""
    except FileNotFoundError:
        return ""


def build(engine: Engine) -> gr.Blocks:
    state = {"gray": None, "sid": None}

    def _prob_table(probs, injected):
        rows = sorted(probs.items(), key=lambda kv: -kv[1])
        return pd.DataFrame({"Finding": [k for k, _ in rows], "K-ENS3 probability": [f"{v:.3f}" for _, v in rows],
                             "Injected into prompt": ["yes" if k in injected else "" for k, _ in rows]})

    def _band_html(res):
        if res.band is None:
            return "<div class='small'>Risk not computed for edited labels.</div>"
        return (f"<div class='band' style='background:{BAND_COLOR[res.band]}'>{res.band} &nbsp;·&nbsp; "
                f"estimated error risk {res.risk:.2f}</div><div class='small' style='margin-top:6px'>"
                f"{BAND_TEXT[res.band]}<br>Signals: classifier entropy {res.signals['U1_kens3_entropy']:.3f}, "
                f"sampling disagreement {res.signals['U5_disagreement']:.1f} labels (5 samples). "
                f"Frozen Experiment 6 risk model and thresholds.</div>")

    def _timing(res):
        s = res.seconds
        return " · ".join(f"{k} {v:.1f} s" for k, v in s.items())

    def load_example(sid):
        sid = next(k for k, v in EXAMPLES.items() if v == sid)
        from xraybench.perturbations import load_stored_gray

        g = load_stored_gray(IU_STORED / f"iu_{sid}.jpg")
        state.update(gray=g, sid=sid)
        return g, _reference(sid)

    def upload(img):
        if img is None:
            return None, ""
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(np.asarray(img)).save(buf, format="PNG")
        g = to_stored_gray(buf.getvalue())
        state.update(gray=g, sid=None)
        return g, ""

    def analyse():
        if state["gray"] is None:
            raise gr.Error("Choose an example or upload an image first.")
        res = engine.run(state["gray"], sample_key=state["sid"] or "upload")
        return (_prob_table(res.probs, res.injected), ", ".join(res.injected) or "(none)", res.report,
                _band_html(res), gr.update(value=res.injected), _timing(res), state["gray"], res.report,
                ", ".join(res.injected) or "(none)")

    def regenerate(labels):
        if state["gray"] is None:
            raise gr.Error("Run the analysis first.")
        res = engine.run(state["gray"], labels_override=list(labels), risk=False)
        return res.report, ", ".join(labels) or "(none)"

    with gr.Blocks(title="CXRayGPT demo", css=CSS, theme=gr.themes.Soft()) as ui:
        gr.Markdown("## CXRayGPT · G-ENC chest X-ray report generation (research demo)\n"
                    "<span class='small'>RAD-DINO encoder + Vicuna-7B (QLoRA) with classifier labels injected "
                    "into the prompt; K-ENS3 classifier; Experiment 6 selective-reporting band. Frozen weights. "
                    "Research prototype, not for clinical use.</span>")
        with gr.Tabs():
            with gr.Tab("Report"):
                with gr.Row():
                    with gr.Column(scale=4):
                        img = gr.Image(label="Chest X-ray (frontal)", type="numpy", image_mode="L", height=380)
                        ex = gr.Dropdown(list(EXAMPLES.values()), label="Public example (IU X-ray)")
                        go = gr.Button("Analyse", variant="primary")
                        timing = gr.Markdown(elem_classes="small")
                    with gr.Column(scale=4):
                        probs = gr.Dataframe(label="Findings (independent sigmoid probabilities)", interactive=False,
                                             wrap=True)
                        injected = gr.Textbox(label="Labels injected into the prompt (C2, frozen thresholds)")
                    with gr.Column(scale=5):
                        report = gr.Textbox(label="Generated report (G-ENC, greedy)", lines=7)
                        band = gr.HTML()
                        ref = gr.Textbox(label="Reference report (IU X-ray, findings)", lines=5)
            with gr.Tab("Label-injection test"):
                gr.Markdown("Edit the labels written into the prompt and regenerate on the **same image**. "
                            "Experiment 3 found that G-ENC follows an injected false label 13.4% of the time and "
                            "writes a normal report when told the study is normal 49% of the time (three-seed "
                            "means; 10.6% and 52% for the seed-20261015 checkpoint shown here).")
                with gr.Row():
                    with gr.Column(scale=3):
                        img2 = gr.Image(label="Same image", type="numpy", image_mode="L", height=300, interactive=False)
                    with gr.Column(scale=7):
                        edit = gr.CheckboxGroup(list(LABELS), label="Injected labels (edit)")
                        regen = gr.Button("Regenerate with these labels", variant="primary")
                with gr.Row():
                    with gr.Column():
                        used0 = gr.Textbox(label="Original injected labels")
                        report0 = gr.Textbox(label="Original report", lines=5)
                    with gr.Column():
                        used = gr.Textbox(label="Edited injected labels")
                        report2 = gr.Textbox(label="Report with edited labels", lines=5)
        ex.change(load_example, ex, [img, ref])
        img.upload(upload, img, [img, ref])
        go.click(analyse, None, [probs, injected, report, band, edit, timing, img2, report0, used0])
        regen.click(regenerate, edit, [report2, used])
    return ui


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-risk", action="store_true")
    a = p.parse_args()
    eng = Engine(with_risk=not a.no_risk)
    build(eng).queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=a.port, show_api=False)


if __name__ == "__main__":
    main()
