# CXRayGPT research demo (G-ENC)

Gradio app over the frozen G-ENC pipeline: image → C2 / C1 / RAD-DINO K-RAD classifiers (K-ENS3 probabilities) →
labels injected into the prompt (C2, frozen validation thresholds) → G-ENC report (greedy, frozen decoding) →
Experiment 6 risk score and band (frozen logistic model, Platt map and thresholds; 5 seeded samples).
A second tab edits the injected labels and regenerates on the same image, to show label copying.

Research prototype, not for clinical use. Examples are public IU X-ray images. The demo is not an evaluation
and writes no test-access records.

## Run

```bash
# one-time: Gradio on top of the frozen xrb-llm env, without changing it
/home/shravan/anaconda3/envs/xrb-llm/bin/python -m venv --system-site-packages ~/venvs/xrb-demo
~/venvs/xrb-demo/bin/pip install "gradio==4.44.1" "pydantic==2.9.2" "fastapi==0.112.2" "starlette==0.38.6"

# GPU job (one at a time): ~44 s load, ~10 s per report, ~20 s more for the risk band; peak ~5.5 GB
bash scripts/gpu_lock.sh env HF_HUB_OFFLINE=1 NO_PROXY=127.0.0.1,localhost \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/venvs/xrb-demo/bin/python demo/app.py --port 7860
```

Screenshots for the paper: `demo/screenshots.py --out paper/figures/demo` (needs Playwright in any Python).

| File | Role |
|---|---|
| `engine.py` | End-to-end inference with the frozen loaders (checkpoint sha256 checked) |
| `app.py` | Gradio UI |
| `screenshots.py` | Playwright capture of the paper figures |
