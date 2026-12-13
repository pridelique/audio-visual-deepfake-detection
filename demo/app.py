"""Gradio demo: is this talking-head clip a deepfake?

Two detectors, each the best model of its experiment, with the exact
preprocessing used in evaluation:
  video - face crops from 16 evenly spaced frames -> EfficientNet-B4
          fine-tuned on Celeb-DF v2 (it scored better than the CLIP head on both test sets)
  audio - first ~4 s at 16 kHz -> frozen XLS-R 300M, one hidden layer,
          mean+std pooled -> logistic regression (trained on ASVspoof 2019 LA)

Each detector's raw score is compared with its own threshold (the EER point on
its validation set). The overall verdict is "fake" if either detector says
fake (max rule); it is a fixed rule, not a trained fusion model.

Expects models/ next to this file (from the Kaggle notebooks' outputs):
  models/audio_lr.joblib   runs/xlsr_lr/model.joblib    (notebook 01)
  models/audio_meta.json   runs/xlsr_lr/meta.json
  models/video_effnet.pt   runs/effnet_b4_s0/model.pt   (notebook 02)
  models/video_meta.json   runs/effnet_b4_s0/meta.json

    python demo/app.py          # from the repo root, or app.py inside the Space
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent if (HERE.parent / "audio").exists() else HERE))

from audio.io import load_wave  # noqa: E402
from video.faces import crop_faces  # noqa: E402

MODELS = HERE / "models"
VIDEO_FRAMES = 16
_cache: dict = {}


def _load():
    if _cache:
        return _cache
    import joblib
    import timm
    import torch
    from transformers import Wav2Vec2Model

    torch.set_grad_enabled(False)
    a_meta = json.loads((MODELS / "audio_meta.json").read_text())
    v_meta = json.loads((MODELS / "video_meta.json").read_text())
    v_model = timm.create_model(v_meta["head"], pretrained=False, num_classes=1)
    v_model.load_state_dict(torch.load(MODELS / "video_effnet.pt", map_location="cpu"))
    _cache.update(
        a_head=joblib.load(MODELS / "audio_lr.joblib")["clf"], a_meta=a_meta,
        a_model=Wav2Vec2Model.from_pretrained(a_meta["model_id"]).eval(),
        v_model=v_model.eval(), v_meta=v_meta,
    )
    return _cache


def _as_prob(score: float, threshold: float) -> float:
    """Squash so 0.5 sits exactly on the decision threshold. Not a calibrated probability."""
    return float(1 / (1 + np.exp(-(score - threshold))))


def audio_score(wav_path: str) -> float:
    import torch
    m = _load()
    x = load_wave(wav_path)
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    hs = m["a_model"](torch.from_numpy(x)[None], output_hidden_states=True).hidden_states
    h = hs[m["a_meta"]["layer"]][0].float()             # T, D
    feat = torch.cat([h.mean(0), h.std(0)]).numpy()[None]  # same pooling as training
    return float(m["a_head"].decision_function(feat.astype(np.float16).astype(np.float32))[0])


def video_score(video_path: str):
    import cv2
    import torch
    from PIL import Image
    m = _load()
    faces = crop_faces(video_path, VIDEO_FRAMES)
    if not faces:
        return None, []
    imgs = []
    for _, f in faces:  # JPEG round trip, as the training crops were stored as JPEG
        f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
        imgs.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    from torchvision import transforms as T
    size = m["v_meta"]["input_size"]
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(),  # eval transform of effnet_baseline
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    logits = m["v_model"](torch.stack([tf(i) for i in imgs])).squeeze(1)
    return float(logits.mean()), imgs[:8]


def extract_audio(video_path: str) -> str | None:
    wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn",
                        "-ac", "1", "-ar", "16000", wav], capture_output=True)
    return wav if r.returncode == 0 and Path(wav).stat().st_size > 1000 else None


def analyse(video_path):
    if not video_path:
        return "Upload a video first.", []
    m = _load()
    rows, verdicts = [], []

    v, faces = video_score(video_path)
    if v is None:
        rows.append(("Video (face frames)", "no face found", "-"))
    else:
        p = _as_prob(v, m["v_meta"]["val_eer_threshold"])
        verdicts.append(p)
        rows.append(("Video (face frames)", f"{p:.2f}", "FAKE" if p > 0.5 else "real"))

    wav = extract_audio(video_path)
    if wav is None:
        rows.append(("Audio (voice)", "no audio track", "-"))
    else:
        p = _as_prob(audio_score(wav), m["a_meta"]["val_eer_threshold"])
        verdicts.append(p)
        rows.append(("Audio (voice)", f"{p:.2f}", "FAKE" if p > 0.5 else "real"))

    if verdicts:
        top = max(verdicts)
        rows.append(("Overall (max rule)", f"{top:.2f}", "FAKE" if top > 0.5 else "real"))
    table = "| Detector | Score (0.5 = threshold) | Verdict |\n|---|---|---|\n" + \
        "\n".join(f"| {a} | {b} | **{c}** |" for a, b, c in rows)
    return table, faces


def build():
    import gradio as gr
    with gr.Blocks(title="Audio-visual deepfake detection") as ui:
        gr.Markdown(
            "# Audio-visual deepfake detection\n"
            "Upload a short talking-head video. Two detectors score it: one on face frames, "
            "one on the voice. Scores are relative to each detector's threshold "
            "(0.5 = threshold) and are **not calibrated probabilities**. A research demo, "
            "not a forensic tool: both detectors make many errors on data unlike their "
            "training sets (see the repository's results).")
        with gr.Row():
            inp = gr.Video(label="Video", sources=["upload"])
            with gr.Column():
                out = gr.Markdown()
                btn = gr.Button("Analyse", variant="primary")
        gallery = gr.Gallery(label="Face crops the video detector saw", columns=8, height=160)
        btn.click(analyse, inp, [out, gallery])
    return ui


if __name__ == "__main__":
    build().launch()
