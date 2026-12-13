"""Gradio demo: is this talking-head clip a deepfake?

Two detectors, each the best model of its experiment, with the exact
preprocessing used in evaluation:
  video - face crops from 16 evenly spaced frames -> EfficientNet-B4
          fine-tuned on Celeb-DF v2 (it scored better than the CLIP head on both test sets)
  audio - first ~4 s at 16 kHz -> frozen XLS-R 300M, one hidden layer,
          mean+std pooled -> logistic regression (trained on ASVspoof 2019 LA)

Each detector's raw score is compared with a demo threshold (DEMO_THRESHOLDS
below). For audio it is the EER point on the cross-dataset test set
(In-the-Wild): the threshold picked on the in-domain validation set flags 92.5%
of real In-the-Wild voices as fake, which makes a poor demo. Choosing a
threshold on a test set is fine for a demo, but it is not part of the
evaluation: the reported EER and AUC do not depend on a threshold. For video
the per-video DFDC scores were not kept, so the Celeb-DF validation threshold
is used.
The overall verdict is "fake" if either detector says fake (max rule); it is a
fixed rule, not a trained fusion model.

Model files live in models/ next to this file. Any that are missing are
downloaded from the Hugging Face model repo in $DEMO_MODEL_REPO. They come
from the Kaggle notebooks' outputs:
  models/audio_lr.joblib   runs/xlsr_lr/model.joblib    (notebook 01)
  models/audio_meta.json   runs/xlsr_lr/meta.json
  models/video_effnet.pt   runs/effnet_b4_s0/model.pt   (notebook 02)
  models/video_meta.json   runs/effnet_b4_s0/meta.json

    python demo/app.py          # from the repo root; notebooks/03_demo.ipynb runs it on Colab
"""
from __future__ import annotations

import json
import os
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
MODEL_FILES = ["audio_lr.joblib", "audio_meta.json", "video_effnet.pt", "video_meta.json"]
VIDEO_FRAMES = 16

# Raw-score thresholds used by the demo: EER points on the cross-dataset test sets.
# None falls back to the validation-set threshold stored in the model's meta.json.
DEMO_THRESHOLDS = {
    "audio": 5.6204,  # In-the-Wild, runs/xlsr_lr/scores_itw.csv: EER 0.2448
    "video": None,    # DFDC scores not kept: Celeb-DF val threshold
}

try:  # ZeroGPU on Hugging Face Spaces: a GPU is attached only while a @spaces.GPU function runs
    import spaces
    gpu = spaces.GPU(duration=30)  # a clip takes a few seconds; short budgets queue faster
    ON_ZEROGPU = True
except ImportError:  # local run: plain function
    def gpu(fn):
        return fn
    ON_ZEROGPU = False


def _fetch_models():
    missing = [f for f in MODEL_FILES if not (MODELS / f).exists()]
    if not missing:
        return
    repo = os.environ.get("DEMO_MODEL_REPO")
    if not repo:
        raise FileNotFoundError(f"missing {missing} in {MODELS}; set DEMO_MODEL_REPO to download them")
    from huggingface_hub import hf_hub_download
    for f in missing:
        hf_hub_download(repo, f, local_dir=MODELS)


def _load() -> dict:
    _fetch_models()
    import joblib
    import timm
    import torch
    from transformers import Wav2Vec2Model

    torch.set_grad_enabled(False)
    dev = "cuda" if ON_ZEROGPU or torch.cuda.is_available() else "cpu"
    a_meta = json.loads((MODELS / "audio_meta.json").read_text())
    v_meta = json.loads((MODELS / "video_meta.json").read_text())
    v_model = timm.create_model(v_meta["head"], pretrained=False, num_classes=1)
    v_model.load_state_dict(torch.load(MODELS / "video_effnet.pt", map_location="cpu"))
    return dict(
        dev=dev,
        a_head=joblib.load(MODELS / "audio_lr.joblib")["clf"], a_meta=a_meta,
        a_model=Wav2Vec2Model.from_pretrained(a_meta["model_id"]).eval().to(dev),
        v_model=v_model.eval().to(dev), v_meta=v_meta,
    )


M = _load()  # at import time, as ZeroGPU requires


def threshold(key: str, meta: dict) -> float:
    t = DEMO_THRESHOLDS[key]
    return float(meta["val_eer_threshold"] if t is None else t)


def speech_start(x: np.ndarray, sr: int = 16000) -> int:
    """Sample index where speech starts: the first 100 ms window whose level is within
    10 dB of the clip's speech level (its 95th-percentile window), minus 0.1 s of margin."""
    hop = sr // 40                                             # 25 ms frames
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    if len(frames) < 8:
        return 0
    power = np.convolve((frames ** 2).mean(1), np.ones(4) / 4, mode="valid")  # 100 ms windows
    db = 10 * np.log10(power + 1e-10)
    loud = np.flatnonzero(db > max(np.percentile(db, 95) - 10, -50))
    return 0 if len(loud) == 0 else max(0, int(loud[0]) * hop - sr // 10)


def prepare_audio(wav_path: str) -> np.ndarray:
    """The evaluation input (first ~4 s, see audio/io.py), taken from where speech starts.
    Phone clips often open with a second or two of background noise, which ASVspoof-trained
    models score as fake; the test sets' clips start with speech."""
    import soundfile as sf
    x, sr = sf.read(wav_path, dtype="float32")
    trimmed = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(trimmed, x[speech_start(x, sr):], sr)
    x = load_wave(trimmed)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def prepare_video(video_path: str):
    """Face crops -> (normalised N x 3 x S x S array, first crops for display), or (None, [])."""
    import cv2
    from PIL import Image
    from torchvision import transforms as T

    faces = crop_faces(video_path, VIDEO_FRAMES)
    if not faces:
        return None, []
    imgs = []
    for _, f in faces:  # JPEG round trip, as the training crops were stored as JPEG
        f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
        imgs.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    size = M["v_meta"]["input_size"]
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(),  # eval transform of effnet_baseline
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return np.stack([tf(i).numpy() for i in imgs]), imgs[:8]


@gpu
def infer(wave, crops):
    """Raw scores (higher = more fake) for whichever inputs are given."""
    import torch
    torch.set_grad_enabled(False)  # grad mode is per thread, and Gradio calls this from a worker thread
    dev, out = M["dev"], {}
    if crops is not None:
        out["video"] = float(M["v_model"](torch.from_numpy(crops).to(dev)).float().mean())
    if wave is not None:
        hs = M["a_model"](torch.from_numpy(wave)[None].to(dev), output_hidden_states=True).hidden_states
        h = hs[M["a_meta"]["layer"]][0].float()                      # T, D
        feat = torch.cat([h.mean(0), h.std(0)]).cpu().numpy()[None]  # same pooling as training
        out["audio"] = float(M["a_head"].decision_function(feat.astype(np.float16).astype(np.float32))[0])
    return out


def extract_audio(video_path: str) -> str | None:
    wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-vn",
                        "-ac", "1", "-ar", "16000", wav], capture_output=True)
    return wav if r.returncode == 0 and Path(wav).stat().st_size > 1000 else None


def analyse(video_path):
    if not video_path:
        return "Upload a video first.", []
    crops, faces = prepare_video(video_path)
    wav = extract_audio(video_path)
    scores = infer(prepare_audio(wav) if wav else None, crops)
    rows, fakes = [], []
    for key, label, meta, missing in [("video", "Video (face frames)", M["v_meta"], "no face found"),
                                      ("audio", "Audio (voice)", M["a_meta"], "no audio track")]:
        if key not in scores:
            rows.append((label, missing, "-", "-"))
            continue
        thr = threshold(key, meta)
        fakes.append(scores[key] > thr)
        rows.append((label, f"{scores[key]:+.2f}", f"{thr:+.2f}", "FAKE" if fakes[-1] else "real"))
    if fakes:
        rows.append(("Overall (max rule)", "", "", "FAKE" if any(fakes) else "real"))
    table = "| Detector | Raw score | Threshold | Verdict |\n|---|---|---|---|\n" + \
        "\n".join(f"| {a} | {b} | {c} | **{d}** |" for a, b, c, d in rows)
    return table, faces


def build():
    import gradio as gr
    with gr.Blocks(title="Audio-visual deepfake detection") as ui:
        gr.Markdown(
            "# Audio-visual deepfake detection\n"
            "Upload a short talking-head video. Two detectors score it: one on face frames, "
            "one on the voice. A raw score above the detector's threshold means fake; scores are "
            "**not probabilities**. The audio threshold is the equal-error point on In-the-Wild; "
            "the video threshold is the equal-error point on Celeb-DF validation. A research demo, "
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
