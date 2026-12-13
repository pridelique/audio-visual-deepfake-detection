# Audio-visual deepfake detection on unseen data

Deepfake detectors often work well on the dataset they were trained on and fail on new data. This project
asks a simple question: can a large pre-trained model, kept frozen, with only a small classifier on top,
detect deepfakes from a dataset it has never seen better than a standard detector?

It tests the idea on two signals: the voice and the face. Every model is trained on one dataset and tested
on a different one.

**[Full report with charts](https://pridelique.github.io/audio-visual-deepfake-detection/)** ·
**[Try the demo on Colab](https://colab.research.google.com/github/pridelique/audio-visual-deepfake-detection/blob/main/notebooks/03_demo.ipynb)**

![The demo app on a real clip and a fake clip](docs/media/demo.gif)

*The demo app on two clips. Real: NASA astronaut Scott Kelly (NASA, public domain). Fake: a Google Veo 3 video
(public domain, via Wikimedia Commons) with its voice replaced by Windows text-to-speech. Only the voice detector
catches the fake: the face detector was trained on face swaps, not on fully generated video.*

## Results

EER (equal error rate) is the error rate when the detector misses as many fakes as it wrongly flags real
clips. Lower is better. AUC measures how well the detector ranks fakes above real clips, from 0.5 (guessing)
to 1.0 (perfect). Higher is better. The numbers in brackets are 95% confidence intervals.

| Test set | Model | EER (lower is better) | AUC (higher is better) |
|---|---|---|---|
| In-the-Wild (voice, new dataset) | AASIST, pre-trained (baseline) | 0.430 [0.425, 0.436] | 0.601 [0.595, 0.607] |
| | **XLS-R + small classifier (ours)** | **0.245** [0.240, 0.249] | **0.832** [0.828, 0.837] |
| Celeb-DF v2 test (face, same dataset) | **EfficientNet-B4, fine-tuned (baseline)** | **0.028** [0.015, 0.044] | **0.997** [0.994, 0.999] |
| | CLIP + small classifier (ours) | 0.124 [0.091, 0.147] | 0.947 [0.929, 0.965] |
| DFDC sample (face, new dataset) | EfficientNet-B4, fine-tuned (baseline) | 0.351 [0.288, 0.406] | 0.694 [0.636, 0.755] |
| | CLIP + small classifier (ours) | 0.387 [0.325, 0.455] | 0.663 [0.600, 0.721] |

- **Voice: our detector wins.** Trained only on ASVspoof 2019, it makes 43% fewer errors than AASIST on
  In-the-Wild, and the confidence intervals do not overlap. AASIST gets exactly its published score on its own
  test set (EER 0.0083), which shows that the test setup is correct.
- **Face: our detector does not win.** The fine-tuned EfficientNet-B4 is much better on Celeb-DF. On DFDC the
  two models are not clearly different, because 400 test videos are too few to separate them.
- **The decision threshold does not carry over.** A threshold chosen on ASVspoof labels 92.5% of real
  In-the-Wild voices as fake, even though the ranking (AUC 0.83) still works. This is why the main results use
  EER and AUC, which do not depend on one fixed threshold.

### Confusion matrices

Each row counts how many real and fake clips a detector called correctly and wrongly. On data like their
training data, both kinds of detector are very accurate. On a dataset they have never seen, every detector makes
more mistakes; in the paper that introduced In-the-Wild, many well-known detectors had error rates above 30%. The
frozen XLS-R model holds up much better than the baseline.

| Test | Detector | Real called real | Fake called fake | Accuracy |
|---|---|---|---|---|
| ASVspoof 2019 (known data) | AASIST | 7,294 of 7,355 | 63,352 of 63,882 | 0.99 |
| Celeb-DF v2 (known data) | EfficientNet-B4 | 173 of 178 | 330 of 340 | 0.97 |
| In-the-Wild (new data) | AASIST, baseline | 11,375 of 19,963 | 6,732 of 11,816 | 0.57 |
| In-the-Wild (new data) | **XLS-R + classifier, ours** | **15,077** of 19,963 | **8,924** of 11,816 | **0.76** |

All use the threshold where the detector misses as many fakes as it wrongly flags real clips. The
[report](https://pridelique.github.io/audio-visual-deepfake-detection/) shows them as coloured grids.

## How the tests were kept fair

- **Fixed data splits.** Each split file has a fingerprint (a SHA-256 hash), and every notebook checks it before
  training. On Celeb-DF, no person appears in both the training and the validation set.
- **Choices made on validation data only.** Every setting (which model layer, how much regularisation, which
  training epoch, which threshold) is picked by the lowest validation error. The rule is written in the
  notebook before it runs. The test sets are never used to choose anything.
- **For the voice model, the validation set uses attack types that are not in the training data**
  (ASVspoof attacks A07 to A15, A17 and A18), so the choice rewards models that handle new attacks.
- **One script scores everything.** `eval.py` checks that each model scored exactly the clips in the split, then
  saves one result file per model and test set in `results/rows/`.
- **Confidence intervals** come from bootstrapping: the test set is resampled 1,000 times, keeping the number of
  real and fake clips the same each time.

## What is in this repository

| Path | Contents |
|---|---|
| `notebooks/01_audio_detection.ipynb` | Voice experiment on Kaggle, with all its outputs: data splits, AASIST baseline, XLS-R features, classifiers, evaluation |
| `notebooks/02_video_detection.ipynb` | Face experiment on Kaggle, with all its outputs: face crops, CLIP classifier, EfficientNet-B4, evaluation |
| `notebooks/03_demo.ipynb` | Demo app on Colab |
| `audio/`, `video/`, `common/` | Code for data, features, training and metrics |
| `eval.py` | The one script that scores every model |
| `results/` | Result files, per-clip scores on In-the-Wild, and training details |
| `report/build_report.py` | Builds the report page in `docs/` from `results/` |
| `demo/` | Demo app; model weights are on the [Hugging Face Hub](https://huggingface.co/pridelique/audio-visual-deepfake-detection) |

To repeat an experiment, open its notebook on Kaggle with a GPU and Internet access turned on, and run all
cells. [DATASETS.md](DATASETS.md) explains how to get each dataset. The tests run with `python -m pytest`.

## Limitations

- This is a research project, not a forensic tool. The scores are not probabilities.
- The face results come from one training run, and the test sets are small (the Celeb-DF validation set has 78
  fake videos; the DFDC sample has 400 videos).
- The demo sets its voice threshold on In-the-Wild data and skips background noise before the speech starts.
  This only affects the demo; the results above do not depend on it.
- FaceForensics++ and FakeAVCeleb were requested but did not arrive in time.
- Both detectors call a fully AI-generated video from Google Veo 3, with its own AI voice, real. Newer
  generators are outside what the 2019-era training data covers.

## Future work

- **Lip-sync check:** detect videos where the face and the voice each look real but do not match, using
  SyncNet and a small classifier trained on FakeAVCeleb.
- **Combined decision:** learn how to weigh the face, voice and lip-sync scores together, and measure how much
  each one adds.
- **Thresholds for new data:** adjust the threshold using a small sample of unlabelled clips from the new source.

## References

ASVspoof 2019 (Todisco et al., Interspeech 2019) · In-the-Wild (Müller et al., Interspeech 2022) ·
AASIST (Jung et al., ICASSP 2022) · XLS-R (Babu et al., Interspeech 2022) · Celeb-DF (Li et al., CVPR 2020) ·
DFDC (Dolhansky et al., 2020) · CLIP (Radford et al., ICML 2021) · UnivFD (Ojha et al., CVPR 2023) ·
EfficientNet (Tan and Le, ICML 2019)

All datasets are used under their non-commercial research licences. No video, audio or frames from any
dataset are published in this repository.
