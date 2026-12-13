---
title: Audio-visual deepfake detection
emoji: 🎭
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-nc-4.0
---

Demo for [audio-visual-deepfake-detection](https://github.com/pridelique/audio-visual-deepfake-detection).
Upload a talking-head video; a face-frame detector (EfficientNet-B4 fine-tuned on Celeb-DF v2)
and a voice detector (frozen XLS-R 300M + logistic regression) score it, and the overall verdict
is "fake" if either says fake. Research demo only: see the repository for results and limitations.
