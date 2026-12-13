# Datasets

## Used in the results

| Dataset | Used for | Access | Source |
|---|---|---|---|
| ASVspoof 2019 LA | Audio: training, validation (held-out attacks), in-domain check | Open | [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336); notebook 01 reads the Kaggle mirror `awsaf49/asvpoof-2019-dataset` |
| In-the-Wild | Audio: cross-dataset test | Open | [deepfake-total.com](https://deepfake-total.com/in_the_wild) |
| Celeb-DF v2 | Video: training, validation, in-domain test | Request form | [yuezunli/celeb-deepfakeforensics](https://github.com/yuezunli/celeb-deepfakeforensics) |
| DFDC (400 labelled sample videos) | Video: cross-dataset test | Kaggle competition rules | [Kaggle](https://www.kaggle.com/c/deepfake-detection-challenge/data) |

## Planned, not used yet

| Dataset | Planned use | Access | Source |
|---|---|---|---|
| FaceForensics++ (c23) | Video training | Request form | [ondyari/FaceForensics](https://github.com/ondyari/FaceForensics) |
| FakeAVCeleb | Lip-sync detector, fusion, ablation | Request form | [DASH-Lab/FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) |
| LAV-DF | Second audio-visual test set | See repo | [ControlNet/LAV-DF](https://github.com/ControlNet/LAV-DF) |

## Rules

- Datasets are used for non-commercial research only, under each dataset's licence.
- No original video, audio or frames from any dataset are committed or uploaded anywhere. The repository holds code, split lists, scores and results only.
- Download links issued after an access request stay private. Notebooks read them from Kaggle secrets, and the link is redacted from saved notebook outputs.
- Trained weights are published only where the dataset's terms allow it.
