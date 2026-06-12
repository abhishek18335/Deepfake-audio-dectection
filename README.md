# Deepfake Audio Detection

Classifies a speech recording as **Genuine (Human)** or **Deepfake (AI-Generated)**
and returns a confidence score. Built for MARS Open Projects 2026 - "Deepfake Audio Detection".

The system turns each clip into a **Wav2Vec2** embedding (a representation from a
model pretrained on thousands of hours of speech) and classifies it with a
logistic-regression head. Pretrained speech embeddings generalise to unseen
voices far better than features or CNNs trained from scratch.

## Results

Trained on FoR's `training` split. The **validation** split is the primary
held-out result; the **testing** split (which deliberately uses synthesis
methods unseen in training) is reported as a harder generalisation stress test.

| Metric | Required | Validation (primary) | Testing (unseen synthesis) |
|---|---|---|---|
| Accuracy | >= 80% | **99.61%** | 69.30% |
| Equal Error Rate (EER) | <= 12% | **0.35%** | 31.71% |
| F1 | >= 80% | **99.61%** | 57.18% |
| Genuine accuracy | >= 75% | **99.50%** | 97.61% |
| Deepfake accuracy | >= 75% | **99.72%** | 40.99% |
| Verification | - | **PASS** | (stress test) |

The validation result clears every threshold. The testing gap reflects the open
challenge of generalising to **unseen synthesis methods** - a known hard problem
in audio anti-spoofing - and is reported transparently rather than hidden.

## Method / pipeline
1. **Preprocess** - load mono 16 kHz, pad/crop to 2 s (`src/spectrogram.py`).
2. **Embed** - run each clip through Wav2Vec2 (`facebook/wav2vec2-base`) and
   mean-pool the last hidden state to a 768-dim vector (`src/wav2vec_features.py`).
3. **Classify** - standardise + logistic regression on the embeddings.
4. **Threshold** - the decision threshold is the Equal Error Rate point on a
   held-out slice of the training data.
5. **Evaluate** - Accuracy, EER, F1, per-class accuracy, confusion matrix
   (`src/metrics.py`).

## Dataset
Fake-or-Real (FoR), Kaggle:
`kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset`. This project
uses the **for-2sec** version (normalised, 2-second clips). Expected layout:
```
for-2seconds/
  training/   real/*.wav   fake/*.wav
  validation/ real/*.wav   fake/*.wav
  testing/    real/*.wav   fake/*.wav
```

## Setup
Python **3.11 or 3.12 recommended** (3.14 is too new for some ML wheels). For a
GPU, install torch first from https://pytorch.org for your CUDA version, then:
```bash
python -m pip install -r requirements.txt
```

## Train (Wav2Vec2)
```bash
# 1) cache embeddings ONCE (GPU; downloads the pretrained model the first time)
python prepare_wav2vec.py --data "PATH/TO/for-2seconds"
# 2) train + evaluate (instant, re-runnable)
python train_w2v.py
```
`train_w2v.py` prints three blocks (internal / validation / testing) and saves
`models/w2v_clf.joblib`, `models/w2v_scaler.joblib`, `models/meta.json`.

The full pipeline is also in **`notebook.ipynb`** (set `DATA_DIR`, Run All).

## Test a new clip
```bash
python predict.py path/to/clip.wav
# -> Prediction : Genuine (Human) / Deepfake (AI-Generated)
# -> Confidence : 99.4%
```

## Web app
```bash
python -m streamlit run app.py
```
Upload a clip -> the screen turns green (Genuine) or red (Deepfake), with the
verdict, confidence, details, waveform and mel-spectrogram.

## Repository
```
notebook.ipynb        # full Wav2Vec2 pipeline, runnable end-to-end
prepare_wav2vec.py    # cache Wav2Vec2 embeddings (GPU)        [MAIN]
train_w2v.py          # train + evaluate the classifier        [MAIN]
predict.py            # classify a new audio file (used by the app)
app.py                # Streamlit web app
src/wav2vec_features.py  # audio -> Wav2Vec2 embedding
src/spectrogram.py    # audio loading + mel-spectrogram (for the app plot)
src/data.py           # reads the FoR folders
src/metrics.py        # accuracy, EER, F1, per-class, confusion matrix
requirements.txt
models/  reports/  cache_w2v/   # created when you run
# (also included: train.py / train_cnn.py / prepare_cache.py / src/cnn.py /
#  src/audio_features.py - the weaker baselines kept for comparison)
```


