# TweetSenseAI — Twitter Sentiment Analysis (BiLSTM)

Deep Learning semester project, **Part B**: a Bidirectional LSTM that classifies tweets as **Negative / Neutral / Positive**, with a live demo that runs entirely in the browser (no server).

- **GitHub:** https://github.com/itzsaad54/TweetsenseAI
- **Live demo:** https://YOUR-PROJECT.vercel.app
- **Report:** [docs/TweetSenseAI_Report.docx](docs/TweetSenseAI_Report.docx) · **Presentation:** [docs/TweetSenseAI_Presentation.pptx](docs/TweetSenseAI_Presentation.pptx)
- **Video:** https://www.youtube.com/shorts/6LB_uYwg8kw · **LinkedIn:** _add link_

## Dataset
Twitter Entity Sentiment Analysis (`twitter_training.csv` + `twitter_validation.csv`). The "Irrelevant" class and 4,455 duplicate tweets were removed → **54,492 tweets**, split 85/15 (stratified) into 46,318 train / 8,174 validation with zero overlap.

## Model
`Embedding(10000, 64) → BiLSTM(48 + 48) → Dropout(0.6) → Dense(32, ReLU) → Dropout(0.6) → Dense(3, softmax)` · 686,595 parameters · max length 50 · Keras Tokenizer (10,000 words + `<OOV>`) fitted on the training split only.
Preprocessing: lowercase, remove URLs, `@mentions`, `#hashtags` and all non-letters.

## Results (8,174 held-out validation tweets)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.833 | 0.871 | 0.852 | 3,035 |
| Neutral | 0.820 | 0.785 | 0.802 | 2,452 |
| Positive | 0.816 | 0.805 | 0.810 | 2,687 |

Accuracy **82.4%**, macro F1 **0.821**. A basic-RNN baseline trained on the same data stayed near 39% (see `model/training_curves.png`).

## Structure
```
index.html, script.js        web demo (pure JS forward pass of the BiLSTM, no TensorFlow.js)
TweetSenseAI_Training.ipynb  training notebook (data cleaning, LSTM vs RNN, evaluation, export)
docs/                        project report (.docx) and presentation (.pptx)
model/                       tweetsense_lstm.h5, tokenizer.pkl, config.json (trained model)
                             model-data.js, weights.bin, model.json, vocab.json, metrics.json (browser-ready export)
                             training_curves.png, confusion_lstm.png
```

## Run locally
Double-click `index.html`, or run `python -m http.server` and open http://localhost:8000.

## Deploy (GitHub → Vercel)
Static site: no build step, no dependencies. Push this folder's contents to GitHub, then on https://vercel.com/new import the repo, keep *Framework Preset = Other*, leave Build/Output empty, and click **Deploy**.
