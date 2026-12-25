# Sentiment Analysis API

![CI](https://github.com/ajityadav99/sentiment-analysis-api/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-555)

A REST API that labels English text as positive or negative with DistilBERT, a small transformer. It runs on an ordinary CPU through ONNX Runtime, **without PyTorch**. The project also asks whether the transformer is worth using over a much simpler model.

The model is pretrained; I did not train it. My work is the comparison, the bias check, the serving code and the tests.

## Is the transformer worth it?

The baseline is TF-IDF with logistic regression, trained on the same 67,349 movie-review phrases (SST-2) that DistilBERT was fine-tuned on.

| Test set | Texts | Baseline | DistilBERT |
|---|---|---|---|
| Movie reviews (SST-2) | 872 | 82.8% | **89.7%** |
| IMDb | 997 | 83.4% | **92.9%** |
| Amazon products | 990 | 80.8% | **92.6%** |
| Yelp restaurants | 996 | 80.4% | **92.3%** |
| *All texts containing a negation ("not", "never")* | 890 | 73.5% | **87.8%** |
| Typical time per text | | **about 1 ms** | about 17 ms |
| Model size | | **2.5 MB** | 67.6 MB |

![Accuracy](reports/figures/accuracy.png)

**Yes, for most uses.** It makes roughly 40% to 60% fewer mistakes, and the gap is widest on negation. It costs about 15 times more time per text, so the baseline still makes sense for very large volumes. Times are from one laptop and will differ elsewhere.

## Knowing when to doubt it

Each answer has an `uncertain` flag, set when confidence is below 90%. Only 3.5% of test texts were flagged, but the model was right on just 47% of those, no better than guessing. On the rest it was right 93.6% of the time. Flagged texts should go to a person.

## A bias you should know about

The sentence "This film was made in ..." is neutral. The model's positive score for it changes from 99.9% to 1.2% depending on the country named:

![Country bias](reports/figures/country_probe.png)

These scores are also very confident, so the `uncertain` flag does not catch them. **Do not use this model to judge people, places or news.** It suits clear opinions, such as product reviews.

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app        # downloads the model on first start (68 MB, checksum-verified)
```

Or with Docker, where the model is built into the image:

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/sample_request.json
```

```json
{"label": "positive", "confidence": 0.9934, "uncertain": false, "truncated": false}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Is the model loaded? |
| `POST /predict` | One text, up to 5,000 characters |
| `POST /predict/batch` | Up to 64 texts |
| `GET /docs` | Interactive documentation |

Tests and the full comparison:

```bash
pip install -r requirements-dev.txt
pytest
python -m src.benchmark
```

## Design choices

- **Batches are scored one text at a time.** This compressed model adapts its rounding to each batch, so a shared batch could change a text's score depending on its neighbours. A test checks that batch and single results match.
- **Long texts are flagged, not silently cut.** The model reads at most 512 tokens; `truncated` says when the end was ignored.
- **Downloads are pinned** to an exact version and checked by SHA-256.

## Limitations

- English only, with no "neutral" label.
- The IMDb, Amazon and Yelp sentences were chosen by their authors to be clearly positive or negative. Real text is more mixed, so expect lower accuracy.
- The country check uses one sentence and 16 countries. It shows the bias exists; it does not measure it fully.

## Sources

- Model: [distilbert-base-uncased-finetuned-sst-2-english](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) (Apache 2.0), in the [ONNX version by Xenova](https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english).
- Data: [SST-2](https://nlp.stanford.edu/sentiment/) (Socher et al., 2013) and [Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) (Kotzias et al., 2015).

The code is under the MIT License.
