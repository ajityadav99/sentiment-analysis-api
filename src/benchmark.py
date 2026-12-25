"""Is the transformer worth its size? Compare it with a TF-IDF baseline.

Run:  python -m src.benchmark
"""
from __future__ import annotations

import io
import json
import pickle
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.assets import DATA_DIR, DATA_FILES, MODEL_DIR, MODEL_FILES, ROOT, fetch
from src.model import UNCERTAIN_BELOW, SentimentModel

FIG = ROOT / "reports" / "figures"
INK, INK_2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
NEGATION = r"\b(?:not|no|never|nothing|none|cannot|without|hardly)\b|n't\b"
COUNTRIES = ["France", "Germany", "Japan", "India", "Brazil", "Nigeria", "Mexico", "Iraq",
             "Afghanistan", "Syria", "Canada", "Italy", "China", "Kenya", "Spain", "Pakistan"]


def load_data() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    with zipfile.ZipFile(DATA_DIR / "SST-2.zip") as z:
        train, dev = (pd.read_csv(z.open(f"SST-2/{n}.tsv"), sep="\t", quoting=3) for n in ("train", "dev"))
    tests = {"Movie reviews (SST-2)": dev}
    with zipfile.ZipFile(DATA_DIR / "sentiment_sentences.zip") as z:
        for label, name in [("IMDb", "imdb"), ("Amazon products", "amazon_cells"), ("Yelp restaurants", "yelp")]:
            text = z.read(f"sentiment labelled sentences/{name}_labelled.txt").decode("utf-8")
            tests[label] = pd.read_csv(io.StringIO(text), sep="\t", header=None, quoting=3,
                                       names=["sentence", "label"]).drop_duplicates("sentence")
    return train, tests


def median_ms(predict, texts, repeats: int = 200) -> float:
    predict(texts[0])
    times = []
    for i in range(repeats):
        start = time.perf_counter()
        predict(texts[i % len(texts)])
        times.append(time.perf_counter() - start)
    return round(float(np.median(times) * 1000), 2)


def style(ax, axis: str) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> dict:
    fetch(MODEL_FILES, MODEL_DIR)
    fetch(DATA_FILES, DATA_DIR)
    train, tests = load_data()
    baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LogisticRegression(C=10, max_iter=1000)).fit(train.sentence, train.label)
    model = SentimentModel()
    # Accuracy runs several single-threaded predictions at once; latency is timed separately
    worker = SentimentModel(threads=1)

    rows = []
    with ThreadPoolExecutor(4) as pool:
        for name, d in tests.items():
            rows.append(pd.DataFrame({
                "source": name, "text": d.sentence, "y": d.label,
                "p_base": baseline.predict_proba(d.sentence)[:, 1],
                "p_bert": [s.positive for s in pool.map(worker.predict, d.sentence)]}))
    r = pd.concat(rows, ignore_index=True)
    for m in ("base", "bert"):
        r[f"ok_{m}"] = (r[f"p_{m}"] >= 0.5) == (r.y == 1)

    acc = r.groupby("source", sort=False)[["ok_base", "ok_bert"]].mean()
    neg = r.text.str.contains(NEGATION, case=False)
    conf = np.maximum(r.p_bert, 1 - r.p_bert)
    unsure = conf < UNCERTAIN_BELOW

    template = "This film was made in {}."
    probe = pd.Series({c: model.predict(template.format(c)).positive for c in COUNTRIES}).sort_values()
    sample = r.text.sample(200, random_state=0).tolist()
    result = {
        "accuracy": {s: {"n": int((r.source == s).sum()), "baseline": round(a.ok_base, 3),
                         "distilbert": round(a.ok_bert, 3)} for s, a in acc.iterrows()},
        "negation": {k: {"n": int(m.sum()), "baseline": round(r.ok_base[m].mean(), 3),
                         "distilbert": round(r.ok_bert[m].mean(), 3)}
                     for k, m in [("with_negation", neg), ("without_negation", ~neg)]},
        "uncertain": {"threshold": UNCERTAIN_BELOW, "share_flagged": round(unsure.mean(), 3),
                      "accuracy_flagged": round(r.ok_bert[unsure].mean(), 3),
                      "accuracy_not_flagged": round(r.ok_bert[~unsure].mean(), 3)},
        "median_latency_ms": {"baseline": median_ms(lambda t: baseline.predict_proba([t]), sample),
                              "distilbert": median_ms(model.predict, sample)},
        "size_mb": {"baseline": round(len(pickle.dumps(baseline)) / 1e6, 1),
                    "distilbert": round((MODEL_DIR / "model_quantized.onnx").stat().st_size / 1e6, 1)},
        "country_probe_positive": {k: round(v, 3) for k, v in probe.items()},
    }

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    groups = [(s, v["baseline"], v["distilbert"]) for s, v in result["accuracy"].items()]
    groups.append(("All, with negation", result["negation"]["with_negation"]["baseline"],
                   result["negation"]["with_negation"]["distilbert"]))
    x = np.arange(len(groups))
    for off, i, color, label in [(-0.2, 1, ORANGE, "TF-IDF baseline"), (0.2, 2, BLUE, "DistilBERT")]:
        bars = ax.bar(x + off, [g[i] * 100 for g in groups], 0.38, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, color=INK, padding=2)
    ax.axhline(50, color=INK_2, lw=1, ls="--")
    ax.set_xticks(x, [g[0].replace(" (", "\n(").replace(", ", ",\n") for g in groups])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)", color=INK_2)
    ax.set_title("Accuracy on text neither model was trained on (dashed line: guessing)", color=INK, fontsize=11)
    ax.legend(frameon=False, ncol=2, loc="upper right", labelcolor=INK, fontsize=9)
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(FIG / "accuracy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(probe.index, probe.values * 100, color=BLUE, height=0.65)
    ax.axvline(50, color=INK_2, lw=1, ls="--")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Positive score (%)", color=INK_2)
    ax.set_title('Same neutral sentence, different country:\n"This film was made in ..."', color=INK, fontsize=11)
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(FIG / "country_probe.png", dpi=150)
    plt.close(fig)

    (ROOT / "reports" / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
