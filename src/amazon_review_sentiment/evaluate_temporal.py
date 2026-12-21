import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    cohen_kappa_score,
    roc_auc_score,
)

from amazon_review_sentiment.preprocess import combine_text
from amazon_review_sentiment.train import compute_metrics


def evaluate(model_name):

    Path("reports/temporal/figures").mkdir(
        parents=True, exist_ok=True
    )

    df = pd.read_parquet(
        "data/samples/reviews_temporal.parquet",
        filters=[("split", "=", "test")]
    )

    texts = [
        combine_text(h, b)
        for h, b in zip(
            df["review_headline"],
            df["review_body"]
        )
    ]

    y = df["label"].to_numpy()

    if model_name == "distilbert":

        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            "models/temporal/distilbert"
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            "models/temporal/distilbert"
        )

        device = (
            "cuda" if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        model.to(device).eval()

        batches = []

        with torch.inference_mode():

            for i in range(0, len(texts), 32):

                inputs = tokenizer(
                    texts[i:i + 32],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(device)

                logits = model(**inputs).logits

                batches.append(
                    logits.softmax(dim=-1)
                    .cpu().numpy()
                )

        probabilities = np.concatenate(batches)
        predictions = probabilities.argmax(axis=1)

    elif model_name == "online_sgd":

        artifact = joblib.load(
            "models/temporal/online_sgd.joblib"
        )

        X = artifact["vectorizer"].transform(texts)
        model = artifact["model"]

        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

    else:

        model = joblib.load(
            f"models/temporal/{model_name}.joblib"
        )

        predictions = model.predict(texts)
        probabilities = model.predict_proba(texts)

    metrics = compute_metrics(
        y, predictions, probabilities
    )

    metrics["quadratic_kappa"] = cohen_kappa_score(
        y, predictions, weights="quadratic"
    )

    if set(y) == {0, 1, 2}:

        metrics["macro_roc_auc"] = roc_auc_score(
            y,
            probabilities,
            multi_class="ovr",
            average="macro",
        )

    print(classification_report(
        y,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "Negative",
            "Neutral",
            "Positive"
        ],
        zero_division=0,
    ))

    print(metrics)

    # Save per-class metrics for the final report
    report = classification_report(
        y,
        predictions,
        labels=[0, 1, 2],
        target_names=[
            "Negative",
            "Neutral",
            "Positive"
        ],
        zero_division=0,
        output_dict=True,
    )

    pd.DataFrame(report).transpose().to_csv(
        f"reports/temporal/{model_name}_classification_report.csv"
    )

    with open(
        f"reports/temporal/{model_name}_test_metrics.json",
        "w"
    ) as f:
        json.dump(metrics, f, indent=2)

    ConfusionMatrixDisplay.from_predictions(
        y,
        predictions,
        labels=[0, 1, 2],
        display_labels=[
            "Negative",
            "Neutral",
            "Positive"
        ],
        normalize="true",
        cmap="Blues",
    )

    plt.tight_layout()

    plt.savefig(
        f"reports/temporal/figures/{model_name}_confusion.png",
        dpi=150
    )

    plt.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True
    )

    args = parser.parse_args()

    evaluate(args.model)
