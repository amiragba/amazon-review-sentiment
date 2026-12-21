from pathlib import Path
from time import perf_counter

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from lightgbm import LGBMClassifier

from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    log_loss,
)

from amazon_review_sentiment.preprocess import combine_text


def make_vectorizer():

    return TfidfVectorizer(
        max_features=100_000,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.98,
        sublinear_tf=True,
        dtype=np.float32,
    )


def build_models():

    return {
        "dummy": DummyClassifier(
            strategy="most_frequent"
        ),

        "naive_bayes": Pipeline([
            ("tfidf", make_vectorizer()),
            ("classifier", MultinomialNB(
                alpha=0.5
            )),
        ]),

        "logistic_regression": Pipeline([
            ("tfidf", make_vectorizer()),
            ("classifier", LogisticRegression(
                C=1.0,
                max_iter=500,
                class_weight="balanced",
            )),
        ]),

        "lightgbm": Pipeline([
            ("tfidf", make_vectorizer()),
            ("svd", TruncatedSVD(
                n_components=100,
                random_state=42
            )),
            ("classifier", LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                random_state=42,
                n_jobs=4,
                verbosity=-1,
            )),
        ]),
    }


def compute_metrics(y_true, y_pred, probabilities):

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "macro_f1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0,
        ),
        "log_loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1, 2],
        ),
    }


def train():

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    df = pd.read_parquet(
        "data/samples/reviews_temporal.parquet"
    )

    df["text"] = [
        combine_text(h, b)
        for h, b in zip(
            df["review_headline"],
            df["review_body"]
        )
    ]

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]

    X_train = train_df["text"]
    y_train = train_df["label"]

    X_val = val_df["text"]
    y_val = val_df["label"]

    if set(y_train.unique()) != {0, 1, 2}:
        raise ValueError("Missing training class")

    if set(y_val.unique()) != {0, 1, 2}:
        raise ValueError("Missing validation class")

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        "amazon-review-sentiment-temporal"
    )

    results = []

    for name, model in build_models().items():

        with mlflow.start_run(run_name=name):

            print(f"\nTraining: {name}", flush=True)

            start_time = perf_counter()

            model.fit(X_train, y_train)

            training_time = perf_counter() - start_time

            predictions = model.predict(X_val)
            probabilities = model.predict_proba(X_val)

            metrics = compute_metrics(
                y_val,
                predictions,
                probabilities
            )

            metrics["training_time_seconds"] = training_time

            mlflow.log_param("model", name)
            mlflow.log_param("n_train", len(y_train))
            mlflow.log_param("n_validation", len(y_val))

            mlflow.log_metrics(metrics)

            model_path = f"models/temporal/{name}.joblib"

            joblib.dump(model, model_path)

            mlflow.log_artifact(
                model_path,
                artifact_path="model"
            )

            print(f"\nModel: {name}")
            print(f"Training time: {training_time:.2f} seconds")

            print(classification_report(
                y_val,
                predictions,
                labels=[0, 1, 2],
                target_names=[
                    "Negative",
                    "Neutral",
                    "Positive"
                ],
                zero_division=0,
            ))

            results.append({
                "model": name,
                **metrics
            })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "macro_f1",
        ascending=False
    )

    results_df.to_csv(
        "reports/model_comparison_temporal.csv",
        index=False
    )

    print(results_df)


if __name__ == "__main__":
    train()
