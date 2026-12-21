import joblib
import mlflow
import pandas as pd

from sklearn.metrics import classification_report

from amazon_review_sentiment.preprocess import combine_text
from amazon_review_sentiment.train import compute_metrics


df = pd.read_parquet("data/samples/reviews_temporal.parquet")

val_df = df[df["split"] == "validation"]

texts = [
    combine_text(h, b)
    for h, b in zip(
        val_df["review_headline"],
        val_df["review_body"]
    )
]

y_val = val_df["label"]

artifact = joblib.load("models/temporal/online_sgd.joblib")

vectorizer = artifact["vectorizer"]
model = artifact["model"]

X_val = vectorizer.transform(texts)

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)

metrics = compute_metrics(
    y_val,
    predictions,
    probabilities
)

metrics["training_time_seconds"] = 18.13

print("\nModel: online_sgd")

print(classification_report(
    y_val,
    predictions,
    labels=[0, 1, 2],
    target_names=["Negative", "Neutral", "Positive"],
    zero_division=0
))

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("amazon-review-sentiment-temporal")

with mlflow.start_run(run_name="online_sgd"):
    mlflow.log_param("model", "online_sgd")
    mlflow.log_param(
        "n_train",
        int((df["split"] == "train").sum())
    )
    mlflow.log_param("n_validation", len(y_val))
    mlflow.log_param("epochs", 3)
    mlflow.log_param("batch_size", 50000)
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(
        "models/temporal/online_sgd.joblib",
        artifact_path="model"
    )

results_df = pd.read_csv("reports/model_comparison_temporal.csv")

results_df = results_df[
    results_df["model"] != "online_sgd"
]

results_df = pd.concat(
    [
        results_df,
        pd.DataFrame([
            {"model": "online_sgd", **metrics}
        ])
    ],
    ignore_index=True
)

results_df = results_df.sort_values(
    "macro_f1",
    ascending=False
)

results_df.to_csv(
    "reports/model_comparison_temporal.csv",
    index=False
)

print(results_df)
