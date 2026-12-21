from pathlib import Path
from time import perf_counter

import duckdb
import joblib
import numpy as np

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.utils.class_weight import compute_class_weight

from amazon_review_sentiment.preprocess import combine_text


con = duckdb.connect()
con.execute("SET memory_limit = '2GB'")

classes = np.array([0, 1, 2])

counts = con.execute("""
    SELECT label, COUNT(*) AS n
    FROM read_parquet('data/samples/reviews_temporal.parquet')
    WHERE split = 'train'
    GROUP BY label
    ORDER BY label
""").fetchall()

class_counts = dict(counts)

if set(class_counts) != {0, 1, 2}:
    raise ValueError("Missing training class")

n = sum(class_counts.values())

weights = {
    k: n / (3 * count)
    for k, count in class_counts.items()
}

vectorizer = HashingVectorizer(
    n_features=2**20,
    ngram_range=(1, 2),
    alternate_sign=True,
    norm="l2",
    dtype=np.float32,
)

model = SGDClassifier(
    loss="log_loss",
    alpha=1e-5,
    random_state=42,
    average=True,
)

start_time = perf_counter()

for epoch in range(3):

    reader = con.execute("""
        SELECT review_headline, review_body, label
        FROM read_parquet('data/samples/reviews_temporal.parquet')
        WHERE split = 'train'
    """).to_arrow_reader(batch_size=50_000)

    for i, batch in enumerate(reader):

        df = batch.to_pandas()

        texts = [
            combine_text(h, b)
            for h, b in zip(
                df["review_headline"],
                df["review_body"]
            )
        ]

        X = vectorizer.transform(texts)
        y = df["label"].to_numpy()

        sample_weights = np.array([
            weights[label] for label in y
        ])

        model.partial_fit(
            X,
            y,
            classes=classes,
            sample_weight=sample_weights
        )

        print(
            f"Epoch {epoch + 1}, "
            f"batch {i + 1}, "
            f"rows {len(y)}",
            flush=True
        )

training_time = perf_counter() - start_time

print(f"Training time: {training_time:.2f} seconds")

Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "vectorizer": vectorizer,
        "model": model,
    },
    "models/temporal/online_sgd.joblib"
)
