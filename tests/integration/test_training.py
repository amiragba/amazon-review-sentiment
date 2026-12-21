import joblib
import numpy as np

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def test_training_and_serialization(tmp_path):

    X = [
        "bad terrible product",
        "awful disappointing product",
        "average ordinary product",
        "acceptable standard product",
        "excellent great product",
        "wonderful amazing product",
    ]

    y = [0, 0, 1, 1, 2, 2]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression()),
    ])

    pipeline.fit(X, y)

    examples = [
        "excellent product",
        "terrible product"
    ]

    original = pipeline.predict_proba(examples)

    model_path = tmp_path / "model.joblib"

    joblib.dump(pipeline, model_path)

    loaded = joblib.load(model_path)

    restored = loaded.predict_proba(examples)

    np.testing.assert_allclose(
        original,
        restored
    )
