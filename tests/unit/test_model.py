import numpy as np

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def test_model_probabilities():

    X = [
        "terrible bad product",
        "awful poor quality",
        "average ordinary product",
        "acceptable nothing special",
        "excellent great product",
        "amazing wonderful quality",
    ]

    y = [0, 0, 1, 1, 2, 2]

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression()),
    ])

    model.fit(X, y)

    probabilities = model.predict_proba([
        "great quality",
        "terrible product"
    ])

    assert probabilities.shape == (2, 3)

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(2)
    )
