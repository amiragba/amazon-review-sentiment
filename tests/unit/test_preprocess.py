import pytest

from amazon_review_sentiment.preprocess import (
    rating_to_sentiment,
    clean_text,
    combine_text,
)


@pytest.mark.parametrize(
    "rating,expected",
    [
        (1, 0),
        (2, 0),
        (3, 1),
        (4, 2),
        (5, 2),
    ]
)
def test_rating_to_sentiment(rating, expected):

    assert rating_to_sentiment(rating) == expected


@pytest.mark.parametrize(
    "rating",
    [0, 6, -1, None, "five", 2.5, True]
)
def test_invalid_rating(rating):

    with pytest.raises(ValueError):
        rating_to_sentiment(rating)


def test_clean_html():

    assert clean_text(
        "<p>Great product!</p>"
    ) == "Great product!"


def test_clean_whitespace():

    assert clean_text(
        "  Great    product  "
    ) == "Great product"


def test_clean_missing():

    assert clean_text(None) == ""


def test_preserve_negation():

    assert clean_text(
        "This is not good"
    ) == "This is not good"


def test_combine_text():

    assert combine_text(
        "Excellent",
        "Very good product"
    ) == "Excellent Very good product"


def test_missing_headline():

    assert combine_text(
        None,
        "Good product"
    ) == "Good product"
