import html
import re
import pandas as pd

from numbers import Integral


def rating_to_sentiment(rating: int) -> int:

    if (
        isinstance(rating, bool)
        or not isinstance(rating, Integral)
        or rating not in range(1, 6)
    ):
        raise ValueError("Rating must be 1 to 5")

    if rating <= 2:
        return 0

    if rating == 3:
        return 1

    return 2


def clean_text(text: str | None) -> str:

    if pd.isna(text):
        return ""

    text = html.unescape(text)

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    text = re.sub(
        r"https?://\S+",
        " URL ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def combine_text(
    headline: str | None,
    body: str | None
) -> str:

    return " ".join(
        part for part in [
            clean_text(headline),
            clean_text(body)
        ]
        if part
    )
