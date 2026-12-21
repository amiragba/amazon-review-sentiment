from pathlib import Path

import amazon_review_sentiment.connect as conn

Path("data/samples").mkdir(
    parents=True, exist_ok=True
)

SAMPLES_DIR = Path("data/samples")

def save_table_parquet(name, sql):
    df = conn.query(sql)
    df.to_parquet(
        SAMPLES_DIR / f"{name}.parquet",
        index=False
    )

    print(f"\n{name}\n", df.head(3))
    return df

## Sampling 1
test_df = save_table_parquet(
    "reviews",
    f"""
    WITH sampled AS (
        SELECT
            review_id,
            customer_id,
            product_id,
            product_category,
            review_date,
            COALESCE(review_headline, '')
                AS review_headline,
            COALESCE(review_body, '')
                AS review_body,
            CASE
                WHEN star_rating <= 2 THEN 0
                WHEN star_rating = 3 THEN 1
                ELSE 2
            END AS label
        FROM amazon_reviews_final.amazon_reviews_parquet
        WHERE star_rating BETWEEN 1 AND 5
          AND review_id IS NOT NULL
          AND customer_id IS NOT NULL
          AND review_date IS NOT NULL
          AND LENGTH(TRIM(
              COALESCE(review_body, '')
          )) > 0
          AND ABS(from_big_endian_64(xxhash64(to_utf8(CAST(review_id AS VARCHAR)))))
              % 10000 < 100
    ),
    dedup AS (
        SELECT *
        , ROW_NUMBER() OVER (
            PARTITION BY review_id
            ORDER BY review_date DESC,
                     review_body,
                     review_headline,
                     customer_id,
                     product_id,
                     product_category,
                     label
        ) AS qualify
        FROM sampled
    ),
    deduplicated AS (
        SELECT *
        FROM dedup
        WHERE qualify=1
    )
    SELECT *,
        CASE
            WHEN ABS(from_big_endian_64(xxhash64(to_utf8(CAST(customer_id AS VARCHAR))))) % 100 < 80
                THEN 'train'
            WHEN ABS(from_big_endian_64(xxhash64(to_utf8(CAST(customer_id AS VARCHAR))))) % 100 < 90
                THEN 'validation'
            ELSE 'test'
        END AS split

    FROM deduplicated
    """
)

## Sampling 2
'''
    --CASE
    --    WHEN review_date < DATE '2014-01-01'
    --        THEN 'train'
    --    WHEN review_date < DATE '2015-01-01'
    --        THEN 'validation'
    --    ELSE 'test'
    -- END AS split
'''
