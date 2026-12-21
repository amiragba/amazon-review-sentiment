from pathlib import Path

import duckdb

Path("data/samples").mkdir(
    parents=True, exist_ok=True
)

con = duckdb.connect()

con.execute("""
    COPY (
        SELECT * EXCLUDE (split),
            CASE
                WHEN review_date < DATE '2014-01-01'
                    THEN 'train'
                WHEN review_date < DATE '2015-01-01'
                    THEN 'validation'
                ELSE 'test'
            END AS split
        FROM read_parquet('data/samples/reviews.parquet')
    )
    TO 'data/samples/reviews_temporal.parquet'
    (FORMAT PARQUET)
""")

print("Temporal sample saved successfully.")
