import time
from pathlib import Path

import boto3
import pandas as pd

client = boto3.client("athena", region_name="us-east-1")

queries = {
    "exact": """
        SELECT COUNT(DISTINCT customer_id) AS cardinality
        FROM amazon_reviews_final.amazon_reviews_parquet
    """,
    "approximate": """
        SELECT APPROX_DISTINCT(customer_id) AS cardinality
        FROM amazon_reviews_final.amazon_reviews_parquet
    """,
}

results = []

for trial in range(1, 4):
    for method, sql in queries.items():
        print(f"Trial {trial}: {method}", flush=True)

        response = client.start_query_execution(
            QueryString=sql,
            QueryExecutionContext={"Database": "amazon_reviews_final"},
            ResultConfiguration={
                "OutputLocation": "s3://amazon-reviews-amira-2/athena-results/"
            },
            ResultReuseConfiguration={
                "ResultReuseByAgeConfiguration": {"Enabled": False}
            },
        )

        query_id = response["QueryExecutionId"]

        while True:
            execution = client.get_query_execution(QueryExecutionId=query_id)[
                "QueryExecution"
            ]

            state = execution["Status"]["State"]

            if state == "SUCCEEDED":
                break

            if state in ("FAILED", "CANCELLED"):
                raise RuntimeError(execution["Status"])

            time.sleep(2)

        stats = execution["Statistics"]

        response = client.get_query_results(QueryExecutionId=query_id)

        count = int(response["ResultSet"]["Rows"][1]["Data"][0]["VarCharValue"])

        results.append(
            {
                "trial": trial,
                "method": method,
                "cardinality": count,
                "engine_time_seconds": stats["EngineExecutionTimeInMillis"] / 1000,
                "total_time_seconds": stats["TotalExecutionTimeInMillis"] / 1000,
                "bytes_scanned": stats["DataScannedInBytes"],
            }
        )

        print(results[-1], flush=True)

df = pd.DataFrame(results)

exact = df.loc[df["method"] == "exact", "cardinality"].iloc[0]

df["relative_error_pct"] = (df["cardinality"] - exact).abs() / exact * 100

Path("reports").mkdir(exist_ok=True)

df.to_csv(
    "reports/cardinality_benchmark.csv",
    index=False,
)

print("\nBenchmark results:")
print(df.to_string(index=False))

print("\nAverage execution times:")
print(df.groupby("method")[["engine_time_seconds", "total_time_seconds"]].mean())
