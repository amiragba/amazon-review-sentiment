import awswrangler as wr
import boto3
import os

REGION = "us-east-1"
SESSION = boto3.Session(region_name=REGION)
BUCKET = "amazon-reviews-amira-2"

DATABASE = "amazon_reviews_final"
TABLE = "amazon_reviews_parquet"
S3_OUTPUT = f"s3://{BUCKET}/athena-results/"

athena = SESSION.client("athena")
s3 = SESSION.client("s3")


def execute_sql(sql, database=None):

    config = {
        "QueryString": sql,
        "ResultConfiguration": {
            "OutputLocation": S3_OUTPUT
        }
    }

    if database is not None:
        config["QueryExecutionContext"] = {
            "Database": database
        }

    response = athena.start_query_execution(**config)

    query_id = response["QueryExecutionId"]

    execution = wr.athena.wait_query(
        query_execution_id=query_id,
        boto3_session=SESSION
    )

    return execution


def query(sql, database=DATABASE):

    return wr.athena.read_sql_query(
        sql=sql,
        database=database,
        s3_output=S3_OUTPUT,
        boto3_session=SESSION,
        ctas_approach=False,
        athena_cache_settings={
            "max_cache_seconds": 0
        }
    )
