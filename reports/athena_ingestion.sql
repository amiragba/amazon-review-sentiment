CREATE DATABASE amazon_reviews_final;

CREATE EXTERNAL TABLE IF NOT EXISTS amazon_reviews_final.amazon_reviews_tsv( marketplace string, customer_id string, review_id string, product_id string, product_parent string, product_title string, product_category string, star_rating int, helpful_votes int, total_votes int, vine string, verified_purchase string, review_headline string, review_body string, review_date string
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY '\t'
LINES TERMINATED BY '\n'
LOCATION 's3://amazon-reviews-amira-2/tsv/'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE TABLE IF NOT EXISTS amazon_reviews_final.amazon_reviews_parquet
WITH (
    format = 'PARQUET',
    external_location = 's3://amazon-reviews-amira-2/parquet',
    partitioned_by = ARRAY['product_category']
) AS
SELECT marketplace,
    customer_id,
    review_id,
    product_id,
    product_parent,
    product_title,
    star_rating,
    helpful_votes,
    total_votes,
    vine,
    verified_purchase,
    review_headline,
    review_body,
    CAST(YEAR(DATE(review_date)) AS INTEGER) AS year,
    DATE(review_date) AS review_date,
    product_category
FROM amazon_reviews_final.amazon_reviews_tsv;

CREATE EXTERNAL TABLE IF NOT EXISTS dsoaws.amazon_reviews_hw ( marketplace STRING, customer_id BIGINT, review_id STRING, product_id STRING, product_parent BIGINT, product_title STRING, product_category STRING, star_rating BIGINT, helpful_votes BIGINT, total_votes BIGINT, vine STRING, verified_purchase STRING, review_headline STRING, review_body STRING, review_date STRING, year BIGINT
)
STORED AS PARQUET
LOCATION 's3://sagemaker-us-east-1-637423472510/amazon-parquet/';