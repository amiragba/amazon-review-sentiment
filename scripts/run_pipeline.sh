#!/usr/bin/env bash

set -euo pipefail

export PYTHONPATH=src

echo "Step 1: Ingest data"

# Ingestion performed separately using AWS Athena.
# Requires existing Athena Parquet table.
# uv run python \
#     -m amazon_review_sentiment.ingest

echo "Step 2: Exploratory data analysis"

uv run python \
    -m amazon_review_sentiment.eda

echo "Step 3: Generate sample"

uv run python \
    -m amazon_review_sentiment.sample

uv run python \
    -m amazon_review_sentiment.sample_temporal

echo "Step 4: Train classical models"

uv run python -m amazon_review_sentiment.train
uv run python -m amazon_review_sentiment.train_temporal

echo "Train and validate online models"

uv run python -m amazon_review_sentiment.train_online
uv run python -m amazon_review_sentiment.validate_online

uv run python -m amazon_review_sentiment.train_online_temporal
uv run python -m amazon_review_sentiment.validate_online_temporal

echo "Step 5: Evaluate models"

uv run python -m amazon_review_sentiment.evaluate --model logistic_regression

# LightGBM was not selected based on validation macro-F1.
# uv run python -m amazon_review_sentiment.evaluate --model lightgbm

uv run python -m amazon_review_sentiment.evaluate_temporal --model logistic_regression

echo "Step 6: Run tests"

uv run pytest -v

echo "***** Pipeline completed *****"
