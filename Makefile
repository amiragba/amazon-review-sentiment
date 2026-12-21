.PHONY: setup download ingest eda sample train online \
        transformer evaluate test lint format mlflow \
        sample-temporal train-temporal online-temporal \
        evaluate-temporal pipeline

export PYTHONPATH := src

setup:
	uv sync --locked

download:
	# bash scripts/download_data.sh
	@echo "Data downloaded and uploaded separately to S3."

ingest:
	# uv run python -m amazon_review_sentiment.ingest
	@echo "Ingestion performed separately using Athena."

eda:
	uv run python -m amazon_review_sentiment.eda

sample:
	uv run python -m amazon_review_sentiment.sample

sample-temporal:
	uv run python -m amazon_review_sentiment.sample_temporal

train:
	uv run python -m amazon_review_sentiment.train

train-temporal:
	uv run python -m amazon_review_sentiment.train_temporal

online:
	uv run python -m amazon_review_sentiment.train_online
	uv run python -m amazon_review_sentiment.validate_online

online-temporal:
	uv run python -m amazon_review_sentiment.train_online_temporal
	uv run python -m amazon_review_sentiment.validate_online_temporal

transformer:
	# uv sync --extra deep-learning
	# uv run python -m amazon_review_sentiment.train_transformer
	@echo "Optional transformer model not implemented."

MODEL ?= logistic_regression

evaluate:
	uv run python -m amazon_review_sentiment.evaluate --model $(MODEL)

evaluate-temporal:
	uv run python -m amazon_review_sentiment.evaluate_temporal --model $(MODEL)

test:
	# uv run pytest -v --cov=amazon_review_sentiment
	uv run pytest -v

lint:
	uv run ruff check .

format:
	uv run ruff format .

mlflow:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --allowed-hosts "sentiment-ml-notebook.notebook.us-east-1.sagemaker.aws,localhost,127.0.0.1" --cors-allowed-origins "https://sentiment-ml-notebook.notebook.us-east-1.sagemaker.aws"

pipeline:
	bash scripts/run_pipeline.sh
