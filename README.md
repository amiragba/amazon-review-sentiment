# Amazon Review Sentiment Classification

STAT5293 – Fall 2026  
Columbia University  
Amira Gbagba

## Project Overview

This project implements an end-to-end machine learning pipeline using AWS Academy Learner Lab and 13,615,884 Amazon customer reviews across four product categories: Pet Products, Shoes, Tools, and Toys.

## Project Components

- Data ingestion and transformation using Amazon S3 and Athena
- Exploratory data analysis and statistical testing
- Hash-based sampling and text preprocessing
- Customer-based and temporal data splitting
- Sentiment classification using five machine learning models
- Model evaluation and MLflow experiment tracking
- Unit and integration testing, code quality checks, and pipeline automation

## Results

Logistic regression achieved the highest validation macro F1-score under both splitting strategies. The final test macro F1-scores were 0.7307 for customer-based splitting and 0.7479 for temporal splitting.

All 21 unit and integration tests passed.

## Repository Structure

- `src/`: Data processing, analysis, model training, and evaluation
- `reports/`: SQL queries, numerical results, and figures
- `tests/`: Unit and integration tests
- `configs/`: Project configuration
- `scripts/`: Pipeline execution and cardinality benchmarking
- `Makefile`: Standardized project commands

The complete project report is available in `STAT5293_FinalProject_Report_Gbagba_A.pdf`.

## Dataset

https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset

Large datasets, trained models, and local experiment tracking files are excluded from the repository.

## AI Assistance

Chat GPT was used to assist with code implementation, debugging, report organization, and proofreading.
