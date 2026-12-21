from pathlib import Path

import matplotlib.pyplot as plt

import amazon_review_sentiment.connect as conn

REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

### Different summaries


def save_table(name, sql):
    df = conn.query(sql)
    df.to_csv(REPORT_DIR / f"{name}.csv", index=False)
    print(f"\n{name}\n", df.head(20))
    return df


summary = save_table(
    "dataset_summary",
    f"""
    SELECT
        COUNT(*) AS n_reviews,
        APPROX_DISTINCT(review_id)
            AS n_unique_reviews,
        APPROX_DISTINCT(customer_id)
            AS n_customers,
        APPROX_DISTINCT(product_id)
            AS n_products,
        APPROX_DISTINCT(product_parent)
            AS n_product_families,
        COUNT(DISTINCT product_category)
            AS n_categories,
        MIN(review_date) AS first_date,
        MAX(review_date) AS last_date
    FROM {conn.TABLE}
    """,
)

cardinality = save_table(
    "cardinality_comparison",
    f"""
    SELECT
        product_category,
        COUNT(DISTINCT customer_id) AS exact_count,
        APPROX_DISTINCT(customer_id)
            AS approximate_count
    FROM {conn.TABLE}
    GROUP BY product_category
    """,
)

cardinality["relative_error"] = (
    cardinality["approximate_count"] - cardinality["exact_count"]
) / cardinality["exact_count"]


### data_quality

ratings = save_table(
    "rating_distribution",
    f"""
    SELECT
        star_rating,
        COUNT(*) AS n
    FROM {conn.TABLE}
    WHERE star_rating BETWEEN 1 AND 5
    GROUP BY star_rating
    ORDER BY star_rating
    """,
)

ratings["proportion"] = ratings["n"] / ratings["n"].sum()

plt.bar(ratings["star_rating"], ratings["proportion"])

plt.xlabel("Star rating")
plt.ylabel("Proportion")
plt.title("Distribution of Amazon review ratings")
plt.xticks(range(1, 6))
plt.tight_layout()

plt.savefig(FIGURE_DIR / "rating_distribution.png", dpi=150)

plt.close()

category_ratings = save_table(
    "category_ratings",
    f"""
    SELECT
        product_category,
        COUNT(*) AS n_reviews,
        AVG(star_rating) AS mean_rating,
        STDDEV(star_rating) AS sd_rating,
        AVG(
            CASE WHEN star_rating <= 2
            THEN 1.0 ELSE 0.0 END
        ) AS negative_rate,
        AVG(
            CASE WHEN star_rating = 3
            THEN 1.0 ELSE 0.0 END
        ) AS neutral_rate
    FROM {conn.TABLE}
    WHERE star_rating BETWEEN 1 AND 5
    GROUP BY product_category
    ORDER BY n_reviews DESC
    """,
)

# Conditional rating distributions by category (addition)
category_distribution = save_table(
    "category_rating_distribution",
    f"""
WITH rating_counts AS (
    SELECT
        product_category,
        star_rating,
        COUNT(*) AS n_reviews
    FROM {conn.TABLE}
    WHERE star_rating BETWEEN 1 AND 5
    GROUP BY product_category, star_rating
)

SELECT
    product_category,
    star_rating,
    n_reviews,
    1.0 * n_reviews / SUM(n_reviews) OVER (
        PARTITION BY product_category
    ) AS proportion
FROM rating_counts
ORDER BY product_category, star_rating
""",
)

# Rating by verified purchase (addition)
verified_ratings = save_table(
    "verified_rating_distribution",
    f"""
WITH rating_counts AS (
    SELECT
        verified_purchase,
        star_rating,
        COUNT(*) AS n_reviews
    FROM {conn.TABLE}
    WHERE verified_purchase IN ('Y', 'N')
        AND star_rating BETWEEN 1 AND 5
    GROUP BY verified_purchase, star_rating
)

SELECT
    verified_purchase,
    star_rating,
    n_reviews,
    SUM(n_reviews) OVER (
        PARTITION BY verified_purchase
    ) AS total_reviews,
    1.0 * n_reviews / SUM(n_reviews) OVER (
        PARTITION BY verified_purchase
    ) AS proportion
FROM rating_counts
ORDER BY verified_purchase, star_rating
""",
)

lengths = save_table(
    "review_lengths",
    f"""
    SELECT
        star_rating,
        AVG(LENGTH(review_body)) AS mean_length,
        APPROX_PERCENTILE(
            LENGTH(review_body), 0.25
        ) AS q25,
        APPROX_PERCENTILE(
            LENGTH(review_body), 0.50
        ) AS median_length,
        APPROX_PERCENTILE(
            LENGTH(review_body), 0.75
        ) AS q75,
        APPROX_PERCENTILE(
            LENGTH(review_body), 0.95
        ) AS q95
    FROM {conn.TABLE}
    WHERE review_body IS NOT NULL
    GROUP BY star_rating
    ORDER BY star_rating
    """,
)
# Review length histogram(addition)
length_hist = save_table(
    "review_length_histogram",
    f"""
SELECT
    FLOOR(LENGTH(review_body) / 100.0) * 100 AS length_bin,
    COUNT(*) AS n_reviews
FROM {conn.TABLE}
WHERE review_body IS NOT NULL
GROUP BY 1
ORDER BY 1
""",
)

plt.bar(length_hist["length_bin"], length_hist["n_reviews"], width=100, align="edge")
plt.xlabel("Review length (characters)")
plt.ylabel("Number of reviews")
plt.title("Distribution of review lengths")
plt.xlim(0, 2000)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "review_length_histogram.png", dpi=150)
plt.close()
monthly = save_table(
    "monthly_trends",
    f"""
    SELECT
        DATE_TRUNC('month', review_date) AS month,
        COUNT(*) AS n_reviews,
        AVG(star_rating) AS mean_rating,
        AVG(
            CASE WHEN star_rating <= 2
            THEN 1.0 ELSE 0.0 END
        ) AS negative_rate
    FROM {conn.TABLE}
    WHERE review_date IS NOT NULL
      AND star_rating BETWEEN 1 AND 5
    GROUP BY 1
    ORDER BY 1
    """,
)

plt.plot(monthly["month"], monthly["mean_rating"])

plt.xlabel("Month")
plt.ylabel("Average rating")
plt.title("Temporal changes in average rating")
plt.tight_layout()

plt.savefig(FIGURE_DIR / "monthly_ratings.png", dpi=150)

plt.close()

# Duplicate review analysis(addition)
duplicates = save_table(
    "duplicate_reviews",
    f"""
SELECT review_id, COUNT(*) AS n
FROM {conn.TABLE}
WHERE review_id IS NOT NULL
GROUP BY review_id
HAVING COUNT(*) > 1
""",
)

# Missing data analysis (addition)
missing = save_table(
    "missing_data",
    f"""
SELECT
    COUNT(*) AS n_reviews,
    AVG(CASE WHEN review_id IS NULL THEN 1.0 ELSE 0.0 END) AS missing_review_id,
    AVG(CASE WHEN customer_id IS NULL THEN 1.0 ELSE 0.0 END) AS missing_customer_id,
    AVG(CASE WHEN product_id IS NULL THEN 1.0 ELSE 0.0 END) AS missing_product_id,
    AVG(CASE WHEN star_rating IS NULL THEN 1.0 ELSE 0.0 END) AS missing_rating,
    AVG(CASE WHEN review_headline IS NULL OR TRIM(review_headline) = '' THEN 1.0 ELSE 0.0 END) AS missing_headline,
    AVG(CASE WHEN review_body IS NULL OR TRIM(review_body) = '' THEN 1.0 ELSE 0.0 END) AS missing_body,
    AVG(CASE WHEN review_date IS NULL THEN 1.0 ELSE 0.0 END) AS missing_date
FROM {conn.TABLE}
""",
)

# Customer activity analysis (addition)
customer_activity = save_table(
    "customer_activity",
    f"""
WITH customer_counts AS (
    SELECT
        customer_id,
        COUNT(*) AS n_reviews
    FROM {conn.TABLE}
    WHERE customer_id IS NOT NULL
    GROUP BY customer_id
)
SELECT
    n_reviews,
    COUNT(*) AS n_customers
FROM customer_counts
GROUP BY n_reviews
ORDER BY n_reviews
""",
)

# Product popularity analysis (addition)
product_popularity = save_table(
    "product_popularity",
    f"""
WITH product_counts AS (
    SELECT
        product_id,
        COUNT(*) AS n_reviews
    FROM {conn.TABLE}
    WHERE product_id IS NOT NULL
    GROUP BY product_id
)
SELECT
    n_reviews,
    COUNT(*) AS n_products
FROM product_counts
GROUP BY n_reviews
ORDER BY n_reviews
""",
)

# Review helpfulness analysis (addition)
helpful = save_table(
    "review_helpfulness",
    f"""
WITH review_proportions AS (
    SELECT
        star_rating,
        1.0 * helpful_votes / total_votes AS proportion
    FROM {conn.TABLE}
    WHERE total_votes > 0
        AND helpful_votes BETWEEN 0 AND total_votes
        AND star_rating BETWEEN 1 AND 5
)
SELECT
    star_rating,
    COUNT(*) AS n_reviews,
    AVG(proportion) AS mean_helpfulness
FROM review_proportions
GROUP BY star_rating
ORDER BY star_rating
""",
)
