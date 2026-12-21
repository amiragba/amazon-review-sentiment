from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare, wilcoxon

from amazon_review_sentiment import connect as conn

TABLE = "amazon_reviews_final.amazon_reviews_parquet"

REPORTS = Path("reports")
FIGURES = REPORTS / "figures"

REPORTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

categories = ["Shoes", "Toys", "Tools", "Pet Products"]

sns.set_theme(style="whitegrid")


def save_results(name, df):
    df.to_csv(REPORTS / f"{name}.csv", index=False)
    print(f"\n{name}", flush=True)
    print(df.head(20).to_string(index=False), flush=True)


# Question 1: How many customers review products across multiple categories?

participation = conn.query(f"""
    WITH customer_categories AS (
        SELECT
            customer_id,
            COUNT(DISTINCT product_category) AS n_categories
        FROM {TABLE}
        WHERE customer_id IS NOT NULL
        GROUP BY customer_id
    ),
    distribution AS (
        SELECT
            n_categories,
            COUNT(*) AS n_customers
        FROM customer_categories
        GROUP BY n_categories
    )
    SELECT
        n_categories,
        n_customers,
        100.0 * n_customers /
            SUM(n_customers) OVER () AS percentage
    FROM distribution
    ORDER BY n_categories
""")

save_results("customer_category_participation", participation)

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=participation,
    x="n_categories",
    y="percentage",
    ax=ax,
)

ax.set(
    title="Customer Participation Across Product Categories",
    xlabel="Number of categories reviewed",
    ylabel="Percentage of customers",
)

fig.tight_layout()
fig.savefig(
    FIGURES / "customer_category_participation.png",
    dpi=200,
)
plt.close(fig)


# Question 2: How much customer overlap exists between product categories?

overlap = conn.query(f"""
    WITH customer_categories AS (
        SELECT DISTINCT
            customer_id,
            product_category
        FROM {TABLE}
        WHERE customer_id IS NOT NULL
    ),
    category_sizes AS (
        SELECT
            product_category,
            COUNT(*) AS n_customers
        FROM customer_categories
        GROUP BY product_category
    ),
    overlaps AS (
        SELECT
            a.product_category AS category_a,
            b.product_category AS category_b,
            COUNT(*) AS shared_customers
        FROM customer_categories a
        JOIN customer_categories b
            ON a.customer_id = b.customer_id
            AND a.product_category < b.product_category
        GROUP BY 1, 2
    )
    SELECT
        a.product_category AS category_a,
        b.product_category AS category_b,
        a.n_customers AS customers_a,
        b.n_customers AS customers_b,
        COALESCE(o.shared_customers, 0) AS shared_customers,
        1.0 * COALESCE(o.shared_customers, 0) /
            (a.n_customers + b.n_customers
            - COALESCE(o.shared_customers, 0))
            AS jaccard_similarity
    FROM category_sizes a
    JOIN category_sizes b
        ON a.product_category < b.product_category
    LEFT JOIN overlaps o
        ON a.product_category = o.category_a
        AND b.product_category = o.category_b
    ORDER BY jaccard_similarity DESC
""")

save_results("customer_category_overlap", overlap)

matrix = pd.DataFrame(
    np.eye(len(categories)),
    index=categories,
    columns=categories,
)

for row in overlap.itertuples(index=False):
    matrix.loc[row.category_a, row.category_b] = row.jaccard_similarity
    matrix.loc[row.category_b, row.category_a] = row.jaccard_similarity

matrix.to_csv(REPORTS / "customer_jaccard_matrix.csv")

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt=".3f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    ax=ax,
)

ax.set_title("Customer Overlap: Jaccard Similarity")

fig.tight_layout()
fig.savefig(
    FIGURES / "customer_category_overlap.png",
    dpi=200,
)
plt.close(fig)


# Question 3: Do the same customers rate different product categories differently?

matched = conn.query(f"""
    WITH customer_ratings AS (
        SELECT
            customer_id,
            product_category,
            AVG(CAST(star_rating AS DOUBLE)) AS mean_rating
        FROM {TABLE}
        WHERE customer_id IS NOT NULL
            AND star_rating BETWEEN 1 AND 5
        GROUP BY customer_id, product_category
    )
    SELECT
        MAX(CASE WHEN product_category = 'Shoes'
            THEN mean_rating END) AS shoes,
        MAX(CASE WHEN product_category = 'Toys'
            THEN mean_rating END) AS toys,
        MAX(CASE WHEN product_category = 'Tools'
            THEN mean_rating END) AS tools,
        MAX(CASE WHEN product_category = 'Pet Products'
            THEN mean_rating END) AS pet_products
    FROM customer_ratings
    GROUP BY customer_id
    HAVING COUNT(DISTINCT product_category) = 4
""")

matched = matched.rename(
    columns={
        "shoes": "Shoes",
        "toys": "Toys",
        "tools": "Tools",
        "pet_products": "Pet Products",
    }
)

matched = matched[categories].dropna().astype(float)

n = len(matched)

print(f"Matched customers: {n}", flush=True)

if n > 0:
    summary = matched.describe().transpose()
    summary.index.name = "category"

    save_results(
        "matched_customer_rating_summary",
        summary.reset_index(),
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(data=matched, ax=ax)

    ax.set(
        title=f"Within-Customer Rating Comparison (n={n:,})",
        xlabel="Product category",
        ylabel="Customer mean star rating",
    )

    fig.tight_layout()
    fig.savefig(
        FIGURES / "matched_customer_ratings.png",
        dpi=200,
    )
    plt.close(fig)

p_value = None

if n >= 10:
    if (matched.nunique(axis=1) == 1).all():
        statistic, p_value = 0.0, 1.0
    else:
        statistic, p_value = friedmanchisquare(
            *[matched[c].to_numpy() for c in categories]
        )

    kendalls_w = statistic / (n * (len(categories) - 1))

    omnibus = pd.DataFrame(
        [
            {
                "test": "Friedman",
                "n_customers": n,
                "statistic": statistic,
                "degrees_of_freedom": len(categories) - 1,
                "p_value": p_value,
                "kendalls_w": kendalls_w,
                "significant_at_0.05": p_value < 0.05,
            }
        ]
    )

    save_results("friedman_test", omnibus)

else:
    print(
        "Insufficient matched customers for planned inference.",
        flush=True,
    )


# Question 4: Which product categories have statistically significant differences in ratings among the same customers?

if p_value is not None and p_value < 0.05:
    pairs = list(combinations(categories, 2))
    results = []

    for a, b in pairs:
        differences = np.round(
            matched[a].to_numpy() - matched[b].to_numpy(),
            10,
        )

        if np.all(differences == 0):
            stat, raw_p = 0.0, 1.0
        else:
            stat, raw_p = wilcoxon(
                differences,
                alternative="two-sided",
            )

        adjusted_p = min(raw_p * len(pairs), 1.0)

        results.append(
            {
                "category_a": a,
                "category_b": b,
                "n_customers": n,
                "mean_paired_difference": float(np.mean(differences)),
                "median_paired_difference": float(np.median(differences)),
                "wilcoxon_statistic": stat,
                "raw_p_value": raw_p,
                "bonferroni_p_value": adjusted_p,
                "significant_at_0.05": adjusted_p < 0.05,
            }
        )

    save_results(
        "pairwise_wilcoxon_tests",
        pd.DataFrame(results),
    )

else:
    print(
        "Post-hoc tests skipped: no significant omnibus result.",
        flush=True,
    )

print("\nExtended EDA completed successfully.", flush=True)
