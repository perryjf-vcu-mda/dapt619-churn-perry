"""Part 2: what drives churn? Run from the repo root:  python src/explore.py"""
import polars as pl
from cleaning import clean, load_raw

# configure table formatting for readable output
pl.Config.set_tbl_formatting("ASCII_FULL")
pl.Config.set_tbl_rows(20)

df = clean(load_raw())


# step 1: churn rate by contract type (number of customers and churn rate per contract type)

contract_churn = (
    df.group_by("contract_type")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").sum().alias("churned"),
        (pl.col("churn").mean() * 100).round(2).alias("churn_rate_pct")
    )
    .sort("churn_rate_pct", descending=True)
)

print("\nChurn Rate by Contract Type")
print(contract_churn)


# step 2: your own question for the retention team (combining two columns is a good idea)

# step 2a: create customer tenure groups
df = df.with_columns(
    pl.when(pl.col("tenure_months") <= 12)
    .then(pl.lit("0-12 months"))
    .when(pl.col("tenure_months") <= 24)
    .then(pl.lit("13-24 months"))
    .when(pl.col("tenure_months") <= 48)
    .then(pl.lit("25-48 months"))
    .otherwise(pl.lit("49+ months"))
    .alias("tenure_group")
)

# step 2b: calculate churn rate by contract type and tenure group
tenure_churn = (
    df.group_by(["contract_type", "tenure_group"])
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").sum().alias("churned"),
        (pl.col("churn").mean() * 100).round(2).alias("churn_rate_pct")
    )
    .sort(["contract_type", "tenure_group"])
)

# step 2c: display results
print("\nChurn Rate by Contract Type and Tenure")
print(tenure_churn)


# step 3: one of your queries as a lazy query: start from pl.scan_csv("data/raw/churn_raw.csv"),
#         then print(q.explain())

# step 3a: scan raw data and apply relevant cleaning transformations
q = (
    pl.scan_csv("data/raw/churn_raw.csv")
    .unique(subset=["customer_id"], maintain_order=True)
    .filter(pl.col("monthly_charges") >= 0)
    .with_columns(
        pl.col("contract_type").replace({
            "month-to-month": "Month-to-month",
            "MONTH-TO-MONTH": "Month-to-month",
            "one year": "One year",
            "ONE YEAR": "One year",
            "two year": "Two year",
            "TWO YEAR": "Two year"
        })
    )
    .group_by("contract_type")
    .agg(
        pl.len().alias("customers"),
        pl.col("churn").sum().alias("churned"),
        (pl.col("churn").mean() * 100).round(2).alias("churn_rate_pct")
    )
    .sort("churn_rate_pct", descending=True)
)

# step 3b: display the optimized lazy query plan
print("\nLazy Query Plan")
print(q.explain())

# step 3c: execute the lazy query and display results
print("\nLazy Query Results")
print(q.collect())