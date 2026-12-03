import polars as pl


def load_raw(path="data/raw/churn_raw.csv"):
    return pl.read_csv(path)


def clean(df: pl.DataFrame) -> pl.DataFrame:
    """Return a cleaned copy of the raw data.
    Never modify the raw file.
    """

    # 1. Remove duplicate customer records
    df = df.unique(subset=["customer_id"], maintain_order=True)

    # 2. Remove records with negative monthly charges
    df = df.filter(pl.col("monthly_charges") >= 0)

    # 3. Replace invalid ages with the median valid age
    median_age = df.filter(pl.col("age") >= 18)["age"].median()

    df = df.with_columns(
        pl.when(pl.col("age") < 18)
        .then(median_age)
        .otherwise(pl.col("age"))
        .cast(pl.Int64)
        .alias("age")
    )

    # 4. Standardize contract type capitalization
    df = df.with_columns(
        pl.col("contract_type").replace({
            "month-to-month": "Month-to-month",
            "MONTH-TO-MONTH": "Month-to-month",
            "one year": "One year",
            "ONE YEAR": "One year",
            "two year": "Two year",
            "TWO YEAR": "Two year"
        })
    )

    # 5. Remove whitespace from payment method
    df = df.with_columns(
        pl.col("payment_method").str.strip_chars()
    )

    # 6. Replace missing total charges for new customers
    df = df.with_columns(
        pl.when(
            pl.col("total_charges").is_null() &
            (pl.col("tenure_months") == 0)
        )
        .then(0.0)
        .otherwise(pl.col("total_charges"))
        .alias("total_charges")
    )

    return df