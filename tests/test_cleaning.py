"""Tests for clean(). Run from the repo root:  pytest -v tests/test_cleaning.py"""
import polars as pl
import pytest
from cleaning import clean


@pytest.fixture
def tiny():
    # step 1: a few hand-made rows that contain each problem you found
    return pl.DataFrame({
        "customer_id": ["A", "A", "B", "C", "D"],
        "churn": [1, 1, 0, 0, 1],
        "age": [40, 40, 0, 60, 50],
        "monthly_charges": [50.0, 50.0, 75.0, 80.0, -10.0],
        "contract_type": [
            "Month-to-month",
            "Month-to-month",
            "month-to-month",
            "One year",
            "Two year"
        ],
        "payment_method": [
            "Credit card",
            "Credit card",
            "Bank transfer ",
            "Mailed check",
            "Electronic check"
        ],
        "tenure_months": [12, 12, 0, 24, 6],
        "total_charges": [600.0, 600.0, None, 1920.0, 60.0]
    })


# step 2: one test per fix, e.g. duplicates are removed

# step 2a: verify duplicate customer IDs are removed
def test_duplicates_removed(tiny):
    result = clean(tiny)
    assert result["customer_id"].is_duplicated().sum() == 0


# step 2b: verify records with negative monthly charges are removed
def test_negative_charges_removed(tiny):
    result = clean(tiny)
    assert "D" not in result["customer_id"].to_list()


# step 2c: verify invalid ages are replaced with the median valid age
def test_invalid_age_corrected(tiny):
    result = clean(tiny)
    age = result.filter(pl.col("customer_id") == "B")["age"][0]
    assert age == 50


# step 2d: verify inconsistent contract labels are corrected
def test_contract_labels_corrected(tiny):
    result = clean(tiny)
    assert "month-to-month" not in result["contract_type"].to_list()


# step 2e: verify extra whitespace is removed from payment methods
def test_payment_whitespace_removed(tiny):
    result = clean(tiny)
    payment = result.filter(
        pl.col("customer_id") == "B"
    )["payment_method"][0]
    assert payment == "Bank transfer"


# step 2f: verify missing total charges for new customers are set to zero
def test_missing_total_charges_corrected(tiny):
    result = clean(tiny)
    charges = result.filter(
        pl.col("customer_id") == "B"
    )["total_charges"][0]
    assert charges == 0.0


# step 3: clean() does not modify its input
def test_input_unchanged(tiny):
    # create a copy of the original data for comparison
    original = tiny.clone()

    # run the cleaning function on the original input
    clean(tiny)

    # verify the original input has not changed
    assert tiny.equals(original)