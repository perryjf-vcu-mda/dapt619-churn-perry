"""What should the raw data look like? Run from the repo root:  pytest -v tests/test_raw_data.py"""
import pytest
from cleaning import load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# example 1: a test that passes
def test_churn_is_binary(raw):
    assert set(raw["churn"].unique()) <= {0, 1}


# example 2: a test that fails, and says how badly in its message
def test_customer_id_unique(raw):
    n = raw["customer_id"].is_duplicated().sum()
    assert n == 0, f"{n} rows share a customer_id"


# step 1: ages are plausible
def test_age_is_plausible(raw):
    n = (raw["age"] < 18).sum()
    assert n == 0, f"{n} rows have an invalid age"

# step 2: charges make sense
def test_monthly_charges_nonnegative(raw):
    n = (raw["monthly_charges"] < 0).sum()
    assert n == 0, f"{n} rows have negative monthly charges"

# step 3: category columns only contain the labels you expect (try @pytest.mark.parametrize)
@pytest.mark.parametrize("column, valid_labels", [
    ("contract_type", [
        "Month-to-month",
        "One year",
        "Two year"
    ]),
    ("payment_method", [
        "Electronic check",
        "Mailed check",
        "Credit card",
        "Bank transfer"
    ])
])
def test_category_labels(raw, column, valid_labels):
    n = (~raw[column].is_in(valid_labels)).sum()
    assert n == 0, f"{n} rows have invalid {column} labels"

# step 4: total charges are not missing
def test_total_charges_not_missing(raw):
    n = raw["total_charges"].null_count()
    assert n == 0, f"{n} rows have missing total charges"
