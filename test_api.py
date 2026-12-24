# install pytest and httpx2
# .venv\Scripts\python -m pytest test_api.py -v

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)

LATE_CUSTOMER = {
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0,
}


def test_late_customer_is_flagged():
    response = client.post("/predict", json=LATE_CUSTOMER)
    assert response.status_code == 200
    assert response.json()["flagged"] is True


def test_paying_on_time_lowers_the_score():
    on_time = LATE_CUSTOMER | {"PAY_0": 0, "PAY_2": 0}
    late_score = client.post("/predict", json=LATE_CUSTOMER).json()["risk_score"]
    on_time_score = client.post("/predict", json=on_time).json()["risk_score"]
    assert on_time_score < late_score


def test_wrong_age_is_rejected():
    bad = LATE_CUSTOMER | {"AGE": "young"}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_missing_feature_is_rejected():
    incomplete = LATE_CUSTOMER.copy()
    del incomplete["LIMIT_BAL"]
