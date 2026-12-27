import pytest
from fastapi.testclient import TestClient

from app.api import app

GOOD = {
    "tenure_months": 12,
    "monthly_charges_usd": 70,
    "contract": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check",
    "tech_support": "No",
    "paperless_billing": "Yes",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # the `with` runs the startup model load
        yield c


def test_ok(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert 0 <= r.json()["churn_probability"] <= 1


def test_int_charge_accepted(client):
    r = client.post("/predict", json={**GOOD, "monthly_charges_usd": 70})
    assert r.status_code == 200


@pytest.mark.parametrize("field", list(GOOD))
def test_missing_key(client, field):
    body = {k: v for k, v in GOOD.items() if k != field}
    assert client.post("/predict", json=body).status_code == 422


def test_extra_key(client):
    assert client.post("/predict", json={**GOOD, "foo": 1}).status_code == 422


@pytest.mark.parametrize(
    "bad",
    [
        {"tenure_months": "12"},
        {"monthly_charges_usd": "70"},
        {"tenure_months": -1},
        {"tenure_months": 121},
        {"monthly_charges_usd": 501},
        {"contract": "Weekly"},
        {"internet_service": "No"},  # inconsistent with tech_support="No"
    ],
)
def test_invalid_values(client, bad):
    assert client.post("/predict", json={**GOOD, **bad}).status_code == 422


def test_infinity(client):
    raw = (
        '{"tenure_months":12,"monthly_charges_usd":Infinity,'
        '"contract":"Month-to-month","internet_service":"DSL",'
        '"payment_method":"Mailed check","tech_support":"No",'
        '"paperless_billing":"No"}'
    )
    r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code in (400, 422)


@pytest.mark.parametrize("tenure,charges", [(0, 0), (120, 500)])
def test_boundaries(client, tenure, charges):
    body = {**GOOD, "tenure_months": tenure, "monthly_charges_usd": charges}
    assert client.post("/predict", json=body).status_code == 200


def test_too_large(client):
    assert client.post("/predict", json={**GOOD, "pad": "x" * 5000}).status_code == 413


def test_health_and_ready(client):
    assert client.get("/health").status_code == 200
    assert client.get("/ready").json()["model_version"]