from fastapi.testclient import TestClient
import pytest

import main


LOW_RISK_PAYLOAD = {
    "person_age": 30,
    "person_income": 600000.0,
    "person_home_ownership": "RENT",
    "person_emp_length": 5.0,
    "loan_intent": "PERSONAL",
    "loan_grade": "A",
    "loan_amnt": 100000.0,
    "loan_int_rate": 11.5,
    "loan_percent_income": 0.17,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6,
}

HIGH_RISK_PAYLOAD = {
    "person_age": 22,
    "person_income": 20000.0,
    "person_home_ownership": "RENT",
    "person_emp_length": 0.5,
    "loan_intent": "VENTURE",
    "loan_grade": "G",
    "loan_amnt": 15000.0,
    "loan_int_rate": 22.0,
    "loan_percent_income": 0.75,
    "cb_person_default_on_file": "Y",
    "cb_person_cred_hist_length": 2,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_health_endpoint(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert 0.0 < body["threshold"] < 1.0


def test_static_frontend_served(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert "Credit Ledger" in res.text


def test_predict_low_risk_and_shap(client: TestClient):
    res = client.post("/predict", json=LOW_RISK_PAYLOAD)
    assert res.status_code == 200
    body = res.json()
    assert body["Result"] == "Low Risk"
    assert body["default_prediction"] == 0
    assert 0.0 <= body["default_probability"] < body["threshold"]
    assert isinstance(body["base_value"], float)
    explanations = body["shap_explanations"]
    assert len(explanations) == 11
    # Sorted descending by absolute contribution
    abs_vals = [abs(item["shap_value"]) for item in explanations]
    assert abs_vals == sorted(abs_vals, reverse=True)


def test_predict_high_risk_and_shap(client: TestClient):
    res = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert res.status_code == 200
    body = res.json()
    assert body["Result"] == "High Risk"
    assert body["default_prediction"] == 1
    assert body["default_probability"] >= body["threshold"]
    explanations = body["shap_explanations"]
    assert len(explanations) == 11
    top_features = {item["feature"]: item for item in explanations}
    assert top_features["loan_percent_income"]["direction"] == "increases_risk"
    assert top_features["loan_grade"]["direction"] == "increases_risk"


def test_validation_rejects_invalid_inputs(client: TestClient):
    bad_age = {**LOW_RISK_PAYLOAD, "person_age": 15}
    assert client.post("/predict", json=bad_age).status_code == 422

    bad_emp = {**LOW_RISK_PAYLOAD, "person_age": 20, "person_emp_length": 25.0}
    assert client.post("/predict", json=bad_emp).status_code == 422

    bad_grade = {**LOW_RISK_PAYLOAD, "loan_grade": "Z"}
    assert client.post("/predict", json=bad_grade).status_code == 422


def test_cors_headers_present(client: TestClient):
    res = client.options(
        "/predict",
        headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert res.status_code in (200, 204)
    assert "access-control-allow-origin" in res.headers


def test_real_dataset_samples_accuracy(client: TestClient):
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv("credit_risk_dataset.csv").dropna().drop_duplicates()
    df = df[(df["person_age"] >= 18) & (df["person_age"] <= 100)]
    df = df[(df["person_emp_length"] <= df["person_age"]) & (df["person_emp_length"] <= 60)]
    df = df[df["loan_amnt"] > 0]
    X = df.drop("loan_status", axis=1)
    y = df["loan_status"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Verify API predictions match ground-truth labels on a balanced sample of 20 test applicants
    sample_idx = list(y_test[y_test == 0].index[:10]) + list(y_test[y_test == 1].index[:10])
    correct = 0
    for idx in sample_idx:
        payload = X_test.loc[idx].to_dict()
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        body = res.json()
        if body["default_prediction"] == int(y_test.loc[idx]):
            correct += 1
    assert correct >= 18
