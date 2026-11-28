import json
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

with open("example_patient.json") as f:
    example = json.load(f)

response = client.get("/health")
assert response.status_code == 200
print("health: ok")

response = client.post("/predict", json=example)
assert response.status_code == 200
assert 0 <= response.json()["risk_percentile"] <= 100
print("predict:", response.json())

bad = dict(example)
bad["genes"] = {}
response = client.post("/predict", json=bad)
assert response.status_code == 422
print("missing genes rejected: ok")

print("all tests passed")
