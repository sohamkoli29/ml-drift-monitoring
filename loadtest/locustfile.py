"""Load test for the inference API.

Each simulated user scores one person at a time with POST /predict, using real rows
from the production split (written to loadtest/records.json by the experiment runner).

Run against a running API, for example:
  locust -f loadtest/locustfile.py --host http://localhost:8001 --headless -u 20 -r 5 -t 40s
"""

import json
import random
from pathlib import Path

from locust import HttpUser, between, task

RECORDS = json.loads((Path(__file__).parent / "records.json").read_text())


class Scorer(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict(self) -> None:
        self.client.post("/predict?source=load", json=random.choice(RECORDS), name="/predict")
