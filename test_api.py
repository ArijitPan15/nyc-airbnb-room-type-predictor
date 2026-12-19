import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import main


SAMPLE = {
    "latitude": 40.7, "longitude": -73.9, "price": 100,
    "minimum_nights": 2, "number_of_reviews": 30,
    "reviews_per_month": 1.2, "calculated_host_listings_count": 1,
    "availability_365": 200, "neighbourhood_group": "Brooklyn",
    "neighbourhood": "Bushwick",
}


class MockPipeline:
    classes_ = np.array(["Shared room", "Entire home/apt", "Private room"])

    def predict(self, row):
        assert list(row.columns) == main.COLUMNS
        assert len(row) == 1
        return np.array(["Private room"])

    def predict_proba(self, row):
        return np.array([[0.1, 0.2, 0.7]])


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.patcher = patch.object(main, "load_model", return_value=MockPipeline())
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.client = TestClient(main.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_prediction_keeps_probability_class_order(self):
        response = self.client.post("/predict", json=SAMPLE)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["Predicted_room_type"], "Private room")
        self.assertEqual(dict(zip(result["Classes"], result["Probability"]))["Private room"], 0.7)

    def test_rejects_invalid_price(self):
        response = self.client.post("/predict", json={**SAMPLE, "price": 0})
        self.assertEqual(response.status_code, 422)

    def test_rejects_blank_neighbourhood(self):
        response = self.client.post("/predict", json={**SAMPLE, "neighbourhood": "  "})
        self.assertEqual(response.status_code, 422)

    def test_rejects_unexpected_feature(self):
        response = self.client.post("/predict", json={**SAMPLE, "extra": 1})
        self.assertEqual(response.status_code, 422)

    def test_rejects_out_of_range_availability(self):
        response = self.client.post("/predict", json={**SAMPLE, "availability_365": 366})
        self.assertEqual(response.status_code, 422)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
