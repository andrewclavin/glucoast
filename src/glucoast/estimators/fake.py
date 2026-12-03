"""A canned estimator for tests and dry runs. Never calls the network."""

from __future__ import annotations

import json

from .base import Estimator, RawReply


class FakeEstimator(Estimator):
    backend = "fake"
    ran_locally = True

    def __init__(self, model: str = "fake-1", items: list[dict] | None = None, text: str | None = None):
        super().__init__(model)
        self.items = items or [
            {"name": "pasta, cooked", "weight_g": 200, "carb_pct": 25, "carbs_g": 50},
            {"name": "apple juice", "weight_g": 120, "carb_pct": 10, "carbs_g": 12},
        ]
        self.text = text
        self.calls = 0

    def _call(self, jpeg_b64: str, system: str, user: str) -> RawReply:
        self.calls += 1
        if self.text is not None:
            return RawReply(text=self.text, input_tokens=10, output_tokens=5)
        total = sum(i["carbs_g"] for i in self.items)
        payload = {
            "items": self.items,
            "total_carbs_g": total,
            "low_carbs_g": total * 0.8,
            "high_carbs_g": total * 1.2,
            "meal_tags": ["pasta", "drink"],
            "confidence_note": "synthetic",
        }
        return RawReply(text=json.dumps(payload), input_tokens=1000, output_tokens=150)
