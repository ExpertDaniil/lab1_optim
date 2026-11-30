"""Генератор учебных исходных данных, вариант 13."""
import json
from pathlib import Path

import numpy as np


def generate():
    seed = 10018
    rng = np.random.default_rng(seed)
    demand = rng.integers(60, 126, 6)
    loss = rng.permutation([0.012, 0.018, 0.024, 0.030, 0.045, 0.060])
    rate = np.round(0.080 + 0.97 * loss + rng.integers(0, 16, 6) / 1000, 3)
    return {
        "variant": 13, "seed": seed,
        "funding_mln_rub": 290, "loss_budget_mln_rub": 8.5,
        "branches": [
            {"name": f"Ф{i}", "demand_mln_rub": int(d),
             "income_rate": float(r), "loss_rate": float(p)}
            for i, (d, r, p) in enumerate(zip(demand, rate, loss), start=1)
        ],
        "scenarios": [
            {"name": "Базовый", "funding_factor": 1, "loss_budget_factor": 1},
            {"name": "Дефицитный", "funding_factor": 0.8, "loss_budget_factor": 1},
            {"name": "Стрессовый", "funding_factor": 0.8, "loss_budget_factor": 0.7}
        ]
    }


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "data" / "variant13.json"
    path.write_text(json.dumps(generate(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
