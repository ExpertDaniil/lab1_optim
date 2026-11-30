"""Оптимизация кредитования филиалов. Все суммы — в млн руб."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TOL = 1e-7


def load_data():
    return json.loads((ROOT / "data" / "variant13.json").read_text(encoding="utf-8"))


def build_model(branches):
    demand = np.array([b["demand_mln_rub"] for b in branches], dtype=float)
    risk = np.array([b["loss_rate"] for b in branches])
    rates = np.array([b["income_rate"] for b in branches])
    return -rates, np.vstack([np.ones(len(branches)), risk]), np.column_stack([np.zeros_like(demand), demand])


def solve(model, limits, log=False):
    cost, matrix, bounds = model
    return linprog(cost, A_ub=matrix, b_ub=limits, bounds=bounds, method="highs-ds",
                   options={"presolve": True, "disp": log,
                            "primal_feasibility_tolerance": TOL,
                            "dual_feasibility_tolerance": TOL})


def verify(branches, plan, limits, income):
    """Считаем по исходным записям. Объект и матрицы солвера здесь не используются."""
    out = []
    def check(label, used, limit):
        out.append({"условие": label, "левая_часть": float(used), "верхняя_граница": float(limit),
                    "превышение": float(max(0, used - limit)), "пройдено": bool(used <= limit + TOL)})

    check("Фондирование", sum(plan), limits[0])
    check("Ожидаемые потери", np.dot([b["loss_rate"] for b in branches], plan), limits[1])
    for b, x in zip(branches, plan, strict=True):
        check(b["name"] + ": неотрицательность (−x ≤ 0)", -x, 0)
        check(b["name"] + ": спрос", x, b["demand_mln_rub"])
    recalculated = np.dot([b["income_rate"] for b in branches], plan)
    check("|пересчёт дохода − ответ солвера|", abs(recalculated - income), 0)
    return out, float(recalculated)


def write_csv(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    data = load_data()
    branches = data["branches"]
    model = build_model(branches)
    plans, checks, scenarios, prices = [], [], [], []
    status_text = {0: "оптимум", 1: "остановка по лимиту", 2: "недопустима",
                   3: "неограниченна", 4: "ошибка решателя"}
    for s in data["scenarios"]:
        name = s["name"]
        limits = np.array([s["funding_factor"] * data["funding_mln_rub"],
                           s["loss_budget_factor"] * data["loss_budget_mln_rub"]])
        print(f"\n=== {name} ===", flush=True)
        res = solve(model, limits, log=True)
        print(res.message, flush=True)
        row = {"сценарий": name, "статус": status_text.get(res.status, res.message),
               "фондирование": limits[0], "лимит_потерь": limits[1],
               "доход": "", "расчётный_доход": "", "макс_нарушение": ""}
        scenarios.append(row)
        if not res.success:
            continue
        validations, income = verify(branches, res.x, limits, -res.fun)
        if not all(v["пройдено"] for v in validations):
            raise ValueError(f"{name}: независимая проверка не пройдена")
        row.update(доход=-res.fun, расчётный_доход=income,
                   макс_нарушение=max(v["превышение"] for v in validations))
        checks.extend({"сценарий": name, **v} for v in validations)
        for b, x, upper_price, reduced_cost in zip(branches, res.x, -res.upper.marginals,
                                                   res.lower.marginals, strict=True):
            plans.append({"сценарий": name, "филиал": b["name"], "выдано": x,
                          "доход": b["income_rate"] * x, "потери": b["loss_rate"] * x,
                          "свободный_спрос": b["demand_mln_rub"] - x,
                          "цена_лимита_спроса": upper_price,
                          "потеря_дохода_при_вводе_нулевой_переменной": reduced_cost})
        for j, resource in enumerate(["Фондирование", "Ожидаемые потери"]):
            price = -res.ineqlin.marginals[j]
            delta = 0.01
            changed = limits.copy()
            changed[j] += delta
            probe = solve(model, changed)
            if not probe.success:
                raise RuntimeError(probe.message)
            prices.append({"сценарий": name, "ресурс": resource, "остаток": res.ineqlin.residual[j],
                           "теневая_цена": price, "изменение_лимита": delta,
                           "прогноз_прироста": price * delta, "факт_прироста": -probe.fun - income})
    write_csv("scenarios.csv", scenarios)
    for filename, rows in [("solution.csv", plans), ("verification.csv", checks), ("shadow_prices.csv", prices)]:
        if rows:
            write_csv(filename, rows)
        else:
            (RESULTS / filename).unlink(missing_ok=True)
    print("Независимая проверка проведена для каждого найденного оптимального плана.", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run()
    elif sys.argv[1:]:
        sys.exit("Запуск: python lab1.py")
    else:
        RESULTS.mkdir(exist_ok=True)
        log = RESULTS / "highs.log"
        with log.open("w", encoding="utf-8") as output:
            process = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker"],
                                     stdout=output, stderr=subprocess.STDOUT)
        if process.returncode:
            sys.exit(f"Ошибка расчёта, см. {log}")
        print((RESULTS / "scenarios.csv").read_text(encoding="utf-8-sig").strip())
        print(f"Таблицы и лог: {RESULTS}")
