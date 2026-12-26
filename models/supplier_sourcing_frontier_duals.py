"""Concentration risk against reliability of suppliers (supplier_selection/supplier_sourcing_frontier_duals.ipynb).

A convex QP is solved for increasing floors on the reliability. Floors that the caps and the budget do not allow are
infeasible and end the sweep.
"""

import gamspy as gp
import numpy as np
from _data import load


def solve():
    data = load("suppliers")
    reliability, risk = np.array(data["reliability"]), np.array(data["concentration"])
    m = gp.Container()
    i = gp.Set(m, "i", records=data["suppliers"], description="suppliers")
    j = gp.Alias(m, "j", i)
    r = gp.Parameter(m, "r", i, records=reliability)
    cost = gp.Parameter(m, "cost", i, records=np.array(data["unit_cost"]))
    c = gp.Parameter(m, "c", [i, j], records=risk, description="concentration risk")
    floor = gp.Parameter(m, "floor", description="required reliability")
    w = gp.Variable(m, "w", "positive", i, description="share of the order")
    w.up[i] = 0.22

    allocate = gp.Equation(m, "allocate")
    allocate[...] = gp.Sum(i, w[i]) == 1
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, cost[i] * w[i]) <= 11.5
    reliable = gp.Equation(m, "reliable")
    reliable[...] = gp.Sum(i, r[i] * w[i]) >= floor
    model = gp.Model(
        m,
        "sourcing",
        equations=[allocate, budget, reliable],
        problem="QCP",
        sense="min",
        objective=gp.Sum((i, j), w[i] * c[i, j] * w[j]),
    )

    def point(level):
        floor[...] = level
        model.solve(solver="CONOPT")
        if model.status in (gp.ModelStatus.InfeasibleLocal, gp.ModelStatus.InfeasibleGlobal):
            return None
        assert model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
        weights = w.toDense()
        return {
            "concentration": model.objective_value,
            "reliability": float(reliability @ weights),
            "dual": float(reliable.toDense("marginal")),
            "weights": weights.tolist(),
        }

    base = point(0.0)
    frontier = []
    for level in np.linspace(base["reliability"] + 0.002, reliability.max() * 0.999, 25):
        result = point(float(level))
        if result is None:
            break
        frontier.append(result)
    results = {key: [p[key] for p in frontier] for key in ("concentration", "reliability", "dual")}
    return {"base": base, **results}


if __name__ == "__main__":
    print(solve())
