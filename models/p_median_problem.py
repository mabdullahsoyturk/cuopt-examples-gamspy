"""Six ambulance stations for 50 zones, also with capacities (Pyomo_integration_example/p_median_problem.ipynb)."""

import gamspy as gp
import numpy as np
from _data import load
from _p_median import PMedian


def solve():
    data = load("p_median")
    clients, sites = np.array(data["client_xy"]), np.array(data["site_xy"])
    distance = np.linalg.norm(clients[:, None] - sites[None], axis=2)
    model = PMedian(distance, data["w"], p=6)
    results = {"uncapacitated": model.solve("median")}
    i, j = model.i, model.j
    capacity = gp.Equation(model.m, "capacity", domain=j)
    capacity[j] = gp.Sum(i, model.w[i] * model.x[i, j]) <= 50 * model.y[j]
    results["capacitated"] = model.solve("capacitated", [capacity])
    return results


if __name__ == "__main__":
    print(solve())
