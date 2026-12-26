"""Eight emergency shelters for 200 zones in four variants (emergency_management/capacitated_emergency_shelter.ipynb).

The variants are the plain p-median problem, shelter capacities, two shelters that must open, and these two filled
exactly. The last section of the notebook runs the second variant on 800 zones and 120 sites for 60 seconds without a
proof of optimality; it is not repeated here.
"""

import gamspy as gp
import numpy as np
from _data import load
from _p_median import PMedian


def solve():
    data = load("shelters")
    zones, sites = np.array(data["zone_coords"]), np.array(data["shelter_coords"])
    distance = np.linalg.norm(zones[:, None] - sites[None], axis=2)
    model = PMedian(distance, data["population_demand"], p=8)
    m, i, j, x, y = model.m, model.i, model.j, model.x, model.y
    capacity = gp.Parameter(m, "capacity", j, records=np.array(data["shelter_capacity"]))
    existing = gp.Set(m, "existing", j, records=["j0", "j1"], description="shelters that must open")

    limit = gp.Equation(m, "limit", domain=j)
    limit[j] = gp.Sum(i, model.w[i] * x[i, j]) <= capacity[j] * y[j]
    fill = gp.Equation(m, "fill", domain=j)
    fill[existing[j]] = gp.Sum(i, model.w[i] * x[i, j]) == capacity[j]

    results = {"classic": model.solve("classic"), "capacitated": model.solve("capacitated", [limit])}
    y.fx[existing] = 1
    results["preselected"] = model.solve("preselected", [limit])
    results["filled"] = model.solve("filled", [limit, fill])
    return results


if __name__ == "__main__":
    print(solve())
