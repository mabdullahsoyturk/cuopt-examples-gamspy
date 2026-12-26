"""First 25 customers of the VRPTW instance C1_10_1 (last_mile_delivery/cvrptw_benchmark_gehring_homberger.ipynb).

The notebook runs cuOpt on the full instance with 1000 customers for one and for two minutes and compares the result
with the best known solution. A MIP cannot solve that size, so this version is reduced to 25 customers. The vehicles are
identical, which allows a formulation without a vehicle index. The objective is the total distance.
"""

import gamspy as gp
import numpy as np
from _homberger_file import customers

CAPACITY = 200


def solve():
    table = np.array(customers("C1_10_1", 25))
    distance = np.linalg.norm(table[:, None, 1:3] - table[None, :, 1:3], axis=2)
    nodes = [f"n{int(n)}" for n in table[:, 0]]
    m = gp.Container()
    i = gp.Set(m, "i", records=nodes, description="depot n0 and customers")
    j = gp.Alias(m, "j", i)
    c = gp.Set(m, "c", i, records=nodes[1:], description="customers")
    d = gp.Parameter(m, "d", [i, j], records=distance)
    demand, ready, due, stay = (
        gp.Parameter(m, name, i, records=table[:, column])
        for column, name in enumerate(("demand", "ready", "due", "stay"), start=3)
    )
    arc = gp.Set(m, "arc", [i, j], description="arcs that the time windows allow")
    arc[i, j] = (gp.Ord(i) != gp.Ord(j)) & (ready[i] + stay[i] + d[i, j] <= due[j])

    x = gp.Variable(m, "x", "binary", [i, j])
    start = gp.Variable(m, "start", "positive", i, description="start of service")
    start.lo[i], start.up[i] = ready[i], due[i]
    load = gp.Variable(m, "load", "positive", i, description="load after the stop")
    load.lo[i], load.up[i] = demand[i], CAPACITY

    leave = gp.Equation(m, "leave", domain=i)
    leave[c[i]] = gp.Sum(arc[i, j], x[i, j]) == 1
    enter = gp.Equation(m, "enter", domain=j)
    enter[c[j]] = gp.Sum(arc[i, j], x[i, j]) == 1
    clock = gp.Equation(m, "clock", domain=[i, j])
    clock[arc[i, j]].where[c[j]] = start[j] >= start[i] + stay[i] + d[i, j] - (
        due[i] + stay[i] + d[i, j] - ready[j]
    ) * (1 - x[i, j])
    back = gp.Equation(m, "back", domain=i)
    back[c[i]] = start[i] + stay[i] + d[i, "n0"] <= due["n0"]
    fill = gp.Equation(m, "fill", domain=[i, j])
    fill[arc[i, j]].where[c[i] & c[j]] = load[j] >= load[i] + demand[j] - CAPACITY * (1 - x[i, j])
    model = gp.Model(
        m,
        "vrptw",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(arc[i, j], d[i, j] * x[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    following = {a: b for a, b, level in x.toList() if level > 0.5 and a != "n0"}
    routes = []
    for a, b, level in x.toList():
        if a == "n0" and level > 0.5:
            stops = [b]
            while following[stops[-1]] != "n0":
                stops.append(following[stops[-1]])
            routes.append([int(node[1:]) for node in stops])
    return {"objective": model.objective_value, "vehicles": len(routes), "routes": routes}


if __name__ == "__main__":
    print(solve())
