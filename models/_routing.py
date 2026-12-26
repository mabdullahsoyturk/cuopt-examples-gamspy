"""Vehicle routing with capacities, time windows and pickup-delivery pairs, one binary per vehicle and arc."""

import gamspy as gp
import numpy as np


def route(travel, demand, capacity, windows=None, service=None, shifts=None, pairs=(), use_all=False):
    """Minimize the total travel time (or distance).

    travel    matrix with the depot as node 0
    demand    one row per commodity, one column per node; negative at delivery nodes
    capacity  one row per commodity, one column per vehicle
    windows   earliest and latest start of service per node, service: duration of the service per node
    shifts    earliest departure and latest return per vehicle
    pairs     (pickup, delivery) nodes that one vehicle has to visit in this order
    use_all   every vehicle has to leave the depot
    """
    size, vehicles = len(travel), len(capacity[0])
    nodes = [f"n{n}" for n in range(size)]
    # Without time windows the clock only serves to exclude subtours.
    horizon = float(np.sum(np.max(travel, axis=1)))
    windows = np.array([[0, horizon]] * size if windows is None else windows, dtype=float)
    shifts = np.array([[0, horizon]] * vehicles if shifts is None else shifts, dtype=float)
    service = np.array([0] * size if service is None else service, dtype=float)

    m = gp.Container()
    i = gp.Set(m, "i", records=nodes, description="nodes")
    j = gp.Alias(m, "j", i)
    c = gp.Set(m, "c", i, records=nodes[1:], description="customers")
    k = gp.Set(m, "k", records=[f"v{n}" for n in range(vehicles)], description="vehicles")
    q = gp.Set(m, "q", records=[f"q{n}" for n in range(len(demand))], description="commodities")
    arc = gp.Set(m, "arc", [i, j])
    arc[i, j] = gp.Ord(i) != gp.Ord(j)
    d = gp.Parameter(m, "d", [i, j], records=np.array(travel, dtype=float))
    load = gp.Parameter(m, "load", [q, i], records=np.array(demand, dtype=float))
    cap = gp.Parameter(m, "cap", [q, k], records=np.array(capacity, dtype=float))
    stay = gp.Parameter(m, "stay", i, records=service)
    early = gp.Parameter(m, "early", i, records=windows[:, 0])
    late = gp.Parameter(m, "late", i, records=windows[:, 1])
    leave_after = gp.Parameter(m, "leave_after", k, records=shifts[:, 0])
    back_by = gp.Parameter(m, "back_by", k, records=shifts[:, 1])

    x = gp.Variable(m, "x", "binary", [k, i, j], description="1 if vehicle k drives from i to j")
    x.fx[k, i, i] = 0
    start = gp.Variable(m, "start", "positive", i, description="start of service")
    start.lo[c] = early[c]
    start.up[c] = late[c]

    visit = gp.Equation(m, "visit", domain=i)
    visit[c[j]] = gp.Sum((k, arc[i, j]), x[k, i, j]) == 1
    flow = gp.Equation(m, "flow", domain=[k, i])
    flow[k, i] = gp.Sum(arc[i, j], x[k, i, j]) == gp.Sum(arc[j, i], x[k, j, i])
    depart = gp.Equation(m, "depart", domain=k)
    out = gp.Sum(c[j], x[k, "n0", j])
    depart[k] = out == 1 if use_all else out <= 1

    big = gp.Parameter(m, "big", [i, j], description="big-M of the time constraints")
    big[i, j] = gp.math.Max(0, late[i] + stay[i] + d[i, j] - early[j])
    clock = gp.Equation(m, "clock", domain=[i, j])
    clock[arc[i, j]].where[c[i] & c[j]] = start[j] >= start[i] + stay[i] + d[i, j] - big[i, j] * (
        1 - gp.Sum(k, x[k, i, j])
    )
    first = gp.Equation(m, "first", domain=i)
    first[c[i]] = start[i] >= gp.Sum(k, (leave_after[k] + d["n0", i]) * x[k, "n0", i])
    last = gp.Equation(m, "last", domain=[k, i])
    last[k, c[i]] = start[i] + stay[i] + d[i, "n0"] <= back_by[k] + (late[i] + stay[i] + d[i, "n0"]) * (
        1 - x[k, i, "n0"]
    )

    if pairs:
        pair = gp.Set(m, "pair", [i, j], records=[(nodes[a], nodes[b]) for a, b in pairs])
        same = gp.Equation(m, "same", domain=[k, i, j])
        n = gp.Alias(m, "n", i)
        same[k, pair[i, j]] = gp.Sum(arc[i, n], x[k, i, n]) == gp.Sum(arc[j, n], x[k, j, n])
        order = gp.Equation(m, "order", domain=[i, j])
        order[pair[i, j]] = start[j] >= start[i] + stay[i] + d[i, j]
        # The vehicles are identical in this case, so one capacity per commodity is enough.
        most = gp.Smax(k, cap[q, k])
        on_board = gp.Variable(m, "on_board", "positive", [q, i], description="load after the stop")
        on_board.up[q, i] = most
        carry = gp.Equation(m, "carry", domain=[q, i, j])
        carry[q, arc[i, j]].where[c[j]] = on_board[q, j] >= on_board[q, i].where[c[i]] + load[q, j] - 2 * most * (
            1 - gp.Sum(k, x[k, i, j])
        )
    else:
        fit = gp.Equation(m, "fit", domain=[q, k])
        fit[q, k] = gp.Sum(arc[i, j], load[q, j] * x[k, i, j]) <= cap[q, k]

    model = gp.Model(
        m,
        "routing",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum((k, arc[i, j]), d[i, j] * x[k, i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    routes = []
    for vehicle in range(vehicles):
        following = {a: b for v, a, b, level in x.toList() if v == f"v{vehicle}" and level > 0.5}
        stops, node = [0], following.get("n0", "n0")
        while node != "n0":
            stops.append(int(node[1:]))
            node = following[node]
        routes.append([*stops, 0] if len(stops) > 1 else [])
    return {"objective": model.objective_value, "routes": routes}
