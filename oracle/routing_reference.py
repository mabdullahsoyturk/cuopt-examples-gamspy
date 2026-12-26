"""Solve the routing problems with CP-SAT; the notebooks have no saved results and cuOpt needs a GPU.

    python oracle/routing_reference.py

One circuit per vehicle, times and distances as integers. The costs are recomputed from the routes with the
original numbers. Only the data are taken from the models.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from ortools.sat.python import cp_model

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
SCALE = 10_000


def solve(travel, demand, capacity, windows=None, service=None, shifts=None, pairs=(), use_all=False):
    travel = np.array(travel, dtype=float)
    size, vehicles = len(travel), len(capacity[0])
    horizon = int(SCALE * travel.max() * size)
    cost = np.rint(SCALE * travel).astype(int)
    model = cp_model.CpModel()
    windows = [(0, horizon / SCALE)] * size if windows is None else windows
    service = [0] * size if service is None else service
    shifts = [(0, horizon / SCALE)] * vehicles if shifts is None else shifts
    start = [model.new_int_var(round(SCALE * a), round(SCALE * b), "") for a, b in windows]
    x, visited = {}, {}
    for k in range(vehicles):
        arcs = []
        for i in range(size):
            visited[k, i] = model.new_bool_var("")
            arcs.append((i, i, visited[k, i].negated()))
        for i, j in itertools.permutations(range(size), 2):
            x[k, i, j] = literal = model.new_bool_var("")
            arcs.append((i, j, literal))
            after = cost[i, j] + round(SCALE * service[i])
            if i and j:
                model.add(start[j] >= start[i] + after).only_enforce_if(literal)
            elif j:
                model.add(start[j] >= round(SCALE * shifts[k][0]) + after).only_enforce_if(literal)
            else:
                model.add(start[i] + after <= round(SCALE * shifts[k][1])).only_enforce_if(literal)
        model.add_circuit(arcs)
        for i in range(1, size):
            model.add_implication(visited[k, i], visited[k, 0])
        if use_all:
            model.add(visited[k, 0] == 1)
        for row, limits in zip(demand, capacity):
            if not pairs:
                model.add(sum(row[i] * visited[k, i] for i in range(size)) <= limits[k])
    for i in range(1, size):
        model.add_exactly_one(visited[k, i] for k in range(vehicles))
    for a, b in pairs:
        model.add(start[b] >= start[a] + cost[a, b] + round(SCALE * service[a]))
        for k in range(vehicles):
            model.add(visited[k, a] == visited[k, b])
    if pairs:  # load after each stop
        load = [model.new_int_var(0, capacity[0][0], "") for _ in range(size)]
        model.add(load[0] == 0)
        for (_, i, j), literal in x.items():
            if j:
                model.add(load[j] == load[i] + demand[0][j]).only_enforce_if(literal)
    model.minimize(sum(int(cost[i, j]) * literal for (_, i, j), literal in x.items()))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 4
    assert solver.solve(model) == cp_model.OPTIMAL
    return float(sum(travel[i, j] for (_, i, j), literal in x.items() if solver.value(literal)))


def main():
    import _homberger_file as homberger
    import cvrp_daily_deliveries as daily
    import cvrptw_service_team_routing as team
    import intra_factory_transport as factory

    data = (daily.DISTANCE, daily.DEMAND, daily.CAPACITY)
    results = {"daily": solve(*data), "daily_all_vehicles": solve(*data, use_all=True)}
    results["team"] = solve(team.TIME, team.DEMAND, team.CAPACITY, team.WINDOWS, team.SERVICE, team.SHIFTS)
    results["factory"] = solve(**factory.instance())
    table = np.array(homberger.customers("C1_10_1", 25))
    distance = np.linalg.norm(table[:, None, 1:3] - table[None, :, 1:3], axis=2)
    vehicles = 12  # the optimal solution uses nine
    results["benchmark"] = solve(
        distance, [[int(q) for q in table[:, 3]]], [[200] * vehicles], table[:, 4:6].tolist(), table[:, 6].tolist()
    )
    (HERE / "routing_results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(results)


if __name__ == "__main__":
    main()
