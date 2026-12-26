"""Labor cost against coverage and against fairness (workforce_optimization_multiobjective.ipynb).

Both frontiers come from an epsilon-constraint sweep. The limits are parameters, so each model is built once.
"""

import gamspy as gp
from _workforce import REQUIRED, Workforce


def solve():
    model = Workforce()
    m, w, s, can, x = model.m, model.w, model.s, model.can, model.x
    covered = gp.Sum(can[w, s], x[w, s])
    no_overstaffing = gp.Equation(m, "no_overstaffing", domain=s)
    no_overstaffing[s] = gp.Sum(can[w, s], x[w, s]) <= model.required[s]
    floor = gp.Parameter(m, "floor", description="staffed positions required")
    coverage = gp.Equation(m, "coverage")
    coverage[...] = covered >= floor
    cap = gp.Parameter(m, "cap", description="shifts per worker")
    fairness = gp.Equation(m, "fairness", domain=w)
    fairness[w] = gp.Sum(can[w, s], x[w, s]) <= cap

    most = round(model.optimize("most", [no_overstaffing], covered, "max")())
    solve_coverage = model.optimize("cost_coverage", [no_overstaffing, coverage])
    frontier = []
    for level in range(most + 1):
        floor[...] = level
        frontier.append([level, solve_coverage()])
    solve_fairness = model.optimize("cost_fairness", [model.staffed, fairness])
    fair = []
    for level in range(len(REQUIRED), 0, -1):
        cap[...] = level
        cost = solve_fairness()
        if cost is None:  # still fewer shifts per worker cannot be feasible either
            break
        fair.append([level, cost])
    return {"coverage": frontier, "fairness": fair}


if __name__ == "__main__":
    print(solve())
