"""Diet problem with duals and reduced costs (diet_optimization/diet_optimization_lp.ipynb).

The CVXPY notebook (CVXPY_integration_example/diet_optimization.ipynb) solves the same linear program.
"""

import gamspy as gp
from _diet import build


def solve():
    m, buy, at_least, at_most, cost = build("positive")
    model = gp.Model(m, "diet", equations=[at_least, at_most], problem="LP", sense="min", objective=cost)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "servings": dict(buy.toList()),
        "dual_min": dict(at_least.toList("marginal")),
        "dual_max": dict(at_most.toList("marginal")),
        "reduced_costs": dict(buy.toList("marginal")),
    }


if __name__ == "__main__":
    print(solve())
