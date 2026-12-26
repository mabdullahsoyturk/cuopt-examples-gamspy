"""Diet problem in whole servings, then with a limit on dairy (diet_optimization/diet_optimization_milp.ipynb)."""

import gamspy as gp
from _diet import build


def solve():
    m, buy, at_least, at_most, cost = build("integer")
    dairy = gp.Equation(m, "dairy")
    dairy[...] = buy["milk"] + buy["ice cream"] <= 11
    results = {}
    for name, equations in {"base": [at_least, at_most], "dairy_limit": [at_least, at_most, dairy]}.items():
        model = gp.Model(m, name, equations=equations, problem="MIP", sense="min", objective=cost)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
        results[name] = {"objective": model.objective_value, "servings": dict(buy.toList())}
    return results


if __name__ == "__main__":
    print(solve())
