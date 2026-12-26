"""LP and MILP with two variables (sample_lp_sever_notebooks/linear-programming.ipynb and three more).

The four notebooks send the same two problems to a cuOpt server, once from the algebraic API and once as sparse
matrices.
"""

import gamspy as gp


def solve():
    results = {}
    for name, kind in {"linear": "positive", "mixed_integer": "integer"}.items():
        m = gp.Container()
        x = gp.Variable(m, "x", kind)
        y = gp.Variable(m, "y", "positive")
        minimum = gp.Equation(m, "minimum")
        minimum[...] = 2 * x + 4 * y >= 230
        capacity = gp.Equation(m, "capacity")
        capacity[...] = 3 * x + 2 * y <= 190
        problem = "LP" if name == "linear" else "MIP"
        model = gp.Model(
            m, "small", equations=[minimum, capacity], problem=problem, sense="max", objective=5 * x + 3 * y
        )
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
        results[name] = {"objective": model.objective_value, "x": [float(x.toValue()), float(y.toValue())]}
    return results


if __name__ == "__main__":
    print(solve())
