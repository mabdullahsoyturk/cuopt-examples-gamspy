"""One integer and one continuous variable (PuLP_integration_example/Simple_MIP_pulp.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    x = gp.Variable(m, "x", "integer")
    x.lo, x.up = -100, 15  # free below in the notebook; the optimum is far from this bound
    y = gp.Variable(m, "y", "positive")
    total = gp.Equation(m, "total")
    total[...] = x + y >= 10
    model = gp.Model(m, "mix", equations=[total], problem="MIP", sense="min", objective=2 * x + 3 * y)
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {"objective": model.objective_value, "x": [float(x.toValue()), float(y.toValue())]}


if __name__ == "__main__":
    print(solve())
