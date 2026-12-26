"""Random LP with 10 variables and 15 constraints (PuLP_integration_example/Simple_LP_pulp.ipynb)."""

import gamspy as gp
import numpy as np
from _data import load


def solve():
    data = load("simple_lp")
    m = gp.Container()
    i = gp.Set(m, "i", records=[f"r{n}" for n in range(15)])
    j = gp.Set(m, "j", records=[f"x{n}" for n in range(10)])
    a = gp.Parameter(m, "a", [i, j], records=np.array(data["A"]))
    b = gp.Parameter(m, "b", i, records=np.array(data["b"]))
    c = gp.Parameter(m, "c", j, records=np.array(data["c"]))
    x = gp.Variable(m, "x", domain=j)
    limit = gp.Equation(m, "limit", domain=i)
    limit[i] = gp.Sum(j, a[i, j] * x[j]) <= b[i]
    model = gp.Model(m, "simple", equations=[limit], problem="LP", sense="min", objective=gp.Sum(j, c[j] * x[j]))
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
