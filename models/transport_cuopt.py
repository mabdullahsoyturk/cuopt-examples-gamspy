"""The transportation problem of the GAMSPy quick start (GAMSPy_integration_example/transport_cuopt.ipynb).

Upstream is already written in GAMSPy and calls cuOpt as solver; this version uses the default LP solver.
"""

import gamspy as gp
import numpy as np


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=["seattle", "san-diego"], description="plants")
    j = gp.Set(m, "j", records=["new-york", "chicago", "topeka"], description="markets")
    a = gp.Parameter(m, "a", i, records=np.array([350, 600]), description="supply (cases)")
    b = gp.Parameter(m, "b", j, records=np.array([325, 300, 275]), description="demand (cases)")
    d = gp.Parameter(m, "d", [i, j], records=np.array([[2.5, 1.7, 1.8], [2.5, 1.8, 1.4]]), description="1000 miles")
    c = gp.Parameter(m, "c", [i, j], description="1000 USD per case")
    c[i, j] = 90 * d[i, j] / 1000
    x = gp.Variable(m, "x", "positive", [i, j])

    supply = gp.Equation(m, "supply", domain=i)
    supply[i] = gp.Sum(j, x[i, j]) <= a[i]
    demand = gp.Equation(m, "demand", domain=j)
    demand[j] = gp.Sum(i, x[i, j]) >= b[j]
    model = gp.Model(
        m,
        "transport",
        equations=[supply, demand],
        problem="LP",
        sense="min",
        objective=gp.Sum((i, j), c[i, j] * x[i, j]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
