"""Return against conditional value at risk as LP (portfolio_optimization/cvar_portfolio_optimization.ipynb).

The notebook uses 397 stocks with about 4900 daily prices and simulated scenarios. This version solves the same model
for a small instance: the 120 simulated monthly returns of five assets of the QP notebooks.
"""

import gamspy as gp
import numpy as np
from _data import load


def solve(alpha=0.95, risk_aversion=2.0):
    returns = np.array(load("cvar_scenarios")["returns"])
    m = gp.Container()
    s = gp.Set(m, "s", records=[f"s{n}" for n in range(returns.shape[0])], description="scenarios")
    i = gp.Set(m, "i", records=[f"a{n}" for n in range(returns.shape[1])], description="assets")
    r = gp.Parameter(m, "r", [s, i], records=returns)
    mu = gp.Parameter(m, "mu", i, description="annual expected return")
    mu[i] = 12 * gp.Sum(s, r[s, i]) / gp.Card(s)
    w = gp.Variable(m, "w", "positive", i, description="weights")
    var = gp.Variable(m, "var", description="value at risk")
    excess = gp.Variable(m, "excess", "positive", s, description="loss above the value at risk")

    invest = gp.Equation(m, "invest")
    invest[...] = gp.Sum(i, w[i]) == 1
    tail = gp.Equation(m, "tail", domain=s)
    tail[s] = excess[s] + var + gp.Sum(i, r[s, i] * w[i]) >= 0
    cvar = var + gp.Sum(s, excess[s]) / (gp.Card(s) * (1 - alpha))
    model = gp.Model(
        m,
        "mean_cvar",
        equations=[invest, tail],
        problem="LP",
        sense="max",
        objective=gp.Sum(i, mu[i] * w[i]) - risk_aversion * cvar,
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    weights = w.toDense()
    expected_return = float(mu.toDense() @ weights)
    return {
        "objective": model.objective_value,
        "weights": weights.tolist(),
        "expected_return": expected_return,
        "cvar": (expected_return - model.objective_value) / risk_aversion,
    }


if __name__ == "__main__":
    print(solve())
