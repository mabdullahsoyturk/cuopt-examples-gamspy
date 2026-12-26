"""Minimum variance portfolio with optional floors, for the simulated assets of the QP notebooks."""

import gamspy as gp
import numpy as np
from _data import load


class MinimumVariance:
    def __init__(self):
        data = load("portfolio")
        self.mean, self.covariance = np.array(data["mean"]), np.array(data["covariance"])
        m = gp.Container()
        i = gp.Set(m, "i", records=data["assets"], description="assets")
        j = gp.Alias(m, "j", i)
        mu = gp.Parameter(m, "mu", i, records=self.mean)
        sigma = gp.Parameter(m, "sigma", [i, j], records=self.covariance)
        safe = gp.Set(m, "safe", i, records=["Cash", "Bond"])
        self.i, self.w = i, gp.Variable(m, "w", "positive", i, description="weights")
        self.target = gp.Parameter(m, "target", description="required return")
        self.safe_share = gp.Parameter(m, "safe_share", description="required share of cash and bonds")

        invest = gp.Equation(m, "invest")
        invest[...] = gp.Sum(i, self.w[i]) == 1
        self.earn = gp.Equation(m, "earn")
        self.earn[...] = gp.Sum(i, mu[i] * self.w[i]) >= self.target
        keep_safe = gp.Equation(m, "keep_safe")
        keep_safe[...] = gp.Sum(safe[i], self.w[i]) >= self.safe_share
        self.model = gp.Model(
            m,
            "variance",
            equations=[invest, self.earn, keep_safe],
            problem="QCP",
            sense="min",
            objective=gp.Sum((i, j), self.w[i] * sigma[i, j] * self.w[j]),
        )

    def solve(self, target=-1.0, max_weight=1.0, safe_share=0.0):
        """The default target is below every possible return and does not bind."""
        self.target[...], self.safe_share[...] = target, safe_share
        self.w.up[self.i] = max_weight
        self.model.solve(solver="CONOPT")
        assert self.model.status in (gp.ModelStatus.OptimalLocal, gp.ModelStatus.OptimalGlobal)
        weights = self.w.toDense()
        return {
            "weights": weights.tolist(),
            "return": float(self.mean @ weights),
            "volatility": float(np.sqrt(weights @ self.covariance @ weights)),
            "dual": float(self.earn.toDense("marginal")),
        }
