"""p-median models, shared by the ambulance station and the shelter notebooks."""

import gamspy as gp
import numpy as np


class PMedian:
    def __init__(self, distance, weight, p):
        """Open p of the sites and assign each client to an open site at minimal weighted distance."""
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=[f"i{n}" for n in range(len(weight))], description="clients")
        self.j = j = gp.Set(m, "j", records=[f"j{n}" for n in range(distance.shape[1])], description="sites")
        d = gp.Parameter(m, "d", [i, j], records=distance)
        self.w = w = gp.Parameter(m, "w", i, records=np.array(weight))
        self.x = x = gp.Variable(m, "x", "binary", [i, j], description="1 if client i goes to site j")
        self.y = y = gp.Variable(m, "y", "binary", j, description="1 if site j is open")
        assign = gp.Equation(m, "assign", domain=i)
        assign[i] = gp.Sum(j, x[i, j]) == 1
        link = gp.Equation(m, "link", domain=[i, j])
        link[i, j] = x[i, j] <= y[j]
        count = gp.Equation(m, "count")
        count[...] = gp.Sum(j, y[j]) == p
        self.base = [assign, link, count]
        self.cost = gp.Sum((i, j), w[i] * d[i, j] * x[i, j])

    def solve(self, name, extra=()):
        model = gp.Model(self.m, name, equations=[*self.base, *extra], problem="MIP", sense="min", objective=self.cost)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
        return {
            "objective": model.objective_value,
            "open": [int(site[1:]) for site, level in self.y.toList() if level > 0.5],
        }
