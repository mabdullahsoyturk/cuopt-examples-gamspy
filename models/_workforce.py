"""Workers, shifts and assignment variables of the two workforce notebooks."""

import gamspy as gp

REQUIRED = {"Mon1": 3, "Tue2": 2, "Wed3": 4, "Thu4": 2, "Fri5": 5, "Sat6": 3, "Sun7": 4,
            "Mon8": 2, "Tue9": 2, "Wed10": 3, "Thu11": 4, "Fri12": 5, "Sat13": 7, "Sun14": 5}  # fmt: skip
PAY = {"Amy": 10, "Bob": 12, "Cathy": 10, "Dan": 8, "Ed": 8, "Fred": 9, "Gu": 11}
AVAILABLE = {
    "Amy": "Tue2 Wed3 Fri5 Sun7 Tue9 Wed10 Thu11 Fri12 Sat13 Sun14",
    "Bob": "Mon1 Tue2 Fri5 Sat6 Mon8 Thu11 Sat13 Sun14",
    "Cathy": "Wed3 Thu4 Fri5 Sun7 Mon8 Tue9 Wed10 Thu11 Fri12 Sat13 Sun14",
    "Dan": "Tue2 Wed3 Fri5 Sat6 Mon8 Tue9 Wed10 Thu11 Fri12 Sat13 Sun14",
    "Ed": "Mon1 Tue2 Wed3 Thu4 Fri5 Sun7 Mon8 Tue9 Thu11 Sat13 Sun14",
    "Fred": "Mon1 Tue2 Wed3 Sat6 Mon8 Tue9 Fri12 Sat13 Sun14",
    "Gu": "Mon1 Tue2 Wed3 Fri5 Sat6 Sun7 Mon8 Tue9 Wed10 Thu11 Fri12 Sat13 Sun14",
}


class Workforce:
    def __init__(self):
        self.m = m = gp.Container()
        self.w = w = gp.Set(m, "w", records=list(PAY), description="workers")
        self.s = s = gp.Set(m, "s", records=list(REQUIRED), description="shifts")
        pairs = [(worker, shift) for worker, shifts in AVAILABLE.items() for shift in shifts.split()]
        self.can = can = gp.Set(m, "can", [w, s], records=pairs, description="worker is available for the shift")
        self.required = gp.Parameter(m, "required", s, records=list(REQUIRED.items()))
        pay = gp.Parameter(m, "pay", w, records=list(PAY.items()))
        self.x = x = gp.Variable(m, "x", "binary", [w, s])
        self.cost = gp.Sum(can[w, s], pay[w] * x[w, s])
        self.staffed = gp.Equation(m, "staffed", domain=s)
        self.staffed[s] = gp.Sum(can[w, s], x[w, s]) == self.required[s]

    def optimize(self, name, equations, objective=None, sense="min"):
        """Return a function that solves the model with the current parameter values."""
        objective = self.cost if objective is None else objective
        model = gp.Model(self.m, name, equations=equations, problem="MIP", sense=sense, objective=objective)

        def solve():
            """Return the objective value, or None if there is no feasible plan."""
            model.solve(options=gp.Options(relative_optimality_gap=0))
            if model.status in (gp.ModelStatus.InfeasibleGlobal, gp.ModelStatus.IntegerInfeasible):
                return None
            assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer), model.status
            return model.objective_value

        return solve
