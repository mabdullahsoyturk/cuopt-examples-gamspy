"""Cheapest staffing of 14 shifts, then with at most four shifts per week (workforce_optimization_milp.ipynb)."""

import gamspy as gp
from _workforce import Workforce


def solve():
    model = Workforce()
    m, w, s, can, x = model.m, model.w, model.s, model.can, model.x
    week = gp.Set(m, "week", records=["week1", "week2"])
    in_week = gp.Set(
        m, "in_week", [week, s], records=[(f"week{1 + n // 7}", shift) for n, shift in enumerate(s.toList())]
    )
    weekly_limit = gp.Equation(m, "weekly_limit", domain=[w, week])
    weekly_limit[w, week] = gp.Sum(in_week[week, s].where[can[w, s]], x[w, s]) <= 4
    return {
        "objective": model.optimize("base", [model.staffed])(),
        "objective_weekly_limit": model.optimize("limited", [model.staffed, weekly_limit])(),
    }


if __name__ == "__main__":
    print(solve())
