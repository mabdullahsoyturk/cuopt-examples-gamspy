"""Fleet size and positioning of rental cars over a week (car_rental_optimization_milp.ipynb)."""

import gamspy as gp
import numpy as np

LOCATIONS = ["Airport", "Downtown", "Suburb_A", "Suburb_B"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
REVENUE = np.array([120, 100, 80, 75])
CAR_COST = 240  # per car and week
TRANSFER_COST = np.array([[0, 50, 40, 45], [50, 0, 30, 35], [40, 30, 0, 25], [45, 35, 25, 0]])
DEMAND = np.array(
    [
        [25, 15, 10, 8],
        [20, 18, 12, 10],
        [22, 20, 11, 9],
        [24, 16, 13, 11],
        [30, 22, 15, 12],
        [35, 25, 18, 14],
        [28, 20, 14, 10],
    ]
)


def solve():
    m = gp.Container()
    d = gp.Set(m, "d", records=DAYS, description="days")
    i = gp.Set(m, "i", records=LOCATIONS, description="locations")
    j = gp.Alias(m, "j", i)
    revenue = gp.Parameter(m, "revenue", i, records=REVENUE)
    cost = gp.Parameter(m, "cost", [i, j], records=TRANSFER_COST)
    demand = gp.Parameter(m, "demand", [d, i], records=DEMAND)

    fleet = gp.Variable(m, "fleet", "integer")
    fleet.up = 500
    available = gp.Variable(m, "available", "positive", [d, i])
    available.up[d, i] = 500
    rented = gp.Variable(m, "rented", "positive", [d, i])
    rented.up[d, i] = demand[d, i]
    move = gp.Variable(m, "move", "positive", [d, i, j], description="cars moved overnight from i to j")
    move.up[d, i, j] = 100
    move.fx[d, i, i] = 0

    rental_limit = gp.Equation(m, "rental_limit", domain=[d, i])
    rental_limit[d, i] = rented[d, i] <= available[d, i]
    fleet_limit = gp.Equation(m, "fleet_limit", domain=d)
    fleet_limit[d] = gp.Sum(i, available[d, i]) <= fleet
    flow = gp.Equation(m, "flow", domain=[d, i])
    yesterday = d.lag(1)
    flow[d, i].where[~d.first] = available[d, i] == available[yesterday, i] + gp.Sum(j, move[yesterday, j, i]) - gp.Sum(
        j, move[yesterday, i, j]
    )
    profit = (
        gp.Sum((d, i), revenue[i] * rented[d, i]) - CAR_COST * fleet - gp.Sum((d, i, j), cost[i, j] * move[d, i, j])
    )
    model = gp.Model(
        m, "rental", equations=[rental_limit, fleet_limit, flow], problem="MIP", sense="max", objective=profit
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {
        "objective": model.objective_value,
        "fleet_size": float(fleet.toValue()),
        "rented": rented.toDense().tolist(),
    }


if __name__ == "__main__":
    print(solve())
