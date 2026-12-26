"""Production plan with lead times and integer usable output (cuopt-agent/skills/max-supply/.../scripts/model.py).

Besides the base case, two of the what-if questions of the agent's test data are solved: opening stocks, and supply
that must be bought completely.
"""

import csv

import gamspy as gp
from _data import DATA

EPSILON = 1e-4  # a fractional output is truncated to the integer below


def read(name):
    with open(DATA / "max_supply" / f"{name}.csv", newline="") as file:
        return list(csv.DictReader(file))


def solve():
    items, families = read("items"), {f["family_id"]: f["is_constrained"] == "true" for f in read("families")}
    processes, inputs, outputs = read("processes"), read("process_inputs"), read("process_outputs")
    produced = sorted({row["item_id"] for row in outputs})
    weights = {row["item_id"]: float(row["priority_weight"]) for row in read("demand")}

    m = gp.Container()
    i = gp.Set(m, "i", records=[row["item_id"] for row in items], description="items")
    p = gp.Set(m, "p", records=[row["process_id"] for row in processes], description="processes")
    r = gp.Set(m, "r", records=sorted({row["resource_id"] for row in read("resources")}), description="resources")
    t = gp.Set(m, "t", records=range(1, 11), description="periods")
    s = gp.Alias(m, "s", t)
    made = gp.Set(m, "made", i, records=produced, description="produced items")
    limited = gp.Set(m, "limited", i, description="bought items with limited supply", records=[
        row["item_id"] for row in items if row["item_id"] not in produced and families[row["family_id"]]
    ])  # fmt: skip
    on = gp.Set(m, "on", [p, r], records=[(row["process_id"], row["resource_id"]) for row in read("process_resources")])
    lead = {row["process_id"]: int(row["lead_time"]) for row in processes}
    starts = gp.Set(m, "starts", [p, s, t], description="a start in s gives output in t",
                    records=[(name, a, a + n) for name, n in lead.items() for a in range(1, 11 - n)])  # fmt: skip
    hours = gp.Parameter(
        m, "hours", p, records=[(row["process_id"], float(row["hours_per_unit"])) for row in processes]
    )
    need = gp.Parameter(
        m, "need", [p, i], records=[(a["process_id"], a["item_id"], float(a["quantity"])) for a in inputs]
    )
    gives = gp.Parameter(
        m, "gives", [p, i], records=[(a["process_id"], a["item_id"], float(a["quantity"])) for a in outputs]
    )
    capacity = gp.Parameter(m, "capacity", [r, t], records=[
        (row["resource_id"], row["period"], float(row["available_hours"])) for row in read("resources")
    ])  # fmt: skip
    supply = gp.Parameter(
        m, "supply", [i, t], records=[(row["item_id"], row["period"], float(row["quantity"])) for row in read("supply")]
    )
    weight = gp.Parameter(m, "weight", i, records=list(weights.items()))
    opening = gp.Parameter(m, "opening", i, description="opening stock")

    x = gp.Variable(m, "x", "positive", [p, r, t], description="process runs")
    output = gp.Variable(m, "output", "positive", [i, t], description="output before truncation")
    used = gp.Variable(m, "used", "integer", [i, t], description="usable output")
    used.up[i, t] = 1000
    buy = gp.Variable(m, "buy", "positive", [i, t])
    stock = gp.Variable(m, "stock", "positive", [i, t], description="stock at the end of a period")

    production = gp.Equation(m, "production", domain=[i, t])
    production[made[i], t] = output[i, t] == gp.Sum(
        gp.Domain(p, r, s).where[on[p, r] & starts[p, s, t]], gives[p, i] * x[p, r, s]
    )
    truncate_up = gp.Equation(m, "truncate_up", domain=[i, t])
    truncate_up[made[i], t] = used[i, t] <= output[i, t]
    truncate_down = gp.Equation(m, "truncate_down", domain=[i, t])
    truncate_down[made[i], t] = used[i, t] >= output[i, t] - (1 - EPSILON)
    balance = gp.Equation(m, "balance", domain=[i, t])
    balance[i, t] = stock[i, t] == (
        opening[i].where[t.first]
        + stock[i, t.lag(1)]
        + used[i, t].where[made[i]]
        + buy[i, t].where[~made[i]]
        - gp.Sum(on[p, r], need[p, i] * x[p, r, t])
    )
    limit = gp.Equation(m, "limit", domain=[r, t])
    limit[r, t] = gp.Sum(on[p, r], hours[p] * x[p, r, t]) <= capacity[r, t]
    buy.up[limited, t] = supply[limited, t]
    plan = gp.Model(
        m,
        "max_supply",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum((i, t), (weight[i] * stock[i, t]).where[t.last]),
    )

    def optimum():
        plan.solve(options=gp.Options(relative_optimality_gap=0))
        assert plan.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
        return plan.objective_value

    results = {"objective": optimum()}
    opening.setRecords([("SA1", 40), ("RM1", 250), ("RM3", 180)])
    results["opening_stock"] = optimum()
    opening[i] = 0
    buy.lo[limited, t] = supply[limited, t]
    results["fixed_purchases"] = optimum()
    return results


if __name__ == "__main__":
    print(solve())
