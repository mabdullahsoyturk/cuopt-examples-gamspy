"""Build oracle/expected.json from the results of run_notebooks.py and routing_reference.py and from printed values.

python oracle/make_expected.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "notebook_results.json").read_text())
ROUTES = json.loads((HERE / "routing_results.json").read_text())
STAND_IN = "Model code of the notebook, solved with {} instead of cuOpt."
expected = {}


def add(model, source, kind, values, **more):
    expected[f"models/{model}.py"] = {"source": source, "kind": kind, **more, "expected": values}


def derived(model, source, values, note="", solver="HiGHS", **more):
    add(model, source, "derived", values, note=" ".join([STAND_IN.format(solver), note]).strip(), **more)


derived(
    "car_rental_optimization_milp",
    "car_rental_optimization/car_rental_optimization_milp.ipynb",
    {"objective": R["car_rental"]["objective"]},
    "Fleets of 72 and of 73 cars are equally good.",
)
lp = R["diet_lp"]
assert abs(lp["objective"] - R["diet_cvxpy"]) < 1e-9
nutrients = ("calories", "protein", "fat", "sodium")
derived(
    "diet_optimization_lp",
    "diet_optimization/diet_optimization_lp.ipynb, CVXPY_integration_example/diet_optimization.ipynb",
    {
        "objective": lp["objective"],
        "servings": lp["x"],
        "dual_min": {n: lp["duals"][f"min_{n}"] for n in nutrients},
        "dual_max": {n: lp["duals"].get(f"max_{n}", 0) for n in nutrients if n != "protein"},
        "reduced_costs": lp["reduced_costs"],
    },
)
base, dairy = R["diet_milp"]
derived(
    "diet_optimization_milp",
    "diet_optimization/diet_optimization_milp.ipynb",
    {
        "base": {"objective": base["objective"], "servings": base["x"]},
        "dairy_limit": {"objective": dairy["objective"], "servings": dairy["x"]},
    },
)
pulp = "PuLP_integration_example"
derived("production_planning_example_pulp", f"{pulp}/Production_Planning_Example_Pulp.ipynb", R["production_planning"])
derived(
    "simple_lp_pulp",
    f"{pulp}/Simple_LP_pulp.ipynb",
    {"objective": R["simple_lp"]["objective"]},
    "The optimal x is not unique, so only the objective is compared.",
)
derived("simple_mip_pulp", f"{pulp}/Simple_MIP_pulp.ipynb", R["simple_mip"], "The notebook states x = 10, y = 0.")
derived("sudoku_pulp", f"{pulp}/Sudoku_pulp.ipynb", {"grid": R["sudoku"]})
derived(
    "p_median_problem",
    "Pyomo_integration_example/p_median_problem.ipynb",
    {"uncapacitated": {"objective": R["p_median"][0]}, "capacitated": {"objective": R["p_median"][1]}},
)
add(
    "transport_cuopt",
    "GAMSPy_integration_example/transport_cuopt.ipynb",
    "published",
    {"objective": 153.675},
    note="Saved output of the notebook. The shipments are not unique.",
)
add(
    "server_linear_programming",
    "sample_lp_sever_notebooks/*.ipynb",
    "published",
    {"linear": {"objective": 303.75, "x": [37.5, 38.75]}, "mixed_integer": {"objective": 303.5, "x": [37, 39.5]}},
)
add(
    "capacitated_emergency_shelter",
    "emergency_management/capacitated_emergency_shelter.ipynb",
    "published",
    {
        "classic": {"objective": 7708.732, "open": [10, 14, 24, 28, 31, 32, 43, 48]},
        "capacitated": {"objective": 7982.988},
        "preselected": {"objective": 8552.286},
        "filled": {"objective": 8814.721},
    },
    atol=6e-4,
    rtol=1e-9,
    note="Saved cuOpt output with three decimals; cuOpt reports all four as optimal.",
)
workforce = "workforce_optimization/workforce_optimization"
derived(
    "workforce_optimization_milp",
    f"{workforce}_milp.ipynb",
    {"objective": R["workforce"][0], "objective_weekly_limit": R["workforce"][1]},
)
derived("workforce_optimization_multiobjective", f"{workforce}_multiobjective.ipynb", R["workforce_frontier"])
qp, frontier = R["qp_portfolio"], R["qp_frontier"]
derived(
    "qp_portfolio_optimization",
    "portfolio_optimization/QP_portfolio_optimization.ipynb",
    {
        "minimum_variance": {"weights": qp["weights_mv"], "volatility": qp["vol_mv"]},
        "frontier_volatility": qp["frontier_vols"],
        "return_5_percent": {"weights": qp["weights_5pct"], "volatility": qp["vol_5pct"]},
        "interactive_default": {"volatility": qp["explore"]},
        "return_6_percent_safe_20": {"weights": qp["w_scenario"], "volatility": qp["v_scenario"]},
    },
    solver="Clarabel",
)
derived(
    "qp_portfolio_frontier_duals",
    "portfolio_optimization/QP_portfolio_frontier_duals.ipynb",
    {"return": frontier["rets"], "volatility": frontier["vols"], "dual": frontier["duals"]},
    solver="Clarabel",
)
derived(
    "cvar_portfolio_optimization",
    "portfolio_optimization/cvar_portfolio_optimization.ipynb",
    R["cvar"],
    "The function of the notebook was called with the small data set of the translation.",
)
supplier = R["supplier"]
derived(
    "supplier_sourcing_frontier_duals",
    "supplier_selection/supplier_sourcing_frontier_duals.ipynb",
    {
        "base": {"concentration": supplier["base"]["concentration"], "weights": supplier["base"]["weights"]},
        "concentration": supplier["concs"],
        "reliability": supplier["rels"],
        "dual": supplier["duals"],
    },
    solver="Clarabel",
)
derived(
    "max_supply",
    "cuopt-agent/skills/max-supply/generic-max-supply/scripts/model.py",
    {"objective": R["max_supply"], "opening_stock": 3580065, "fixed_purchases": 3460064},
    "The two what-if values are published in cuopt-agent/cuopt_agent/data/max_supply_what_ifs/eval.",
)
cp_sat = "Data of the notebook, solved with an independent CP-SAT model (oracle/routing_reference.py)."
add(
    "cvrp_daily_deliveries",
    "last_mile_delivery/cvrp_daily_deliveries.ipynb",
    "derived",
    {
        "any_number_of_vehicles": {"objective": ROUTES["daily"]},
        "all_vehicles": {"objective": ROUTES["daily_all_vehicles"]},
    },
    note=cp_sat,
)
add(
    "cvrptw_service_team_routing",
    "last_mile_delivery/cvrptw_service_team_routing.ipynb, "
    "routing_optimization_over_server/cvrptw_service_team_routing.ipynb",
    "derived",
    {"objective": ROUTES["team"]},
    note=cp_sat,
)
add(
    "intra_factory_transport",
    "intra-factory_transport/intra-factory_transport.ipynb",
    "derived",
    {"objective": ROUTES["factory"]},
    note=cp_sat,
)
add(
    "cvrptw_benchmark_gehring_homberger",
    "last_mile_delivery/cvrptw_benchmark_gehring_homberger.ipynb, "
    "routing_optimization_over_server/cvrptw_benchmark_gehring_homberger.ipynb",
    "derived",
    {"objective": ROUTES["benchmark"]},
    note="First 25 of 1000 customers. " + cp_sat,
)
(HERE / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
print(len(expected), "models")
