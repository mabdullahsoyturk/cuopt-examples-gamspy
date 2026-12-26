"""Run the cuOpt notebooks without a GPU and record their results.

    python oracle/run_notebooks.py <checkout of NVIDIA/cuopt-examples>

The model code of the notebooks is executed as it is, but another solver stands in for cuOpt: the package cuopt_shim
in this folder offers the cuOpt modeling API on top of HiGHS (Clarabel for QPs), and the modeling languages get HiGHS
instead of cuOpt through the replacements below. Setup cells (GPU check, pip) are skipped. The script writes
oracle/notebook_results.json and the random data of the notebooks to data/.
"""

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(sys.argv[1]).resolve()
sys.modules.setdefault("IPython.display", MagicMock())

REPLACE = {
    "CUOPT(msg=0)": "HiGHS(msg=False, gapRel=0)",
    'pyo.SolverFactory("cuopt")': 'pyo.SolverFactory("appsi_highs")',
    'solver="CUOPT"': 'solver="HIGHS"',
}
SETUP = re.compile(r"check_gpu|pip (un)?install|nvidia-smi")


def run(notebook, cells=None):
    """Execute the code cells; return the namespace and the namespace values after each cell on request."""
    space = {"__name__": "__main__", "display": lambda *args: None}
    for index, cell in enumerate(json.loads((UPSTREAM / notebook).read_text())["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or SETUP.search(source) or (cells and index not in cells):
            continue
        for old, new in REPLACE.items():
            source = source.replace(old, new)
        source = "\n".join(line for line in source.split("\n") if not line.lstrip().startswith(("%", "!")))
        exec(compile(source, f"{notebook}[{index}]", "exec"), space)
        plt.close("all")
        yield index, space


def finish(notebook, cells=None):
    return list(run(notebook, cells))[-1][1]


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def save_data(name, **values):
    (HERE.parent / "data" / f"{name}.json").write_text(json.dumps(plain(values), indent=1) + "\n")


def cuopt_solution(problem):
    return {
        "objective": problem.ObjValue,
        "x": {v.VariableName: v.Value for v in problem.variables},
        "duals": {c.ConstraintName: c.DualValue for c in problem.constraints},
        "reduced_costs": {v.VariableName: v.ReducedCost for v in problem.variables},
    }


results = {}


def main():
    print("p-median")
    path = "Pyomo_integration_example/p_median_problem.ipynb"
    results["p_median"] = []
    for index, space in run(path):
        if index in (9, 12):
            results["p_median"].append(space["pyo"].value(space["m"].obj))
    save_data("p_median", **{k: list(space[k].values()) for k in ("client_xy", "site_xy", "w")})

    # Only now: Pyomo would try to load the stand-in as the real cuOpt.
    sys.path.insert(0, str(HERE / "cuopt_shim"))

    print("diet")
    results["diet_lp"] = cuopt_solution(finish("diet_optimization/diet_optimization_lp.ipynb")["problem"])
    snapshots = [
        cuopt_solution(space["problem"])
        for index, space in run("diet_optimization/diet_optimization_milp.ipynb")
        if index in (16, 20)
    ]
    results["diet_milp"] = [{k: s[k] for k in ("objective", "x")} for s in snapshots]
    results["diet_cvxpy"] = finish("CVXPY_integration_example/diet_optimization.ipynb")["problem"].value

    print("car rental")
    problem = finish("car_rental_optimization/car_rental_optimization_milp.ipynb")["problem"]
    results["car_rental"] = {"objective": problem.ObjValue, "fleet_size": problem.variables[0].Value}

    print("PuLP")
    space = finish("PuLP_integration_example/Production_Planning_Example_Pulp.ipynb")
    results["production_planning"] = {
        "objective": space["problem"].objective.value(),
        "x": [space[name].varValue for name in ("x1", "x2", "y")],
    }
    space = finish("PuLP_integration_example/Simple_LP_pulp.ipynb")
    results["simple_lp"] = {"objective": space["prob"].objective.value(), "x": space["x_vals"]}
    save_data("simple_lp", c=space["c"], A=space["A"], b=space["b"])
    space = finish("PuLP_integration_example/Simple_MIP_pulp.ipynb")
    results["simple_mip"] = {"objective": space["problem"].objective.value(),
                             "x": [space["x"].varValue, space["y"].varValue]}  # fmt: skip
    space = finish("PuLP_integration_example/Sudoku_pulp.ipynb")
    digits = range(1, 10)
    results["sudoku"] = [
        [next(v for v in digits if space["choices"][v][r][c].varValue > 0.5) for c in digits] for r in digits
    ]

    print("workforce")
    path = "workforce_optimization/workforce_optimization_milp.ipynb"
    results["workforce"] = [space["problem"].ObjValue for index, space in run(path) if index in (15, 21)]
    space = finish("workforce_optimization/workforce_optimization_multiobjective.ipynb")
    results["workforce_frontier"] = {"coverage": space["frontier"], "fairness": space["fair"]}

    print("portfolio")
    space = finish("portfolio_optimization/QP_portfolio_frontier_duals.ipynb")
    results["qp_frontier"] = {name: space[name] for name in ("rets", "vols", "duals")}
    save_data("portfolio", assets=space["assets"], mean=space["mean_returns"], covariance=space["cov_matrix"])
    returns = space["returns"]
    space = finish("portfolio_optimization/QP_portfolio_optimization.ipynb")
    assert np.allclose(returns, space["returns"], rtol=1e-12)
    names = (
        "weights_mv",
        "vol_mv",
        "frontier_vols",
        "frontier_rets",
        "weights_5pct",
        "vol_5pct",
        "w_scenario",
        "v_scenario",
    )
    results["qp_portfolio"] = {name: space[name] for name in names}
    results["qp_portfolio"]["explore"] = space["solve_min_variance_qp"](
        space["cov_matrix"], space["mean_returns"], target_return=0.05, max_weight=0.6, min_safe_alloc=0.1,
        safe_indices=[0, 3],
    )[2]  # fmt: skip

    print("CVaR")  # the function of the notebook with the simulated returns of the QP notebook
    space = finish("portfolio_optimization/cvar_portfolio_optimization.ipynb", cells=(5, 6, 8, 17))
    mu = returns.mean(axis=0) * 12
    probabilities = np.full(len(returns), 1 / len(returns))
    weights, cvar, expected, problem = space["solve_cvar_portfolio"](
        returns, probabilities, mu, alpha=0.95, lambda_risk=2.0
    )
    results["cvar"] = {"objective": problem.ObjValue, "weights": weights, "cvar": cvar, "expected_return": expected}
    save_data("cvar_scenarios", returns=returns)

    print("supplier selection")
    space = finish("supplier_selection/supplier_sourcing_frontier_duals.ipynb")
    names = ("rels", "concs", "duals")
    results["supplier"] = {"base": space["base"], "targets": space["targets"], **{n: space[n] for n in names}}
    save_data("suppliers", **{k: space[k] for k in ("suppliers", "region_of", "reliability", "unit_cost")},
              concentration=space["concentration"])  # fmt: skip

    print("shelter data")
    path = "emergency_management/capacitated_emergency_shelter.ipynb"
    source = "".join(json.loads((UPSTREAM / path).read_text())["cells"][12]["source"])
    space = finish(path, cells=(4, 6))
    exec("\n".join(line for line in source.split("\n") if line.startswith(("np.random", "shelter_capacity"))), space)
    save_data("shelters", **{k: space[k] for k in ("zone_coords", "shelter_coords", "population_demand",
                                                   "shelter_capacity")})  # fmt: skip

    print("max supply")
    scripts = UPSTREAM / "cuopt-agent/skills/max-supply/generic-max-supply/scripts"
    sys.path.insert(0, str(scripts))
    import cuopt.linear_programming.problem as api

    class Recorded(api.Problem):
        def solve(self, settings=None):
            super().solve(settings)
            results["max_supply"] = self.ObjValue

    api.Problem = Recorded
    source = (scripts / "model.py").read_text().replace("solver_settings.solver_settings", "solver_settings")
    exec(compile(source, "model.py", "exec"), {"__name__": "__main__", "__file__": str(scripts / "model.py")})
    (HERE / "notebook_results.json").write_text(json.dumps(plain(results), indent=1) + "\n")


if __name__ == "__main__":
    (HERE.parent / "data").mkdir(exist_ok=True)
    os.chdir(tempfile.mkdtemp())
    main()
