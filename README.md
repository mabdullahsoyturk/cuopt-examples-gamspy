# cuOpt examples in GAMSPy

GAMSPy translations of the optimization models in
[NVIDIA cuOpt Examples](https://github.com/NVIDIA/cuopt-examples): diet, car rental, workforce scheduling, supplier selection,
portfolio optimization, emergency shelters, production planning with lead times, vehicle routing and
the small examples for the modeling languages.

Translated from `NVIDIA/cuopt-examples` at commit `f0ef9cb3779037b8ef21197c4310ab659c4109f4`.
This is an independent adaptation, not affiliated with or endorsed by NVIDIA.

## Usage

```sh
uv sync
uv run python models/car_rental_optimization_milp.py   # run one model
uv run pytest -n 4                                     # compare every model with its reference value
```

The models use the default GAMSPy solvers on the CPU. They do not need cuOpt or a GPU.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares them with `oracle/expected.json`.
cuOpt needs an NVIDIA GPU, so the notebooks could not be run with cuOpt itself. The reference values are

- published: printed cuOpt results in the notebooks;
- derived: computed without GAMSPy by one of two scripts.
  `oracle/run_notebooks.py` executes the model code of the notebooks with other solvers: a small stand-in
  for the cuOpt modeling API calls HiGHS (Clarabel for quadratic problems), and PuLP, Pyomo and CVXPY call HiGHS.
  `oracle/routing_reference.py` solves the routing problems with CP-SAT.

`oracle/make_expected.py` builds `expected.json` from these results. Where a problem has several optimal solutions,
only the objective is compared.

## Reduced instances

- `cvrptw_benchmark_gehring_homberger`: 25 instead of 1000 customers. A MIP cannot solve the full instance.
- `cvar_portfolio_optimization`: 120 simulated returns of five assets instead of the S&P 500 price file, which is large
  and comes without terms of use.
- `capacitated_emergency_shelter`: the four variants with 200 zones are translated. The run with 800 zones and 120 sites
  uses the second variant and stops after 60 seconds without a proof of optimality; it is left out.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [capacitated_emergency_shelter](models/capacitated_emergency_shelter.py) | Eight emergency shelters for 200 zones in four variants (emergency_management/capacitated_emergency_shelter.ipynb). | `emergency_management/capacitated_emergency_shelter.ipynb` | published |
| [car_rental_optimization_milp](models/car_rental_optimization_milp.py) | Fleet size and positioning of rental cars over a week (car_rental_optimization_milp.ipynb). | `car_rental_optimization/car_rental_optimization_milp.ipynb` | derived |
| [cvar_portfolio_optimization](models/cvar_portfolio_optimization.py) | Return against conditional value at risk as LP (portfolio_optimization/cvar_portfolio_optimization.ipynb). | `portfolio_optimization/cvar_portfolio_optimization.ipynb` | derived |
| [cvrp_daily_deliveries](models/cvrp_daily_deliveries.py) | Deliveries with two trucks and a van (last_mile_delivery/cvrp_daily_deliveries.ipynb). | `last_mile_delivery/cvrp_daily_deliveries.ipynb` | derived |
| [cvrptw_benchmark_gehring_homberger](models/cvrptw_benchmark_gehring_homberger.py) | First 25 customers of the VRPTW instance C1_10_1 (last_mile_delivery/cvrptw_benchmark_gehring_homberger.ipynb). | `last_mile_delivery/cvrptw_benchmark_gehring_homberger.ipynb, routing_optimization_over_server/cvrptw_benchmark_gehring_homberger.ipynb` | derived |
| [cvrptw_service_team_routing](models/cvrptw_service_team_routing.py) | Technicians with different skills and time windows (last_mile_delivery/cvrptw_service_team_routing.ipynb). | `last_mile_delivery/cvrptw_service_team_routing.ipynb, routing_optimization_over_server/cvrptw_service_team_routing.ipynb` | derived |
| [diet_optimization_lp](models/diet_optimization_lp.py) | Diet problem with duals and reduced costs (diet_optimization/diet_optimization_lp.ipynb). | `diet_optimization/diet_optimization_lp.ipynb, CVXPY_integration_example/diet_optimization.ipynb` | derived |
| [diet_optimization_milp](models/diet_optimization_milp.py) | Diet problem in whole servings, then with a limit on dairy (diet_optimization/diet_optimization_milp.ipynb). | `diet_optimization/diet_optimization_milp.ipynb` | derived |
| [intra_factory_transport](models/intra_factory_transport.py) | Pickup and delivery with two robots in a factory (intra-factory_transport/intra-factory_transport.ipynb). | `intra-factory_transport/intra-factory_transport.ipynb` | derived |
| [max_supply](models/max_supply.py) | Production plan with lead times and integer usable output (cuopt-agent/skills/max-supply/.../scripts/model.py). | `cuopt-agent/skills/max-supply/generic-max-supply/scripts/model.py` | derived |
| [p_median_problem](models/p_median_problem.py) | Six ambulance stations for 50 zones, also with capacities (Pyomo_integration_example/p_median_problem.ipynb). | `Pyomo_integration_example/p_median_problem.ipynb` | derived |
| [production_planning_example_pulp](models/production_planning_example_pulp.py) | Two products and a machine bonus (PuLP_integration_example/Production_Planning_Example_Pulp.ipynb). | `PuLP_integration_example/Production_Planning_Example_Pulp.ipynb` | derived |
| [qp_portfolio_frontier_duals](models/qp_portfolio_frontier_duals.py) | Efficient frontier and the marginal variance of return (portfolio_optimization/QP_portfolio_frontier_duals.ipynb). | `portfolio_optimization/QP_portfolio_frontier_duals.ipynb` | derived |
| [qp_portfolio_optimization](models/qp_portfolio_optimization.py) | Minimum variance portfolios of five assets (portfolio_optimization/QP_portfolio_optimization.ipynb). | `portfolio_optimization/QP_portfolio_optimization.ipynb` | derived |
| [server_linear_programming](models/server_linear_programming.py) | LP and MILP with two variables (sample_lp_sever_notebooks/linear-programming.ipynb and three more). | `sample_lp_sever_notebooks/*.ipynb` | published |
| [simple_lp_pulp](models/simple_lp_pulp.py) | Random LP with 10 variables and 15 constraints (PuLP_integration_example/Simple_LP_pulp.ipynb). | `PuLP_integration_example/Simple_LP_pulp.ipynb` | derived |
| [simple_mip_pulp](models/simple_mip_pulp.py) | One integer and one continuous variable (PuLP_integration_example/Simple_MIP_pulp.ipynb). | `PuLP_integration_example/Simple_MIP_pulp.ipynb` | derived |
| [sudoku_pulp](models/sudoku_pulp.py) | Sudoku as a feasibility problem (PuLP_integration_example/Sudoku_pulp.ipynb). | `PuLP_integration_example/Sudoku_pulp.ipynb` | derived |
| [supplier_sourcing_frontier_duals](models/supplier_sourcing_frontier_duals.py) | Concentration risk against reliability of suppliers (supplier_selection/supplier_sourcing_frontier_duals.ipynb). | `supplier_selection/supplier_sourcing_frontier_duals.ipynb` | derived |
| [transport_cuopt](models/transport_cuopt.py) | The transportation problem of the GAMSPy quick start (GAMSPy_integration_example/transport_cuopt.ipynb). | `GAMSPy_integration_example/transport_cuopt.ipynb` | published |
| [workforce_optimization_milp](models/workforce_optimization_milp.py) | Cheapest staffing of 14 shifts, then with at most four shifts per week (workforce_optimization_milp.ipynb). | `workforce_optimization/workforce_optimization_milp.ipynb` | derived |
| [workforce_optimization_multiobjective](models/workforce_optimization_multiobjective.py) | Labor cost against coverage and against fairness (workforce_optimization_multiobjective.ipynb). | `workforce_optimization/workforce_optimization_multiobjective.ipynb` | derived |

## Not translated

- `AI-accelerated-routing`: training of a reinforcement learning agent and its use as start for cuOpt.
- `intra-factory_transport/cost_matrix_and_waypoint_graph_creation.ipynb`: builds cost matrices, no model. The shortest paths in the
  waypoint graph are part of `intra_factory_transport`.
- `multi_GPU_PDLP_example`: runs the cuOpt command line tool on MPS files to compare GPU counts, no model formulation.
- `benchmark_apis`, `colab_setup`, `cuopt-mip-algorithm-discovery`: benchmarking, launcher and research tooling.
- `cuopt-agent`: the planning model of the agent is translated as `max_supply`, with two of the three what-if questions.
  The third one (a substitute material) leaves the penalty in the objective open. The agent itself is not an optimization model.
- `cuopt_on_nemoclaw`: installation scripts and connection tests with two-variable problems.

## License

Apache License 2.0, as the original, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The models were rewritten for GAMSPy;
data and problem statements come from the NVIDIA notebooks. The Gehring and Homberger instance is not part of this repository:
the model downloads it from [SINTEF](https://www.sintef.no/projectweb/top/vrptw/homberger-benchmark/) (0.8 MB) to `data/cache` on first use.
