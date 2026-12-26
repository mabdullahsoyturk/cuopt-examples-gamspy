"""Technicians with different skills and time windows (last_mile_delivery/cvrptw_service_team_routing.ipynb).

`routing_optimization_over_server/cvrptw_service_team_routing.ipynb` sends the same problem to a cuOpt server.
The data are those of the code cells, where the service times differ from the introduction.
"""

from _routing import route

TIME = [
    [0.00, 0.31, 0.50, 0.36, 0.36, 0.44, 0.36, 0.14],
    [0.31, 0.00, 0.72, 0.22, 0.64, 0.14, 0.67, 0.40],
    [0.50, 0.72, 0.00, 0.60, 0.63, 0.80, 0.51, 0.36],
    [0.36, 0.22, 0.60, 0.00, 0.72, 0.22, 0.70, 0.36],
    [0.36, 0.64, 0.63, 0.72, 0.00, 0.77, 0.14, 0.41],
    [0.44, 0.14, 0.80, 0.22, 0.77, 0.00, 0.80, 0.51],
    [0.36, 0.67, 0.51, 0.70, 0.14, 0.80, 0.00, 0.36],
    [0.14, 0.40, 0.36, 0.36, 0.41, 0.51, 0.36, 0.00],
]
DEMAND = [[0, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1, 1]]  # service types 1 and 2
CAPACITY = [[2, 1, 0], [0, 1, 4]]
WINDOWS = [(0, 24), (9, 12), (9, 12), (11, 14), (13, 16), (13, 16), (13, 16), (13, 16)]
SERVICE = [0, 1, 1, 1, 0, 0, 0, 0]
SHIFTS = [(9, 17), (11, 15), (9, 17)]


def solve():
    return route(TIME, DEMAND, CAPACITY, WINDOWS, SERVICE, SHIFTS)


if __name__ == "__main__":
    print(solve())
