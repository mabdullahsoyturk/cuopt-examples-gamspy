"""Pickup and delivery with two robots in a factory (intra-factory_transport/intra-factory_transport.ipynb).

The travel times are shortest paths in the waypoint graph. Each of the six orders is a pickup and a delivery node.
"""

import numpy as np
from _routing import route

EDGES = [  # undirected edges of the waypoint graph with their travel time
    (0, 2, 2), (1, 2, 2), (1, 4, 2), (2, 3, 2), (2, 5, 2), (3, 6, 2), (4, 7, 1), (5, 8, 1), (6, 9, 1), (7, 8, 2),
    (8, 9, 2),
]  # fmt: skip
ORDERS = [  # pickup waypoint, delivery waypoint, latest pickup
    (4, 5, 10), (5, 6, 20), (6, 0, 30), (6, 5, 10), (5, 4, 20), (4, 0, 30),
]  # fmt: skip
LATEST_DELIVERY, SERVICE, CLOSING_TIME = 45, 2, 100


def shortest_times():
    time = np.full((10, 10), np.inf)
    np.fill_diagonal(time, 0)
    for a, b, length in EDGES:
        time[a, b] = time[b, a] = length
    for via in range(10):
        time = np.minimum(time, time[:, [via]] + time[[via], :])
    return time


def instance():
    waypoints = [0, *(p for p, _, _ in ORDERS), *(d for _, d, _ in ORDERS)]
    count = len(ORDERS)
    return {
        "travel": shortest_times()[np.ix_(waypoints, waypoints)],
        "demand": [[0] + [1] * count + [-1] * count],
        "capacity": [[2, 2]],
        "windows": [(0, CLOSING_TIME), *((0, t) for _, _, t in ORDERS), *[(0, LATEST_DELIVERY)] * count],
        "service": [0] + [SERVICE] * (2 * count),
        "shifts": [(0, CLOSING_TIME)] * 2,
        "pairs": [(n, n + count) for n in range(1, count + 1)],
    }


def solve():
    return route(**instance())


if __name__ == "__main__":
    print(solve())
