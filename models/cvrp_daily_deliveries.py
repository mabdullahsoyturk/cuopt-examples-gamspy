"""Deliveries with two trucks and a van (last_mile_delivery/cvrp_daily_deliveries.ipynb).

The second model requires that all three vehicles are used.
"""

from _routing import route

DISTANCE = [
    [0.0, 3.1, 5.0, 3.6, 3.6, 4.5, 3.6, 1.4],
    [3.1, 0.0, 7.3, 2.2, 6.4, 1.4, 6.7, 4.0],
    [5.0, 7.3, 0.0, 6.0, 6.3, 8.1, 5.1, 3.6],
    [3.6, 2.2, 6.0, 0.0, 7.2, 2.2, 7.1, 3.6],
    [3.6, 6.4, 6.3, 7.2, 0.0, 7.8, 1.4, 4.1],
    [4.5, 1.4, 8.1, 2.2, 7.8, 0.0, 8.1, 5.1],
    [3.6, 6.7, 5.1, 7.1, 1.4, 8.1, 0.0, 3.6],
    [1.4, 4.0, 3.6, 3.6, 4.1, 5.1, 3.6, 0.0],
]
DEMAND = [[0, 4, 4, 2, 2, 1, 2, 1]]
CAPACITY = [[8, 8, 4]]


def solve():
    return {
        "any_number_of_vehicles": route(DISTANCE, DEMAND, CAPACITY),
        "all_vehicles": route(DISTANCE, DEMAND, CAPACITY, use_all=True),
    }


if __name__ == "__main__":
    print(solve())
