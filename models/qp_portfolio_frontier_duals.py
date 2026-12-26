"""Efficient frontier and the marginal variance of return (portfolio_optimization/QP_portfolio_frontier_duals.ipynb)."""

import numpy as np
from _portfolio import MinimumVariance


def solve():
    portfolio = MinimumVariance()
    lowest = portfolio.solve()["return"]
    points = [portfolio.solve(target=float(t)) for t in np.linspace(lowest, portfolio.mean.max() * 0.999, 25)]
    return {key: [point[key] for point in points] for key in ("return", "volatility", "dual")}


if __name__ == "__main__":
    print(solve())
