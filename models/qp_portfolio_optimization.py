"""Minimum variance portfolios of five assets (portfolio_optimization/QP_portfolio_optimization.ipynb).

The data are the simulated returns of the notebook. The problems are convex, so the local optima are global.
"""

import numpy as np
from _portfolio import MinimumVariance


def solve():
    portfolio = MinimumVariance()
    smallest = portfolio.solve()
    targets = np.linspace(smallest["return"], portfolio.mean.max(), 20)
    return {
        "minimum_variance": smallest,
        "frontier_volatility": [portfolio.solve(target=float(t))["volatility"] for t in targets],
        "return_5_percent": portfolio.solve(target=0.05, max_weight=0.5),
        "interactive_default": portfolio.solve(target=0.05, max_weight=0.6, safe_share=0.1),
        "return_6_percent_safe_20": portfolio.solve(target=0.06, safe_share=0.2),
    }


if __name__ == "__main__":
    print(solve())
