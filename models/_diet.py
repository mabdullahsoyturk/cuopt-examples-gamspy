"""Diet problem with the data of the notebooks."""

import gamspy as gp
import numpy as np

LIMITS = {"calories": (1800, 2200), "protein": (91, np.inf), "fat": (0, 65), "sodium": (0, 1779)}
FOODS = {  # cost per serving, then calories, protein, fat and sodium per serving
    "hamburger": (2.49, 410, 24, 26, 730),
    "chicken": (2.89, 420, 32, 10, 1190),
    "hot dog": (1.50, 560, 20, 32, 1800),
    "fries": (1.89, 380, 4, 19, 270),
    "macaroni": (2.09, 320, 12, 10, 930),
    "pizza": (1.99, 320, 15, 12, 820),
    "salad": (2.49, 320, 31, 12, 1230),
    "milk": (0.89, 100, 8, 2.5, 125),
    "ice cream": (1.59, 330, 8, 10, 180),
}


def build(kind):
    """Return the container, the servings, the two limit equations and the cost expression."""
    table = np.array(list(FOODS.values()))
    m = gp.Container()
    f = gp.Set(m, "f", records=list(FOODS), description="foods")
    n = gp.Set(m, "n", records=list(LIMITS), description="nutrients")
    cost = gp.Parameter(m, "cost", f, records=table[:, 0])
    content = gp.Parameter(m, "content", [f, n], records=table[:, 1:])
    lower = gp.Parameter(m, "lower", n, records=np.array([low for low, _ in LIMITS.values()]))
    upper = gp.Parameter(m, "upper", n, records=np.array([high for _, high in LIMITS.values()]))
    buy = gp.Variable(m, "buy", kind, f, description="servings")
    at_least = gp.Equation(m, "at_least", domain=n)
    at_least[n] = gp.Sum(f, content[f, n] * buy[f]) >= lower[n]
    at_most = gp.Equation(m, "at_most", domain=n)
    at_most[n].where[upper[n] < gp.SpecialValues.POSINF] = gp.Sum(f, content[f, n] * buy[f]) <= upper[n]
    return m, buy, at_least, at_most, gp.Sum(f, cost[f] * buy[f])
