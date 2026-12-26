"""Two products and a machine bonus (PuLP_integration_example/Production_Planning_Example_Pulp.ipynb)."""

import gamspy as gp


def solve():
    m = gp.Container()
    x1 = gp.Variable(m, "x1", "integer")
    x2 = gp.Variable(m, "x2", "integer")
    y = gp.Variable(m, "y", "binary", description="1 if the machine is used")
    x1.lo, x2.lo = 1, 1
    x1.up, x2.up = 80, 45  # implied by the material and the labour limit
    material = gp.Equation(m, "material")
    material[...] = 3 * x1 + 2 * x2 <= 240
    labour = gp.Equation(m, "labour")
    labour[...] = 2 * x1 + 4 * x2 <= 180
    minimum = gp.Equation(m, "minimum")
    minimum[...] = x2 >= 5 * y
    model = gp.Model(
        m, "planning", equations=m.getEquations(), problem="MIP", sense="max", objective=20 * x1 + 120 * x2 + 1000 * y
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    return {"objective": model.objective_value, "x": [float(v.toValue()) for v in (x1, x2, y)]}


if __name__ == "__main__":
    print(solve())
