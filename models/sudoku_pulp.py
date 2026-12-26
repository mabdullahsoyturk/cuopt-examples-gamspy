"""Sudoku as a feasibility problem (PuLP_integration_example/Sudoku_pulp.ipynb)."""

import gamspy as gp

GIVEN = [
    "53..7....",
    "6..195...",
    ".98....6.",
    "8...6...3",
    "4..8.3..1",
    "7...2...6",
    ".6....28.",
    "...419..5",
    "....8..79",
]


def solve():
    digits = range(1, 10)
    m = gp.Container()
    v = gp.Set(m, "v", records=digits, description="digits")
    r = gp.Set(m, "r", records=digits, description="rows")
    c = gp.Set(m, "c", records=digits, description="columns")
    b = gp.Set(m, "b", records=digits, description="boxes")
    box = gp.Set(
        m, "box", [b, r, c], records=[((i - 1) // 3 * 3 + (j - 1) // 3 + 1, i, j) for i in digits for j in digits]
    )
    x = gp.Variable(m, "x", "binary", [v, r, c], description="1 if the cell has the digit")
    given = [(digit, i, j) for i, row in enumerate(GIVEN, 1) for j, digit in enumerate(row, 1) if digit != "."]
    clue = gp.Set(m, "clue", [v, r, c], records=given)
    x.fx[clue] = 1

    one_digit = gp.Equation(m, "one_digit", domain=[r, c])
    one_digit[r, c] = gp.Sum(v, x[v, r, c]) == 1
    in_row = gp.Equation(m, "in_row", domain=[v, r])
    in_row[v, r] = gp.Sum(c, x[v, r, c]) == 1
    in_column = gp.Equation(m, "in_column", domain=[v, c])
    in_column[v, c] = gp.Sum(r, x[v, r, c]) == 1
    in_box = gp.Equation(m, "in_box", domain=[v, b])
    in_box[v, b] = gp.Sum(box[b, r, c], x[v, r, c]) == 1
    model = gp.Model(m, "sudoku", equations=m.getEquations(), problem="MIP", sense="feasibility")
    model.solve()
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer)
    grid = [[0] * 9 for _ in digits]
    for digit, i, j, level in x.toList():
        if level > 0.5:
            grid[int(i) - 1][int(j) - 1] = int(digit)
    return {"grid": grid}


if __name__ == "__main__":
    print(solve())
