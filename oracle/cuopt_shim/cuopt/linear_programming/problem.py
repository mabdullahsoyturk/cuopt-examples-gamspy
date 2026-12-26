"""cuopt.linear_programming.problem on top of HiGHS and Clarabel, written for the notebooks of this repository only."""

from enum import Enum
from types import SimpleNamespace

import cvxpy as cp
import highspy
import numpy as np


class VType(Enum):
    CONTINUOUS = "C"
    INTEGER = "I"


class sense(Enum):  # noqa: N801
    MINIMIZE = 1
    MAXIMIZE = -1


CONTINUOUS, INTEGER = VType.CONTINUOUS, VType.INTEGER
MINIMIZE, MAXIMIZE = sense.MINIMIZE, sense.MAXIMIZE


class Status(Enum):
    Optimal = 1
    Infeasible = 2
    Other = 3

    def __eq__(self, other):
        return self.value == other if isinstance(other, int) else self is other

    __hash__ = Enum.__hash__


class LinearExpression:
    """Linear and quadratic terms with a constant."""

    def __init__(self, variables=(), coefficients=(), constant=0.0):
        self.linear, self.quadratic, self.constant = {}, {}, float(constant)
        for variable, coefficient in zip(variables, coefficients):
            self.linear[variable.index] = self.linear.get(variable.index, 0.0) + float(coefficient)

    def copy(self):
        new = LinearExpression(constant=self.constant)
        new.linear, new.quadratic = dict(self.linear), dict(self.quadratic)
        return new

    def add(self, other, factor=1.0):
        """Add factor * other in place."""
        if isinstance(other, Variable):
            self.linear[other.index] = self.linear.get(other.index, 0.0) + factor
        elif isinstance(other, LinearExpression):
            for mine, theirs in ((self.linear, other.linear), (self.quadratic, other.quadratic)):
                for key, value in theirs.items():
                    mine[key] = mine.get(key, 0.0) + factor * value
            self.constant += factor * other.constant
        else:
            self.constant += factor * float(other)
        return self

    def __iadd__(self, other):
        return self.add(other)

    def __isub__(self, other):
        return self.add(other, -1.0)

    def __add__(self, other):
        return self.copy().add(other)

    __radd__ = __add__

    def __sub__(self, other):
        return self.copy().add(other, -1.0)

    def __rsub__(self, other):
        return (self * -1.0).add(other)

    def __mul__(self, other):
        if isinstance(other, (Variable, LinearExpression)):
            left, right = self, LinearExpression().add(other)
            product = LinearExpression(constant=left.constant * right.constant)
            product.add_linear(left.linear, right.constant)
            product.add_linear(right.linear, left.constant)
            for i, a in left.linear.items():
                for j, b in right.linear.items():
                    key = (max(i, j), min(i, j))
                    product.quadratic[key] = product.quadratic.get(key, 0.0) + a * b
            return product
        return LinearExpression().add(self, float(other))

    __rmul__ = __mul__

    def add_linear(self, terms, factor):
        if factor:
            for key, value in terms.items():
                self.linear[key] = self.linear.get(key, 0.0) + factor * value

    def __le__(self, other):
        return Constraint(self - other, -np.inf, 0.0)

    def __ge__(self, other):
        return Constraint(self - other, 0.0, np.inf)

    def __eq__(self, other):
        return Constraint(self - other, 0.0, 0.0)

    __hash__ = None


class QuadraticExpression(LinearExpression):
    def __init__(self, qmatrix, qvars):
        super().__init__()
        for i, a in enumerate(qvars):
            for j, b in enumerate(qvars):
                key = (max(a.index, b.index), min(a.index, b.index))
                self.quadratic[key] = self.quadratic.get(key, 0.0) + float(qmatrix[i, j])


class Variable:
    def __init__(self, index, name):
        self.index, self.VariableName = index, name
        self.Value = self.ReducedCost = float("nan")

    def getValue(self):  # noqa: N802
        return self.Value

    def getVariableName(self):  # noqa: N802
        return self.VariableName

    def expression(self):
        return LinearExpression().add(self)

    def __add__(self, other):
        return self.expression().add(other)

    __radd__ = __add__

    def __sub__(self, other):
        return self.expression().add(other, -1.0)

    def __rsub__(self, other):
        return (self.expression() * -1.0).add(other)

    def __mul__(self, other):
        return self.expression() * other

    __rmul__ = __mul__

    def __le__(self, other):
        return self.expression() <= other

    def __ge__(self, other):
        return self.expression() >= other

    def __eq__(self, other):
        return self.expression() == other

    __hash__ = object.__hash__


class Constraint:
    def __init__(self, expression, lower, upper):
        self.terms = expression.linear
        self.lower, self.upper = lower - expression.constant, upper - expression.constant
        self.ConstraintName, self.DualValue, self.Slack = "", float("nan"), float("nan")


class Problem:
    def __init__(self, name=""):
        self.name = name
        self.variables, self.bounds, self.constraints = [], [], []
        self.objective, self.sense, self.IsMIP = LinearExpression(), MINIMIZE, False
        self.Status, self.ObjValue, self.SolveTime = Status.Other, float("nan"), 0.0

    NumVariables = property(lambda self: len(self.variables))
    NumConstraints = property(lambda self: len(self.constraints))

    def addVariable(self, lb=0.0, ub=np.inf, vtype=CONTINUOUS, name=""):  # noqa: N802
        self.variables.append(Variable(len(self.variables), name))
        self.bounds.append((float(lb), float(ub), vtype))
        self.IsMIP |= vtype is INTEGER
        return self.variables[-1]

    def addConstraint(self, constraint, name=""):  # noqa: N802
        constraint.ConstraintName = name
        self.constraints.append(constraint)
        return constraint

    def setObjective(self, expression, sense=MINIMIZE):  # noqa: N802
        self.objective, self.sense = LinearExpression().add(expression), sense

    def getVariables(self):  # noqa: N802
        return self.variables

    def getConstraints(self):  # noqa: N802
        return self.constraints

    def writeMPS(self, path):  # noqa: N802
        pass

    def solve(self, settings=None):
        if self.objective.quadratic:
            return self.solve_qp()
        n, m = len(self.variables), len(self.constraints)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, m
        cost = np.zeros(n)
        for index, value in self.objective.linear.items():
            cost[index] = value
        lp.col_cost_, lp.offset_ = cost, self.objective.constant
        lp.col_lower_ = np.array([b[0] for b in self.bounds])
        lp.col_upper_ = np.array([b[1] for b in self.bounds])
        lp.row_lower_ = np.array([c.lower for c in self.constraints])
        lp.row_upper_ = np.array([c.upper for c in self.constraints])
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = np.cumsum([0] + [len(c.terms) for c in self.constraints])
        lp.a_matrix_.index_ = np.array([i for c in self.constraints for i in c.terms], dtype=np.int32)
        lp.a_matrix_.value_ = np.array([v for c in self.constraints for v in c.terms.values()], dtype=float)
        lp.sense_ = highspy.ObjSense.kMaximize if self.sense is MAXIMIZE else highspy.ObjSense.kMinimize
        if self.IsMIP:
            kinds = {CONTINUOUS: highspy.HighsVarType.kContinuous, INTEGER: highspy.HighsVarType.kInteger}
            lp.integrality_ = [kinds[b[2]] for b in self.bounds]
        highspy.Highs.resetGlobalScheduler(True)  # another package may have started it with more threads
        highs = highspy.Highs()
        for option, value in {"output_flag": False, "threads": 2, "mip_rel_gap": 0.0, "mip_abs_gap": 1e-9}.items():
            highs.setOptionValue(option, value)
        highs.passModel(lp)
        highs.run()
        optimal = highs.getModelStatus() == highspy.HighsModelStatus.kOptimal
        self.Status = Status.Optimal if optimal else Status.Infeasible
        solution = (
            highs.getSolution()
            if optimal
            else SimpleNamespace(
                col_value=[np.nan] * n, col_dual=[np.nan] * n, row_value=[np.nan] * m, row_dual=[np.nan] * m
            )
        )
        self.ObjValue = highs.getInfo().objective_function_value if optimal else float("nan")
        for variable, value, dual in zip(self.variables, solution.col_value, solution.col_dual):
            variable.Value, variable.ReducedCost = value, dual
        for row, value, dual in zip(self.constraints, solution.row_value, solution.row_dual):
            row.DualValue = dual
            row.Slack = min(row.upper - value, value - row.lower)

    def solve_qp(self):
        """Solve a convex QP with Clarabel. The active set method of HiGHS cycles on some of the notebooks' problems."""
        n = len(self.variables)
        q, cost = np.zeros((n, n)), np.zeros(n)
        for (i, j), value in self.objective.quadratic.items():
            q[i, j] += value / 2
            q[j, i] += value / 2
        for index, value in self.objective.linear.items():
            cost[index] = value
        x = cp.Variable(n)
        rows = []
        for row in self.constraints:
            activity = sum(value * x[index] for index, value in row.terms.items())
            if row.lower == row.upper:
                rows.append(activity == row.lower)
            else:
                rows.append(activity >= row.lower if row.lower > -np.inf else activity <= row.upper)
        bounds = [x >= np.array([b[0] for b in self.bounds]), x <= np.array([b[1] for b in self.bounds])]
        problem = cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(q)) + cost @ x), rows + bounds)
        try:
            problem.solve(solver="CLARABEL", tol_gap_abs=1e-13, tol_gap_rel=1e-13, tol_feas=1e-13)
        except cp.SolverError:
            pass
        optimal = problem.status in ("optimal", "optimal_inaccurate")
        self.Status = Status.Optimal if optimal else Status.Infeasible
        self.ObjValue = problem.value if optimal else float("nan")
        for variable in self.variables:
            variable.Value = float(x.value[variable.index]) if optimal else float("nan")
        for row, constraint in zip(self.constraints, rows):
            row.DualValue = float(np.squeeze(constraint.dual_value)) if optimal else float("nan")
