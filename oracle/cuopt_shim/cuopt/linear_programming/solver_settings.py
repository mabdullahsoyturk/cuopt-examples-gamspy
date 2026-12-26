class PDLPSolverMode:
    """Only imported by the notebooks."""


class SolverSettings:
    """Accepts and ignores all parameters: HiGHS runs to proven optimality."""

    def set_parameter(self, name, value):
        pass

    def set_optimality_tolerance(self, value):
        pass
