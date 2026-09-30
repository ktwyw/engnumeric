"""Small helpers shared by the modules."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Result:
    """Outcome of an iterative method: the answer, whether it converged, the iteration count and the history of
    iterates (and of residuals or error estimates, when the method has them)."""

    x: object
    converged: bool
    iterations: int
    history: list = field(default_factory=list)
    residuals: list = field(default_factory=list)
    message: str = ""

    def __repr__(self):
        msg = f", {self.message}" if self.message else ""
        return f"Result(x={self.x!r}, converged={self.converged}, iterations={self.iterations}{msg})"
