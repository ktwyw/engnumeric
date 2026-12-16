"""Numerical and automatic differentiation: finite-difference weights on arbitrary stencils (Fornberg), forward,
central and higher-order formulas, the truncation/round-off trade-off and the optimal step, Richardson
extrapolation, the complex-step derivative (no subtractive cancellation), and automatic differentiation in
forward mode (dual numbers) and reverse mode (a small tape) with gradients and Jacobians.

>>> from engnumeric import differentiation as d
>>> f = lambda x: d.exp(x) * d.sin(x)
>>> abs(d.derivative(f, 1.0) - (2.718281828459045 * (0.8414709848078965 + 0.5403023058681398))) < 1e-15
True
"""

from __future__ import annotations

import math

import numpy as np


# ------------------------------------------------------------------ finite differences
def fd_weights(x0: float, nodes, m: int) -> np.ndarray:
    """Weights w_j with f^(m)(x0) ~ sum w_j f(x_j) on any set of nodes (Fornberg 1988): exact for polynomials of
    degree len(nodes) - 1."""
    x = np.asarray(nodes, float)
    n = len(x)
    c = np.zeros((n, m + 1))
    c1, c4 = 1.0, x[0] - x0
    c[0, 0] = 1.0
    for i in range(1, n):
        mn = min(i, m)
        c2, c5 = 1.0, c4
        c4 = x[i] - x0
        for j in range(i):
            c3 = x[i] - x[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i, k] = c1 * (k * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[j, k] = (c4 * c[j, k] - k * c[j, k - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return c[:, m]


def finite_difference(f, x: float, h: float, scheme: str = "central", m: int = 1, points: int | None = None) -> float:
    """m-th derivative by a forward, backward or central difference with the given number of points (default: the
    smallest that achieves order 1 for one-sided and 2 for central)."""
    if scheme == "central":
        p = points or (2 * ((m + 1) // 2) + 1)
        offs = np.arange(p) - (p - 1) // 2
    elif scheme == "forward":
        offs = np.arange(points or m + 1)
    elif scheme == "backward":
        offs = -np.arange(points or m + 1)[::-1]
    else:
        raise ValueError(scheme)
    w = fd_weights(0.0, offs, m)
    return float(sum(wi * f(x + oi * h) for wi, oi in zip(w, offs)) / h**m)


def optimal_step(order: int, m: int = 1, eps: float = np.finfo(float).eps) -> float:
    """Step minimising truncation (~h^order) plus round-off (~eps/h^m) error, up to O(1) factors: eps^(1/(order+m))."""
    return eps ** (1.0 / (order + m))


def richardson_derivative(f, x: float, h: float = 0.1, levels: int = 6) -> dict:
    """Central differences at h, h/2, h/4, ... combined in a Neville/Richardson table (errors h^2, h^4, ...)."""
    D = np.zeros((levels, levels))
    for i in range(levels):
        hi = h / 2**i
        D[i, 0] = (f(x + hi) - f(x - hi)) / (2 * hi)
        for k in range(1, i + 1):
            D[i, k] = D[i, k - 1] + (D[i, k - 1] - D[i - 1, k - 1]) / (4**k - 1)
    return {
        "value": float(D[-1, -1]),
        "table": D,
        "error_estimate": float(abs(D[-1, -1] - D[-1, -2])) if levels > 1 else math.nan,
    }


def complex_step(f, x: float, h: float = 1e-20) -> float:
    """f'(x) = Im f(x + i h) / h: no subtraction, so h can be tiny and the result is accurate to machine
    precision (f must be real-analytic and implemented with complex-safe operations)."""
    return float(np.imag(f(complex(x, h))) / h)


# ------------------------------------------------------------------ forward mode: dual numbers
class Dual:
    """a + b epsilon with epsilon^2 = 0: arithmetic on duals carries the derivative exactly."""

    __slots__ = ("val", "der")

    def __init__(self, val, der=0.0):
        self.val, self.der = val, der

    def _lift(self, o):
        return o if isinstance(o, Dual) else Dual(o, 0.0)

    def __add__(self, o):
        o = self._lift(o)
        return Dual(self.val + o.val, self.der + o.der)

    __radd__ = __add__

    def __sub__(self, o):
        o = self._lift(o)
        return Dual(self.val - o.val, self.der - o.der)

    def __rsub__(self, o):
        return self._lift(o) - self

    def __mul__(self, o):
        o = self._lift(o)
        return Dual(self.val * o.val, self.der * o.val + self.val * o.der)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        return Dual(self.val / o.val, (self.der * o.val - self.val * o.der) / o.val**2)

    def __rtruediv__(self, o):
        return self._lift(o) / self

    def __neg__(self):
        return Dual(-self.val, -self.der)

    def __pow__(self, p):
        if isinstance(p, Dual):
            return exp(p * log(self))
        if p == 0:
            return Dual(1.0, 0.0)
        return Dual(self.val**p, p * (self.val ** (p - 1)) * self.der)

    def __rpow__(self, base):
        return exp(self * math.log(base))

    def __repr__(self):
        return f"Dual({self.val}, {self.der})"


# ------------------------------------------------------------------ reverse mode: a tape
class Var:
    """A node of a computational graph: value plus the local partial derivatives to its parents. backward()
    propagates adjoints from the output to every input in reverse topological order (one pass for a gradient)."""

    __slots__ = ("val", "parents", "grad")

    def __init__(self, val, parents=()):
        self.val, self.parents, self.grad = val, parents, 0.0

    def _lift(self, o):
        return o if isinstance(o, Var) else Var(o)

    def __add__(self, o):
        o = self._lift(o)
        return Var(self.val + o.val, ((self, 1.0), (o, 1.0)))

    __radd__ = __add__

    def __sub__(self, o):
        o = self._lift(o)
        return Var(self.val - o.val, ((self, 1.0), (o, -1.0)))

    def __rsub__(self, o):
        return self._lift(o) - self

    def __mul__(self, o):
        o = self._lift(o)
        return Var(self.val * o.val, ((self, o.val), (o, self.val)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        return Var(self.val / o.val, ((self, 1.0 / o.val), (o, -self.val / o.val**2)))

    def __rtruediv__(self, o):
        return self._lift(o) / self

    def __neg__(self):
        return Var(-self.val, ((self, -1.0),))

    def __pow__(self, p):
        if isinstance(p, Var):
            return exp(p * log(self))
        if p == 0:
            return Var(1.0, ((self, 0.0),))
        return Var(self.val**p, ((self, p * (self.val ** (p - 1))),))

    def __rpow__(self, base):
        return exp(self * math.log(base))

    def backward(self):
        order, seen = [], set()

        def visit(v):
            if id(v) in seen:
                return
            seen.add(id(v))
            for parent, _ in v.parents:
                visit(parent)
            order.append(v)

        visit(self)
        for v in order:
            v.grad = 0.0
        self.grad = 1.0
        for v in reversed(order):
            for parent, local in v.parents:
                parent.grad += local * v.grad


def _unary(name, f, df):
    def fn(x):
        if isinstance(x, Dual):
            return Dual(f(x.val), df(x.val) * x.der)
        if isinstance(x, Var):
            return Var(f(x.val), ((x, df(x.val)),))
        return getattr(np, name)(x)

    fn.__name__ = name
    fn.__doc__ = f"{name} for floats, arrays, Dual and Var."
    return fn


exp = _unary("exp", math.exp, math.exp)
log = _unary("log", math.log, lambda v: 1.0 / v)
sin = _unary("sin", math.sin, math.cos)
cos = _unary("cos", math.cos, lambda v: -math.sin(v))
tan = _unary("tan", math.tan, lambda v: 1.0 / math.cos(v) ** 2)
sqrt = _unary("sqrt", math.sqrt, lambda v: 0.5 / math.sqrt(v))
tanh = _unary("tanh", math.tanh, lambda v: 1.0 - math.tanh(v) ** 2)
arctan = _unary("arctan", math.atan, lambda v: 1.0 / (1.0 + v * v))


def derivative(f, x: float) -> float:
    """Exact (to rounding) derivative of a scalar function by one forward-mode pass."""
    return f(Dual(x, 1.0)).der


def jacobian_forward(F, x) -> np.ndarray:
    """Jacobian by forward mode: one pass per input (seed each coordinate in turn)."""
    x = np.asarray(x, float)
    cols = []
    for j in range(len(x)):
        out = F([Dual(xi, 1.0 if i == j else 0.0) for i, xi in enumerate(x)])
        cols.append([o.der if isinstance(o, Dual) else 0.0 for o in out])
    return np.array(cols).T


def gradient_forward(f, x) -> np.ndarray:
    """Gradient of a scalar function by forward-mode AD: one dual-number pass per input variable."""
    x = np.asarray(x, float)
    return np.array([f([Dual(xi, 1.0 if i == j else 0.0) for i, xi in enumerate(x)]).der for j in range(len(x))])


def gradient_reverse(f, x) -> tuple:
    """Value and gradient of a scalar function of many variables by one reverse-mode pass."""
    xs = [Var(float(v)) for v in np.asarray(x, float)]
    y = f(xs)
    y.backward()
    return y.val, np.array([v.grad for v in xs])
