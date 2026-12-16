"""Floating-point arithmetic and error: the IEEE 754 double format bit by bit, machine epsilon found by experiment,
units in the last place, compensated (Kahan) and pairwise summation, numerically stable reformulations
(quadratic roots, log-sum-exp, expm1-style differences), forward and backward error, the condition number of
evaluating a function, and the observed order of convergence of a sequence with Aitken acceleration.

>>> from engnumeric import floating as fl
>>> fl.machine_epsilon() == 2.0 ** -52
True
>>> fl.decompose(0.1)["exact"]            # the double nearest 0.1, exactly
'0.1000000000000000055511151231257827021181583404541015625'
"""

from __future__ import annotations

import math
import struct
from decimal import Decimal
from fractions import Fraction

import numpy as np


# ------------------------------------------------------------------ the IEEE 754 double
def decompose(x: float) -> dict:
    """Sign, biased and unbiased exponent, 52-bit fraction, class (normal, subnormal, zero, inf, nan), the exact
    decimal value of the stored double, and the bit string sign|exponent|fraction."""
    bits = struct.unpack(">Q", struct.pack(">d", float(x)))[0]
    sign, exp, frac = bits >> 63, (bits >> 52) & 0x7FF, bits & ((1 << 52) - 1)
    if exp == 0x7FF:
        kind = "nan" if frac else "inf"
    elif exp == 0:
        kind = "subnormal" if frac else "zero"
    else:
        kind = "normal"
    b = f"{bits:064b}"
    exact = str(Decimal(float(x))) if kind in ("normal", "subnormal", "zero") else kind
    return {
        "sign": sign,
        "exponent_bits": exp,
        "exponent": exp - 1023 if kind == "normal" else (-1022 if kind in ("subnormal", "zero") else None),
        "fraction": frac,
        "kind": kind,
        "bits": f"{b[0]}|{b[1:12]}|{b[12:]}",
        "exact": exact,
    }


def compose(sign: int, exponent: int, fraction: int) -> float:
    """Build a normal double from its sign, unbiased exponent and 52-bit fraction."""
    bits = (sign << 63) | ((exponent + 1023) << 52) | fraction
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def machine_epsilon(dtype=float) -> float:
    """The gap between 1 and the next larger floating-point number, found by halving until 1 + eps/2 == 1."""
    t = np.dtype(dtype).type  # every operand in the requested type (NumPy < 2 would promote 0-d arrays to float64)
    one, two, eps = t(1), t(2), t(1)
    while one + eps / two != one:
        eps = eps / two
    return float(eps)


def unit_roundoff(dtype=float) -> float:
    """u = eps/2: the maximum relative error of rounding to nearest."""
    return machine_epsilon(dtype) / 2


def ulp(x: float) -> float:
    """Unit in the last place of x: the spacing between x and the next double away from zero."""
    x = abs(float(x))
    if math.isinf(x) or math.isnan(x):
        return math.nan
    return math.nextafter(x, math.inf) - x


def ulp_distance(a: float, b: float) -> int:
    """Number of representable doubles between a and b, a scale-free measure of closeness."""

    def key(v):
        fv = float(v)
        if fv == 0.0:
            return 0
        u = struct.unpack(">Q", struct.pack(">d", fv))[0]
        mag = int(u & 0x7FFFFFFFFFFFFFFF)
        return -mag if (u >> 63) else mag

    return abs(key(a) - key(b))


def exact_value(x: float) -> Fraction:
    """The exact rational value of a double."""
    return Fraction(float(x))


# ------------------------------------------------------------------ summation
def naive_sum(values) -> float:
    """Left-to-right summation: rounding error grows like n u in the worst case."""
    s = 0.0
    for v in values:
        s += v
    return s


def kahan_sum(values) -> float:
    """Compensated summation: carry the rounding error of each addition into the next. Error bound ~ 2u sum|x_i|,
    independent of n."""
    s, c = 0.0, 0.0
    for v in values:
        y = v - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


def neumaier_sum(values) -> float:
    """Kahan-Babuska-Neumaier summation, which also handles terms larger than the running sum."""
    s, c = 0.0, 0.0
    for v in values:
        t = s + v
        c += (s - t) + v if abs(s) >= abs(v) else (v - t) + s
        s = t
    return s + c


def pairwise_sum(values, block: int = 8) -> float:
    """Recursive pairwise summation: error grows like log2(n) u instead of n u."""
    v = list(values)
    if len(v) <= block:
        return naive_sum(v)
    m = len(v) // 2
    return pairwise_sum(v[:m], block) + pairwise_sum(v[m:], block)


def exact_sum(values) -> float:
    """Correctly rounded sum computed in exact rational arithmetic (the reference)."""
    return float(sum((Fraction(float(v)) for v in values), Fraction(0)))


# ------------------------------------------------------------------ stable reformulations
def quadratic_roots_naive(a: float, b: float, c: float) -> tuple:
    """The textbook formula (-b +- sqrt(b^2 - 4ac)) / 2a: cancellation destroys the small root when b^2 >> 4ac."""
    d = math.sqrt(b * b - 4 * a * c)
    return (-b + d) / (2 * a), (-b - d) / (2 * a)


def quadratic_roots_stable(a: float, b: float, c: float) -> tuple:
    """Real roots without cancellation: q = -(b + sign(b) sqrt(b^2 - 4ac))/2, x1 = q/a, x2 = c/q."""
    if a == 0:
        if b == 0:
            raise ValueError("Degenerate equation with a = 0 and b = 0.")
        r = -c / b
        return (r, r)
    disc = b * b - 4 * a * c
    if disc < 0:
        raise ValueError("Complex roots.")
    q = -0.5 * (b + math.copysign(math.sqrt(disc), b))
    x1 = q / a
    x2 = c / q if q != 0 else -b / (2 * a)
    return (x1, x2) if x1 >= x2 else (x2, x1)


def log_sum_exp(values) -> float:
    """log(sum(exp(x_i))) without overflow: shift by the maximum."""
    v = np.asarray(values, float)
    m = float(np.max(v))
    if math.isinf(m):
        return m
    return m + math.log(float(np.sum(np.exp(v - m))))


def softmax(values) -> np.ndarray:
    """exp(x_i) / sum exp(x_j), computed after subtracting max x to avoid overflow."""
    v = np.asarray(values, float)
    e = np.exp(v - np.max(v))
    return e / e.sum()


def sample_variance_naive(values) -> float:
    """The textbook one-pass formula (sum x^2 - n mean^2)/(n - 1): catastrophic cancellation for large means."""
    v = np.asarray(values, float)
    n = len(v)
    return float((np.sum(v * v) - n * np.mean(v) ** 2) / (n - 1))


def sample_variance_welford(values) -> float:
    """Welford's one-pass algorithm: numerically stable running mean and sum of squared deviations."""
    mean, m2, n = 0.0, 0.0, 0
    for x in values:
        n += 1
        d = x - mean
        mean += d / n
        m2 += d * (x - mean)
    if n < 2:
        raise ValueError("Sample variance requires at least two observations.")
    return m2 / (n - 1)


# ------------------------------------------------------------------ errors and conditioning
def relative_error(approx, exact) -> float:
    """|approx - exact| / |exact| (absolute error when exact is zero)."""
    denom = abs(exact)
    return float(abs(approx) if denom == 0 else abs(approx - exact) / denom)


def significant_digits(approx, exact) -> float:
    """-log10 of the relative error (about the number of correct significant digits)."""
    e = relative_error(approx, exact)
    return math.inf if e == 0 else -math.log10(e)


def condition_number(f, x: float, h: float | None = None, df=None) -> float:
    """Relative condition number of evaluating f at x: |x f'(x) / f(x)| (derivative by central differences if
    not supplied)."""
    fx = f(x)
    if fx == 0:
        return math.inf
    if df is None:
        h = h or 1e-6 * max(abs(x), 1.0)
        d = (f(x + h) - f(x - h)) / (2 * h)
    else:
        d = df(x)
    return abs(x * d / fx)


def backward_error_root(p_coeffs, root: complex) -> float:
    """Relative backward error of an approximate polynomial root (Oettli-Prager style):
    |p(r)| / sum |a_k| |r|^k - the smallest relative perturbation of the coefficients making r exact."""
    num = abs(np.polyval(p_coeffs, root))
    den = float(np.polyval(np.abs(p_coeffs), abs(root)))
    return num / den


# ------------------------------------------------------------------ convergence of sequences
def observed_order(errors) -> np.ndarray:
    """Estimated order p from successive errors: p_k = log(e_{k+1}/e_k) / log(e_k/e_{k-1})."""
    e = np.asarray([abs(v) for v in errors], float)
    e = e[e > 0]
    if len(e) < 3:
        return np.array([])
    return np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])


def aitken(seq) -> np.ndarray:
    """Aitken's delta-squared acceleration of a linearly convergent sequence."""
    x = np.asarray(seq, float)
    d1 = x[1:-1] - x[:-2]
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = x[:-2] - d1**2 / d2
    return np.where(d2 != 0, out, x[2:])


def richardson(A_h: float, A_h2: float, p: float, ratio: float = 2.0) -> float:
    """Richardson extrapolation of two approximations with step h and h/ratio and error order p."""
    return A_h2 + (A_h2 - A_h) / (ratio**p - 1)
