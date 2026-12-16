"""Fourier analysis: the DFT from its definition, the iterative radix-2 Cooley-Tukey FFT with bit reversal,
Bluestein's chirp-z algorithm for any length, the inverse transform, frequency grids, windowed amplitude
spectra (rectangular, Hann, Hamming, flat-top) with leakage and aliasing, fast convolution, spectral
differentiation of periodic functions, the Fourier spectral solution of the periodic heat equation, and
Chebyshev coefficients by the FFT (the link to Clenshaw-Curtis quadrature).

>>> import numpy as np
>>> from engnumeric import fourier
>>> x = np.random.default_rng(0).normal(size=12)          # not a power of 2: Bluestein's algorithm
>>> bool(np.allclose(fourier.fft(x), np.fft.fft(x)))
True
"""

from __future__ import annotations

import numpy as np


def dft(x) -> np.ndarray:
    """X_k = sum_j x_j exp(-2 pi i j k / n), computed as a matrix-vector product: O(n^2)."""
    x = np.asarray(x, complex)
    n = len(x)
    k = np.arange(n)
    return np.exp(-2j * np.pi * np.outer(k, k) / n) @ x


def _bit_reverse(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    idx = np.arange(n)
    rev = np.zeros(n, int)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def fft_radix2(x) -> np.ndarray:
    """Iterative Cooley-Tukey: permute into bit-reversed order, then log2(n) stages of butterflies. O(n log n)."""
    x = np.asarray(x, complex)
    n = len(x)
    if n & (n - 1):
        raise ValueError("Length must be a power of two.")
    a = x[_bit_reverse(n)].copy()
    size = 2
    while size <= n:
        half = size // 2
        w = np.exp(-2j * np.pi * np.arange(half) / size)
        a = a.reshape(-1, size)
        even, odd = a[:, :half].copy(), a[:, half:] * w
        a[:, :half], a[:, half:] = even + odd, even - odd
        a = a.ravel()
        size *= 2
    return a


def fft(x) -> np.ndarray:
    """FFT of any length: radix-2 when n is a power of two, otherwise Bluestein's chirp-z algorithm, which
    rewrites the DFT as a convolution evaluated with power-of-two FFTs. O(n log n) for every n."""
    x = np.asarray(x, complex)
    n = len(x)
    if n == 0:
        return x
    if n & (n - 1) == 0:
        return fft_radix2(x)
    k = np.arange(n)
    w = np.exp(-1j * np.pi * ((k * k) % (2 * n)) / n)  # chirp; k^2 reduced mod 2n keeps the phase small (accuracy)
    m = 1 << (2 * n - 1).bit_length()
    a = np.zeros(m, complex)
    a[:n] = x * w
    b = np.zeros(m, complex)
    b[:n] = np.conj(w)
    b[m - n + 1 :] = np.conj(w[1:][::-1])
    conv = ifft_radix2(fft_radix2(a) * fft_radix2(b))
    return w * conv[:n]


def ifft_radix2(X) -> np.ndarray:
    """Inverse of fft_radix2 via conj(FFT(conj(X))) / n."""
    X = np.asarray(X, complex)
    return np.conj(fft_radix2(np.conj(X))) / len(X)


def ifft(X) -> np.ndarray:
    """Inverse transform via conj(FFT(conj(X)))/n."""
    X = np.asarray(X, complex)
    return np.conj(fft(np.conj(X))) / len(X)


def fftfreq(n: int, dt: float = 1.0) -> np.ndarray:
    """Frequencies (cycles per unit of dt) of the FFT bins, in FFT order: 0, positive, then negative."""
    k = np.arange(n)
    return np.where(k < (n + 1) // 2, k, k - n) / (n * dt)


WINDOWS = {
    "rectangular": lambda n: np.ones(n),
    "hann": lambda n: 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n),
    "hamming": lambda n: 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / n),
    "flattop": lambda n: (
        0.21557895
        - 0.41663158 * np.cos(2 * np.pi * np.arange(n) / n)
        + 0.277263158 * np.cos(4 * np.pi * np.arange(n) / n)
        - 0.083578947 * np.cos(6 * np.pi * np.arange(n) / n)
        + 0.006947368 * np.cos(8 * np.pi * np.arange(n) / n)
    ),
}


def amplitude_spectrum(x, dt: float, window: str = "hann") -> tuple:
    """One-sided amplitude spectrum of a real signal: frequencies 0..fs/2 and amplitudes scaled so a sinusoid of
    amplitude A shows a peak of A at its bin (window coherent gain removed). Windows trade resolution for
    leakage: the flat-top window reads amplitudes between bins accurately."""
    x = np.asarray(x, float)
    n = len(x)
    w = WINDOWS[window](n)
    X = fft(x * w)
    m = n // 2 + 1
    amp = np.abs(X[:m]) / np.sum(w)
    amp[1 : (n + 1) // 2] *= 2
    return np.arange(m) / (n * dt), amp


def alias_frequency(f: float, fs: float) -> float:
    """Apparent frequency of a sinusoid of frequency f sampled at fs (folded into [0, fs/2])."""
    r = f % fs
    return min(r, fs - r)


def convolve(a, b) -> np.ndarray:
    """Linear convolution by zero-padded FFTs: O(n log n) instead of O(n m)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a) + len(b) - 1
    m = 1 << (n - 1).bit_length()
    A = fft_radix2(np.r_[a, np.zeros(m - len(a))])
    B = fft_radix2(np.r_[b, np.zeros(m - len(b))])
    return ifft_radix2(A * B).real[:n]


def spectral_derivative(u, L: float, order: int = 1) -> np.ndarray:
    """Derivative of a periodic function sampled at n equispaced points on [0, L): multiply the Fourier
    coefficients by (i k)^order. Exponentially accurate for smooth periodic functions; the Nyquist mode is zeroed
    for odd orders."""
    u = np.asarray(u, float)
    n = len(u)
    k = 2 * np.pi * fftfreq(n, L / n)
    mult = (1j * k) ** order
    if n % 2 == 0 and order % 2 == 1:
        mult[n // 2] = 0.0
    return ifft(mult * fft(u)).real


def heat_periodic(u0, L: float, kappa: float, t: float) -> np.ndarray:
    """Exact (in time) Fourier spectral solution of u_t = kappa u_xx on a periodic domain: each mode decays by
    exp(-kappa k^2 t)."""
    u0 = np.asarray(u0, float)
    n = len(u0)
    k = 2 * np.pi * fftfreq(n, L / n)
    return ifft(np.exp(-kappa * k * k * t) * fft(u0)).real


def chebyshev_coefficients_fft(f, n: int) -> np.ndarray:
    """Coefficients of the degree-n Chebyshev interpolant at the n + 1 Chebyshev extrema, by an FFT of the
    even extension of f(cos theta) - the discrete cosine transform behind Clenshaw-Curtis quadrature."""
    if n < 1:
        raise ValueError("n must be at least 1.")
    x = np.cos(np.pi * np.arange(n + 1) / n)
    v = np.asarray(f(x), float)
    ext = np.r_[v, v[-2:0:-1]] if n > 1 else v
    V = fft(ext).real / n
    c = V[: n + 1].copy()
    c[0] /= 2
    c[n] /= 2
    return c
