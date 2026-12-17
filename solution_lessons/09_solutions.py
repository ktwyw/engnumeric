# %% [markdown]
# # 09 · Worked Solutions — Fourier Analysis and the Fast Fourier Transform
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 09](../notebooks/09_fourier_analysis_and_the_fft.ipynb). Every solution is completely
# self-contained — restating the diagnostic or algorithmic goal, deriving the governing Fourier
# relations step by step, verifying each quantitative claim with `assert` checks, and interpreting
# the printed tables and two-panel diagnostic figure.

# %%
from engnumeric import fourier as fou, datasets

gv = pd.read_csv(datasets.path("gearbox_vibration.csv"), comment="#")
x_gv = gv.accel_g.to_numpy()
dt_gv = float((gv.t_s.iloc[-1] - gv.t_s.iloc[0]) / (len(gv) - 1))
fs_gv = 1.0 / dt_gv

# %% [markdown]
# ## Exercise 1 — [Verify] Record-Length Resolution versus Zero-Padding on the Gearbox Alias Trap
#
# ### Problem Goal and Engineering Strategy
#
# On the $f_s = 2048\text{ Hz}$ gearbox accelerometer log `gearbox_vibration.csv`, the aliased
# bearing tone at $598.0\text{ Hz}$ ( $0.40\text{ g}$ ) and the upper tooth-fault sideband at
# $600.0\text{ Hz}$ ( $0.15\text{ g}$ ) are separated by just $\Delta f_{\text{sep}} = 2.0\text{ Hz}$.
# We compare three Hann-windowed spectral estimates over the $585\text{--}610\text{ Hz}$ band:
#
# 1. **Full 2.0 s record** ( $n = 4096$, bin spacing $\Delta f = 0.50\text{ Hz}$ ).
# 2. **Truncated 0.25 s record** ( $n_{\text{short}} = 512$, bin spacing
#    $\Delta f = 4.00\text{ Hz}$ ).
# 3. **Zero-padded 0.25 s record** ( the $512$ sample Hann-tapered burst padded with $3584$
#    trailing zeros to length $4096$, giving grid spacing $\delta f = 0.50\text{ Hz}$ ).
#
# Our strategy is to derive the Continuous-Time / Discrete-Time Fourier relationship connecting
# zero-padding to trigonometric interpolation, rescale the padded amplitude honestly so window
# dilution does not distort the comparison, and count distinct local peaks in $[592, 606]\text{ Hz}$.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $w_0, \dots, w_{M-1}$ denote the Hann window of length $M$ applied to the short burst
# $x_0, \dots, x_{M-1}$ of physical duration $T_{\text{short}} = M \Delta t = 0.25\text{ s}$.
# Appending $N - M$ zeros after windowing and taking a DFT of length $N$ evaluates:
#
# $$
# X_k^{(\text{pad})} = \sum_{j=0}^{M-1} w_j x_j \exp\left(-\frac{2\pi i j k}{N}\right) = \widehat{(w x)}\left(f = \frac{k}{N \Delta t}\right), \qquad k = 0, 1, \dots, N - 1
# $$
#
# Notice that the summation upper limit remains $M - 1$, *not* $N - 1$: zero-padding merely samples
# the exact same continuous-frequency DTFT of the $0.25\text{ s}$ windowed burst on an eight-fold
# finer frequency grid $\delta f = 1 / (N \Delta t) = 0.50\text{ Hz}$. Because the Hann window's
# main lobe has null-to-null width $4 / T_{\text{short}} = 16.0\text{ Hz}$ and half-power width
# $1.44 / T_{\text{short}} = 5.76\text{ Hz}$, two sinusoids separated by $2.0\text{ Hz}$ overlap
# completely inside one blurred main lobe regardless of how finely $\delta f$ samples that lobe.
# Note also that we must window the $M = 512$ samples *before* appending zeros and divide by
# $\sum_{j=0}^{M-1} w_j$ so the amplitude scale remains physical (if `fou.amplitude_spectrum` were
# called blindly on `[short, zeros]`, its Hann window of length $N$ would zero out the burst itself
# near $j = 0$ and dilute the denominator by $N / M = 8$ ).

# %%
n_full = len(x_gv)
n_short = int(round(0.25 / dt_gv))
x_short = x_gv[:n_short]

# (i) Full 2.0 s Hann spectrum and (ii) 0.25 s Hann spectrum
f_full, a_full = fou.amplitude_spectrum(x_gv, dt_gv, "hann")
f_short, a_short = fou.amplitude_spectrum(x_short, dt_gv, "hann")

# (iii) Properly Hann-windowed 0.25 s burst zero-padded to 4096 samples
w_short = fou.WINDOWS["hann"](n_short)
X_pad = fou.fft(np.r_[x_short * w_short, np.zeros(n_full - n_short)])
m_full = n_full // 2 + 1
a_pad = np.abs(X_pad[:m_full]) / np.sum(w_short)
a_pad[1 : (n_full + 1) // 2] *= 2.0
f_pad = np.arange(m_full) / (n_full * dt_gv)


def local_peaks_in_band(f_grid: np.ndarray, amp: np.ndarray, f_lo: float, f_hi: float, min_amp: float = 0.08):
    idx = np.where((f_grid >= f_lo) & (f_grid <= f_hi))[0]
    found = []
    for i in idx:
        if 0 < i < len(amp) - 1 and amp[i] > amp[i - 1] and amp[i] > amp[i + 1] and amp[i] > min_amp:
            found.append((float(f_grid[i]), float(amp[i])))
    return found


peaks_2s = local_peaks_in_band(f_full, a_full, 592.0, 606.0)
peaks_025s = local_peaks_in_band(f_short, a_short, 592.0, 606.0)
peaks_pad = local_peaks_in_band(f_pad, a_pad, 592.0, 606.0)

# Assert full 2.0 s record separates 598 Hz and 600 Hz, while 0.25 s and zero-padded 0.25 s merge them
assert len(peaks_2s) == 2 and [round(p[0], 1) for p in peaks_2s] == [598.0, 600.0]
assert len(peaks_025s) == 1
assert len(peaks_pad) == 1 and 597.0 <= peaks_pad[0][0] <= 599.5
# Assert zero-padded curve coincides exactly with unpadded 0.25 s points on every 8th bin
assert np.allclose(a_pad[::8], a_short, rtol=1e-12, atol=1e-12)

ex1_rows = [
    ("Full 2.0 s record (N = 4096)", 1.0 / (n_full * dt_gv), len(peaks_2s), f"{peaks_2s[0][0]:.1f} & {peaks_2s[1][0]:.1f}", max(p[1] for p in peaks_2s)),
    ("Short 0.25 s record (M = 512)", 1.0 / (n_short * dt_gv), len(peaks_025s), f"{peaks_025s[0][0]:.1f}", peaks_025s[0][1]),
    ("0.25 s zero-padded to 2.0 s", 1.0 / (n_full * dt_gv), len(peaks_pad), f"{peaks_pad[0][0]:.1f}", peaks_pad[0][1]),
]
table(
    ex1_rows,
    ["Record configuration", "Grid step df (Hz)", "Peaks in 592-606 Hz", "Peak freq (Hz)", "Max amp (g)"],
    fmt="%.3f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **Why zero-padding leaves `Peaks in 592-606 Hz = 1`:** Although zero-padding reduces the
#   *plotting grid step* `df` from $4.000\text{ Hz}$ to $0.500\text{ Hz}$, the single merged crest
#   at $598.0\text{ Hz}$ ( $0.440\text{ g}$ ) shows that the $598\text{ Hz}$ bearing alias and
#   $600\text{ Hz}$ gear sideband remain fused together. Constructive interference over the short
#   $0.25\text{ s}$ window even inflates the merged peak height to $0.440\text{ g}$ (compared with
#   $0.407\text{ g}$ and $0.151\text{ g}$ individually), tempting an analyst to misdiagnose severe
#   tooth damage when the dominant contributor is actually an un-filtered bearing tone.
# - **Exact interpolation check (`a_pad[::8] == a_short`):** Every eighth bin of the zero-padded
#   transform matches the unpadded $0.25\text{ s}$ spectrum to $12$ digits, confirming algebraically
#   that zero-padding interpolates between coarse DFT bins without adding physical frequency
#   resolution.
#
# ---
#
# ## Exercise 2 — [Diagnose] FFT Band-Pass Filtering and Hilbert-Envelope Demodulation
#
# ### Problem Goal and Engineering Strategy
#
# Vibration analysts routinely isolate a gear-mesh passband around $f_{\text{mesh}} = 575\text{ Hz}$
# and compute its **Hilbert amplitude envelope** to identify which rotating shaft modulates the
# mesh. We implement band-pass Hilbert demodulation over $540\text{ Hz} < \lvert f \rvert < 610\text{ Hz}$
# using `fou.fft` and `fou.ifft`, extract the spectrum of the zero-mean envelope $e(t) - \bar{e}$,
# and explain why two prominent modulation peaks appear at $25.0\text{ Hz}$ and $23.0\text{ Hz}$.
#
# ### Step-by-Step Mathematical Derivation
#
# For a real passband signal containing the gear-mesh carrier $A_c \cos(2\pi f_c t)$ with symmetric
# modulation sidebands $\frac{1}{2} A_m [\cos(2\pi(f_c - f_m)t) + \cos(2\pi(f_c + f_m)t)]$ plus an
# unrelated interfering sinusoid $A_b \cos(2\pi f_b t)$ inside the passband (here $f_c = 575\text{ Hz}$,
# $f_m = 25\text{ Hz}$, and $f_b = 598\text{ Hz}$ ), zeroing negative frequencies and doubling
# positive frequencies produces the complex **analytic signal**:
#
# $$
# z(t) = e^{2\pi i f_c t}\Bigl[A_c + A_m \cos(2\pi f_m t) + A_b e^{2\pi i (f_b - f_c)t}\Bigr]
# $$
#
# Taking the modulus $e(t) = \lvert z(t) \rvert$ strips away the rapid $575\text{ Hz}$ carrier factor
# $e^{2\pi i f_c t}$ completely. For $A_m, A_b \ll A_c$, a first-order binomial expansion of
# $\lvert A_c + A_m \cos(2\pi f_m t) + A_b e^{2\pi i (f_b - f_c)t} \rvert$ yields:
#
# $$
# e(t) \approx A_c + A_m \cos(2\pi f_m t) + A_b \cos\bigl(2\pi \lvert f_b - f_c \rvert t\bigr)
# $$
#
# Thus, the envelope spectrum exhibits a genuine modulation peak at $f_m = 25.0\text{ Hz}$ (amplitude
# $\approx 2 \times 0.15 = 0.30\text{ g}$, since upper and lower sidebands add coherently) *plus* a
# beat note at $\lvert f_b - f_c \rvert = \lvert 598 - 575 \rvert = 23.0\text{ Hz}$ (amplitude
# $\approx A_b \approx 0.40\text{ g}$ ).

# %%
X_full = fou.fft(x_gv)
freqs_2sided = fou.fftfreq(n_full, dt_gv)
passband = (np.abs(freqs_2sided) > 540.0) & (np.abs(freqs_2sided) < 610.0)
analytic_hat = np.where(freqs_2sided > 0.0, 2.0, 0.0) * passband * X_full

envelope = np.abs(fou.ifft(analytic_hat))
f_env, a_env = fou.amplitude_spectrum(envelope - np.mean(envelope), dt_gv, "hann")

top_idx = np.argsort(a_env)[::-1][:5]
top_env = [(float(f_env[i]), float(a_env[i])) for i in top_idx]

assert round(top_env[0][0], 1) == 23.0 and abs(top_env[0][1] - 0.38) < 0.05
assert round(top_env[1][0], 1) == 25.0 and abs(top_env[1][1] - 0.28) < 0.05

table(
    top_env,
    ["Envelope frequency (Hz)", "Modulation amplitude (g)"],
    fmt="%.3f",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Exercise 1 comparison of 2.0 s, 0.25 s, and zero-padded 0.25 s spectra
mask_f = (f_full >= 542.0) & (f_full <= 614.0)
mask_s = (f_short >= 542.0) & (f_short <= 614.0)
axes[0].plot(f_full[mask_f], a_full[mask_f], "-", color=COLORS["cobalt"], lw=1.6, label="2.0 s record ($\\Delta f = 0.5$ Hz)")
axes[0].plot(f_pad[mask_f], a_pad[mask_f], "--", color=COLORS["crimson"], lw=1.6, label="0.25 s zero-padded to 2.0 s")
axes[0].scatter(f_short[mask_s], a_short[mask_s], color=COLORS["ink"], s=22, zorder=4, label="0.25 s bins ($\\Delta f = 4.0$ Hz)")
axes[0].set_xlim(542.0, 614.0)
axes[0].set_ylim(0.0, 1.12)
axes[0].set_xlabel("Frequency $f$ (Hz)")
axes[0].set_ylabel("Acceleration amplitude (g)")
axes[0].legend(loc="upper left", fontsize=7.2)
panel_label(axes[0], "(a)", "Zero-padding vs record duration")

# Panel (b): Exercise 2 Hilbert envelope modulation spectrum showing 23 Hz alias beat and 25 Hz shaft fault
mask_e = (f_env >= 0.0) & (f_env <= 75.0)
axes[1].plot(f_env[mask_e], a_env[mask_e], "-", color=COLORS["cobalt"], lw=1.55, label="Mesh envelope spectrum")
axes[1].annotate(
    "23.0 Hz beat\n|598 - 575| Hz",
    xy=(23.0, top_env[0][1]),
    xytext=(3.0, 0.34),
    fontsize=7.6,
    color=COLORS["crimson"],
    arrowprops=dict(arrowstyle="->", color=COLORS["crimson"], lw=0.8),
)
axes[1].annotate(
    "25.0 Hz shaft\ntooth-fault modulation",
    xy=(25.0, top_env[1][1]),
    xytext=(33.0, 0.28),
    fontsize=7.6,
    color=COLORS["ink"],
    arrowprops=dict(arrowstyle="->", color=COLORS["muted"], lw=0.8),
)
axes[1].set_xlim(0.0, 75.0)
axes[1].set_ylim(0.0, 0.45)
axes[1].set_xlabel("Modulation frequency $f_{\\mathrm{mod}}$ (Hz)")
axes[1].set_ylabel("Envelope amplitude (g)")
axes[1].legend(loc="upper right", fontsize=7.5)
panel_label(axes[1], "(b)", "Hilbert envelope demodulation")

show_figure(fig, "sol09_gearbox_padding_and_envelope")

# %% [markdown]
# **Figure S9.1.** (a) Zero-padding interpolation of a fixed window versus true frequency-resolution gain from longer observation time. (b) Analytic-signal Hilbert envelope demodulation of the gear-mesh passband separating the $25.0\text{ Hz}$ shaft tooth-fault modulation from the $23.0\text{ Hz}$ bearing-alias beat.
#
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# - **True shaft fault (`25.0 Hz`, `0.264 g`) versus alias beat (`23.0 Hz`, `0.394 g`):** The
#   $25.0\text{ Hz}$ peak matches the $1500\text{ rpm}$ shaft speed and confirms that the damaged
#   tooth resides on the 23-tooth gear mounted on that shaft. However, the *strongest* line in the
#   envelope spectrum is $23.0\text{ Hz}$ ( $0.394\text{ g}$ ), plus second-order beat cross-terms near
#   $46.0\text{ Hz}$. An engineer unaware of the $598\text{ Hz}$ bearing alias inside the
#   $(540, 610)\text{ Hz}$ passband might search in vain for a nonexistent $23\text{ Hz}$
#   ( $1380\text{ rpm}$ ) auxiliary shaft. Inspecting the narrowband spectrum before blind envelope
#   demodulation prevents false mechanical diagnoses.
#
# ### How to Read the Verification Figure
#
# - **Panel (a) — Exercise 1 zero-padding verification:** The dashed crimson zero-padded curve passes
#   smoothly through every black circle of the unpadded $0.25\text{ s}$ DFT, interpolating a single
#   broad hump around $598.0\text{ Hz}$, whereas only the solid cobalt $2.0\text{ s}$ spectrum splits
#   the $598.0\text{ Hz}$ alias cleanly from the $600.0\text{ Hz}$ sideband.
# - **Panel (b) — Exercise 2 Hilbert envelope spectrum:** Demodulating the $(540, 610)\text{ Hz}$
#   passband shifts the $575 \pm 25\text{ Hz}$ sideband pair down to $25.0\text{ Hz}$ while
#   simultaneously translating the $598 - 575\text{ Hz}$ carrier-alias difference to $23.0\text{ Hz}$.
#
# ---
#
# ## Exercise 3 — [Extend] Recursive Radix-2 FFT Twiddle Counter and Exact Complexity Law
#
# ### Problem Goal and Engineering Strategy
#
# We implement a standalone recursive Cooley-Tukey radix-2 FFT `fft_rec_counted(v)` with zero calls
# to `engnumeric` or `numpy.fft`, explicitly counting every complex twiddle multiplication
# $\omega_n^k \cdot O_k$ across recursion levels for $n = 2^k$ ( $k \in \{4, 6, 8, 10, 12\}$ ), and
# assert both exact operation counts $(n / 2)\log_2 n$ and machine-precision numerical agreement.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $M(n)$ denote the number of complex twiddle-factor multiplications performed by `fft_rec_counted`
# on an array of length $n = 2^k$. At the base case $n = 1$, no multiplications occur, so $M(1) = 0$.
# For $n = 2^k > 1$, the function makes two recursive calls of length $n / 2$ and multiplies the
# odd sub-transform of length $n/2$ elementwise by $\omega_n^0, \omega_n^1, \dots, \omega_n^{n/2 - 1}$:
#
# $$
# M(n) = 2 M(n / 2) + \frac{n}{2}, \qquad M(1) = 0 \implies M(2^k) = \sum_{s=1}^{k} 2^{k - s} \cdot 2^{s - 1} = k \cdot 2^{k - 1} = \frac{n}{2}\log_2 n
# $$

# %%
def fft_rec_counted(v: np.ndarray) -> tuple[np.ndarray, int]:
    """Standalone recursive radix-2 FFT returning (X, twiddle_multiplication_count)."""
    n_cur = len(v)
    if n_cur == 1:
        return np.asarray(v, dtype=complex).copy(), 0
    even_hat, c_even = fft_rec_counted(v[0::2])
    odd_hat, c_odd = fft_rec_counted(v[1::2])
    half = n_cur // 2
    twiddles = np.exp(-2j * np.pi * np.arange(half) / n_cur)
    tw_odd = twiddles * odd_hat
    total_mults = c_even + c_odd + half
    return np.r_[even_hat + tw_odd, even_hat - tw_odd], total_mults


ex3_rows = []
for k_pow in (4, 6, 8, 10, 12):
    n_sz = 2**k_pow
    v_test = R(k_pow).normal(size=n_sz) + 1j * R(k_pow + 100).normal(size=n_sz)
    X_rec, mult_count = fft_rec_counted(v_test)
    X_iter = fou.fft_radix2(v_test)
    expected_mults = (n_sz // 2) * k_pow
    max_diff = float(np.max(np.abs(X_rec - X_iter)))
    assert mult_count == expected_mults
    assert max_diff < 1e-11
    ex3_rows.append((f"2^{k_pow} = {n_sz}", mult_count, expected_mults, n_sz**2 / mult_count, max_diff))

table(
    ex3_rows,
    ["Size n", "Measured twiddle mults", "Exact (n/2)log2(n)", "n^2 / FFT ratio", "Max |rec - iter|"],
    fmt="%.2e",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Across every tested power of two from $n = 16$ up to $n = 4096$, the measured twiddle
# multiplication count matches $(n / 2)\log_2 n$ to the exact integer (`24 576` multiplications at
# $n = 4096$ versus $4096^2 = 16{,}777{,}216$ for a direct DFT matrix-vector product — a $683$ fold
# arithmetic saving), while the recursive and bit-reversed iterative butterfly implementations agree
# within $10^{-12}$ across all bins.
