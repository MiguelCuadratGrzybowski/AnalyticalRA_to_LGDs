"""Relative error of analytical range-acceleration -> along-track LGD admittances
w.r.t. the Ghobadi-Far et al. (2018) empirical fit, as a function of altitude.

Models
  1. kappa = 1                    (rectilinear motion),
  2. kappa(omega)                 (frequency dependent, Kaula-weighted, gradient limit),
  ref. Ghobadi-Far et al. (2018)  1 + 3.45e-4 f^-1.04, f in Hz (altitude independent).

Z(omega) = (omega^2 - n^2) / (omega^2 - 2 n omega kappa(omega) + 3 n^2) + n^2 / omega^2

kappa(omega) = sum_l w_lk kappa_lk / sum_l w_lk,   l = k, k+2, ..., Lmax,   k = omega / n
  kappa_lk = k (l+2) / (k^2 + l + 1)
  w_lk     = (R/r)^(2l) (2l+1) sigma_l^2 f_lk (k^2 + l + 1)^2,   sigma_l = 1e-5 / l^2 (Kaula)

Relative error  eps(f) = (Z_model - Z_GF) / Z_GF  [%]
Diagnostic      RMS of eps over frequency bands (uniform in f), per altitude.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import cmcrameri.cm as cmc
from scipy.special import gammaln
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from utilities.utilities_timeFilt import transfer_function

# ---------------- parameters ----------------
GM = 3.986004418e14              # m^3/s^2
R = 6378137.0                    # reference radius of the expansion [m]
Lmax = 120                       # maximum degree
f_min, f_max = 0.3e-3, 20e-3     # plotted frequency range [Hz]
f_gf_valid = 0.9e-3              # lower validity limit of the Ghobadi-Far fit [Hz]
heights_km = np.arange(250, 550 + 25, 25)
bands_mhz = [(0.3, 0.5), (0.5, 0.7), (0.7, 1.1), (1.1, 20.0)]   # RMS diagnostic bands [mHz]
OUTDIR = "../RESULTS/AnalyticalRA_to_LGDs"


# ---------------- model ----------------
def sigma_kaula(l, A=1e-5):
    """Kaula's rule: RMS of one normalised coefficient of degree l."""
    return A / np.asarray(l, dtype=float) ** 2


def kappa_lk(l, k):
    """Per-term ratio delta g_x = i kappa_lk delta g_y in the Hill frame (gradient limit)."""
    return k * (l + 2.0) / (k**2 + l + 1.0)


def f_iso(l, k):
    """Exact isotropic fraction (l-|k|)!/(l+|k|)! P_l^|k|(0)^2 (sums to 1 over k = -l..l)."""
    a = np.abs(k)
    la, lb = (l + a) // 2, (l - a) // 2
    lnP = gammaln(l + a + 1) - (la * np.log(2) + gammaln(la + 1)) - (lb * np.log(2) + gammaln(lb + 1))
    return np.exp(gammaln(l - a + 1) - gammaln(l + a + 1) + 2 * lnP)


def weight_lk(l, k, r, flk_func=f_iso):
    """Expected along-track gravity-difference power <|delta g_y,lk|^2> (common constants dropped)."""
    return (R / r) ** (2 * l) * (2 * l + 1.0) * sigma_kaula(l) ** 2 * flk_func(l, k) * (k**2 + l + 1.0) ** 2


def kappa_eff(k, r):
    """Effective kappa at integer along-orbit order k (regression of G_x on G_y)."""
    l = np.arange(k, Lmax + 1, 2).astype(float)          # l >= k, l = k mod 2
    w = weight_lk(l, k, r)
    return np.sum(kappa_lk(l, k) * w) / np.sum(w)


def admittance(omega, kappa, n):
    return (omega**2 - n**2) / (omega**2 - 2 * n * omega * kappa + 3 * n**2) + n**2 / omega**2


def models(f_hz, h_km):
    """Z(kappa=1) and Z(kappa(omega)) at altitude h_km."""
    r = R + h_km * 1e3
    n = np.sqrt(GM / r**3)
    omega = 2 * np.pi * f_hz
    k_int = np.arange(2, Lmax + 1, 2)
    kappa_int = np.array([kappa_eff(kk, r) for kk in k_int])
    kappa_f = np.interp(omega / n, k_int, kappa_int)
    return admittance(omega, 1.0, n), admittance(omega, kappa_f, n)


def rel_err(Z, f_hz):
    """Relative error w.r.t. Ghobadi-Far [%]."""
    Z_gf = transfer_function(f_hz)
    return 100 * (Z - Z_gf) / Z_gf


def band_rms(h_km, f1_mhz, f2_mhz, npts=2000):
    """RMS of the relative error over [f1, f2] on a frequency-uniform grid [%]."""
    fb = np.linspace(f1_mhz, f2_mhz, npts) * 1e-3
    Z_rect, Z_freq = models(fb, h_km)
    rms = lambda e: np.sqrt(np.mean(e**2))
    return rms(rel_err(Z_rect, fb)), rms(rel_err(Z_freq, fb))


# ---------------- evaluation ----------------
f = np.geomspace(f_min, f_max, 4000)                      # log grid: for plotting only
fm = f * 1e3

eps = {h: [rel_err(Z, f) for Z in models(f, h)] for h in heights_km}
rms = np.array([[band_rms(h, *b) for b in bands_mhz] for h in heights_km])   # (n_h, n_band, 2)

# ---------------- altitude colormap ----------------
cmap = ListedColormap(cmc.imola(np.linspace(0.0, 0.85, len(heights_km))))
dh = np.diff(heights_km).mean() / 2
norm = BoundaryNorm(np.r_[heights_km - dh, heights_km[-1] + dh], cmap.N)


def style_freq_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(f_min * 1e3, f_max * 1e3)
    ticks = [0.3, 0.5, 0.7, 0.9, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.set_xlabel("Frequency [mHz]", fontsize=14)
    ax.grid(True, which="both", alpha=0.3)


# ---------------- Figure 1: relative error vs frequency ----------------
fig, ax = plt.subplots(figsize=(12, 5))
ax.axvspan(f_min * 1e3, f_gf_valid * 1e3, color="0.93", zorder=0)
ax.axhline(0, color="k", lw=0.8, zorder=1)
for h in heights_km:
    c = cmap(norm(h))
    ax.plot(fm, eps[h][0], color=c, lw=1.2, ls="--")
    ax.plot(fm, eps[h][1], color=c, lw=1.8, ls="-")
style_freq_axis(ax)
ax.set_ylabel(r"relative difference [%]", fontsize=17)
ax.set_xlim(0.9, 20)
ax.set_ylim(-10, 10)
# ax.text(0.31, 0.03, "GF fit extrapolated", transform=ax.get_xaxis_transform(),
#         fontsize=11, color="0.4", va="bottom")
ax.legend(handles=[
    Line2D([], [], color="0.3", lw=1.2, ls="--", label=r"$\kappa=1$ (rectilinear motion)"),
    Line2D([], [], color="0.3", lw=1.8, ls="-", label=r"$\kappa(\omega)$ (frequency dependent)"),
], fontsize=12, loc="lower right")
cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                    ticks=heights_km, pad=0.02, aspect=25)
cbar.set_label("Altitude $h$ [km]", fontsize=17)
cbar.ax.tick_params(labelsize=13)
fig.tight_layout()
fig.savefig(f"{OUTDIR}/relerr_kappa_altitude.png", dpi=200)

# ---------------- Figure 2: band RMS vs altitude ----------------
band_colors = ["#1b6ca8", "#3aa17e", "#e0a100", "#b8336a"]
fig2, ax2 = plt.subplots(figsize=(10, 5))
for j, (b, c) in enumerate(zip(bands_mhz, band_colors)):
    ax2.plot(heights_km, rms[:, j, 0], color=c, lw=1.2, ls="--", marker="o", ms=3)
    ax2.plot(heights_km, rms[:, j, 1], color=c, lw=1.8, ls="-", marker="o", ms=4)
ax2.set_yscale("log")
ax2.set_xlabel("Altitude $h$ [km]", fontsize=14)
ax2.set_ylabel("RMS relative error [%]", fontsize=14)
ax2.tick_params(axis="both", which="major", labelsize=13)
ax2.grid(True, which="both", alpha=0.3)
band_handles = [Line2D([], [], color=c, lw=1.8, label=f"{b[0]:g}–{b[1]:g} mHz")
                for b, c in zip(bands_mhz, band_colors)]
style_handles = [Line2D([], [], color="0.3", lw=1.2, ls="--", label=r"$\kappa=1$"),
                 Line2D([], [], color="0.3", lw=1.8, ls="-", label=r"$\kappa(\omega)$")]
leg = ax2.legend(handles=band_handles, fontsize=11, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                 title="Band", title_fontsize=11, frameon=False)
ax2.add_artist(leg)
ax2.legend(handles=style_handles, fontsize=11, loc="lower left", bbox_to_anchor=(1.01, 0.0), frameon=False)
fig2.tight_layout()
fig2.savefig(f"{OUTDIR}/relerr_bandRMS_altitude.png", dpi=200, bbox_inches="tight", bbox_extra_artists=[leg])

# ---------------- table ----------------
hdr = "  ".join(f"{b[0]:g}-{b[1]:g} mHz".center(17) for b in bands_mhz)
print("RMS relative error w.r.t. Ghobadi-Far [%]   (kappa=1 | kappa(w))")
print(f"{'h [km]':>7}  {hdr}")
for i, h in enumerate(heights_km):
    row = "  ".join(f"{rms[i, j, 0]:7.2f} | {rms[i, j, 1]:7.2f}" for j in range(len(bands_mhz)))
    print(f"{h:7d}  {row}")
plt.show()