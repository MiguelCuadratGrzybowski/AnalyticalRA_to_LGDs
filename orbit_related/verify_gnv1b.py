"""
Monthly medians of the relative-geometry ratios of GRACE / GRACE-FO.

For every monthly orbit Parquet file (orbit_YYYY_MM.parquet) this computes

    |x| / rho          x    = altitude difference (sat 1 - sat 2)
    |z| / rho          z    = projection of r1 - r2 on the orbit normal of sat 2
    |xdot| / (n rho)   n    = mean motion from the monthly median altitude of sat 1
    |zdot| / (n rho)

takes np.nanmedian over the month, saves the table as CSV and plots the full
time series (GRACE and GRACE-FO together).

Usage
-----
    python verify_gnv1b.py ../../solutions/orbits
    python verify_gnv1b.py --from-csv monthly_ratios.csv

The satellite IDs (A/B or C/D) are taken from the column names, so GRACE and
GRACE-FO files can sit in the same or in different directories.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# Constants
# ============================================================

GM_EARTH = 398600.4415e9      # m^3/s^2
R_EARTH = 6378137.0           # m, spherical radius for the mean-motion proxy
OMEGA_EARTH = 7.2921150e-5    # rad/s

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563

FILE_PATTERN = re.compile(r"^orbit_(\d{4})_(\d{2})\.parquet$")
RATIO_COLUMNS = [
    "x_rho",
    "y_rho",
    "z_rho",
    "xdot_nrho",
    "ydot_nrho",
    "zdot_nrho",
]
HIST_LABELS = {
    "x_rho": r"$|x|/\rho$ [-]",
    "y_rho": r"$1-$ $|y|/\rho$ [-]",          # y/rho ~ 1: show its departure from 1
    "z_rho": r"$|z|/\rho$ [-]",
    "xdot_nrho": r"$|\dot{x}|/(n\rho)$ [-]",
    "ydot_nrho": r"$|\dot{y}|/(n\rho)$ [-]",
    "zdot_nrho": r"$|\dot{z}|/(n\rho)$ [-]",
}

# Months further apart than this are not joined by a line in the plot.
MAX_GAP_FOR_LINE = pd.Timedelta(days=45)

log = logging.getLogger("monthly_ratios")


# ============================================================
# Geometry
# ============================================================

def geodetic_to_ecef(lat_deg, lon_deg, h) -> np.ndarray:
    """WGS84 geodetic (deg, deg, m) -> ECEF (m), shape (N, 3)."""
    e2 = WGS84_F * (2 - WGS84_F)
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    h = np.asarray(h, dtype=float)
    N = WGS84_A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.column_stack([
        (N + h) * np.cos(lat) * np.cos(lon),
        (N + h) * np.cos(lat) * np.sin(lon),
        (N * (1 - e2) + h) * np.sin(lat),
    ])


def mean_motion(altitude_m: float) -> float:
    """Circular-orbit mean motion (rad/s) at a given altitude."""
    return np.sqrt(GM_EARTH / (R_EARTH + altitude_m) ** 3)


def gap_safe_gradient(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    np.gradient with respect to the actual time tags; samples next to a data
    gap (step larger than the nominal sampling) are set to NaN, so that
    derivatives are never taken across gaps.
    """
    dy = np.gradient(y, t, axis=0)

    dt = np.diff(t)
    nominal = np.median(dt)
    bad_step = dt > 1.5 * nominal

    bad = np.zeros(len(t), dtype=bool)
    bad[:-1] |= bad_step     # sample before a gap
    bad[1:] |= bad_step      # sample after a gap

    dy[bad] = np.nan
    return dy


def satellite_ids(columns) -> tuple[str, str]:
    """Infer the two satellite IDs from 'latitude_<ID>' columns."""
    ids = sorted(c.split("_", 1)[1] for c in columns if c.startswith("latitude_"))
    if len(ids) != 2:
        raise ValueError(f"Expected two latitude_<ID> columns, found {ids}")
    return ids[0], ids[1]


# ============================================================
# Per-month computation
# ============================================================
def hill_components(
    r_deputy: np.ndarray,
    r_chief: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rectilinear Hill (RSW) components of r_deputy - r_chief in the chief frame:

        x_hat = r / |r|                  radial
        z_hat = (r x v) / |r x v|        cross-track (orbit normal)
        y_hat = z_hat x x_hat            along-track

    Positions are ECEF; v is the chief's inertial velocity expressed in ECEF
    (dr/dt + w_E x r), so the axes are the true (inertial) Hill axes. The
    projections are frame-independent scalars.
    """
    v_chief = gap_safe_gradient(r_chief, t) + np.cross([0.0, 0.0, OMEGA_EARTH], r_chief)

    x_hat = r_chief / np.linalg.norm(r_chief, axis=1, keepdims=True)
    z_hat = np.cross(r_chief, v_chief)
    z_hat /= np.linalg.norm(z_hat, axis=1, keepdims=True)
    y_hat = np.cross(z_hat, x_hat)

    d = r_deputy - r_chief
    return (
        np.einsum("ij,ij->i", d, x_hat),
        np.einsum("ij,ij->i", d, y_hat),
        np.einsum("ij,ij->i", d, z_hat),
    )

def monthly_ratios(path: Path) -> dict[str, float]:
    """Monthly nanmedian of the four absolute ratios for one Parquet file."""
    df = pd.read_parquet(path)
    df = (
        df.drop_duplicates(subset="gps_time")
        .sort_values("gps_time")
        .reset_index(drop=True)
    )
    if len(df) < 3:
        raise ValueError("fewer than 3 epochs")

    id1, id2 = satellite_ids(df.columns)
    t = df["gps_time"].to_numpy(dtype=float)
    rho = df["range_m"].to_numpy(dtype=float)
    h1 = df[f"altitude_{id1}"].to_numpy(dtype=float)
    h2 = df[f"altitude_{id2}"].to_numpy(dtype=float)

    r1 = geodetic_to_ecef(df[f"latitude_{id1}"], df[f"longitude_{id1}"], h1)
    r2 = geodetic_to_ecef(df[f"latitude_{id2}"], df[f"longitude_{id2}"], h2)

    # Relative position of sat 1 in the Hill frame of sat 2 (the chief).
    x, y, z = hill_components(r1, r2, t)

    # Hill components are scalars (projections on the rotating Hill axes), so
    # their time derivatives are the relative velocity seen in the Hill frame.
    n = mean_motion(np.nanmedian(h2))
    x_dot = gap_safe_gradient(x, t)
    y_dot = gap_safe_gradient(y, t)
    z_dot = gap_safe_gradient(z, t)
    n_rho = n * rho

    return {
        "satellites": id1 + id2,
        "chief": id2,
        "n_epochs": len(df),
        "mean_motion": n,
        # "rho": rho,
        "x_rho": np.nanmedian(np.abs(x) / rho),
        "y_rho": np.nanmedian(np.abs(y) / rho),
        "z_rho": np.nanmedian(np.abs(z) / rho),
        "xdot_nrho": np.nanmedian(np.abs(x_dot) / n_rho),
        "ydot_nrho": np.nanmedian(np.abs(y_dot) / n_rho),
        "zdot_nrho": np.nanmedian(np.abs(z_dot) / n_rho),
    }


def find_monthly_files(directories: list[Path]) -> list[tuple[pd.Timestamp, Path]]:
    files = []
    for directory in directories:
        for path in directory.glob("orbit_*.parquet"):
            match = FILE_PATTERN.match(path.name)
            if match:
                year, month = map(int, match.groups())
                files.append((pd.Timestamp(year=year, month=month, day=1), path))
    return sorted(files)


def compute_all(directories: list[Path]) -> pd.DataFrame:
    files = find_monthly_files(directories)
    if not files:
        raise FileNotFoundError(f"No orbit_YYYY_MM.parquet files in {directories}")

    rows = []
    for month, path in files:
        try:
            result = monthly_ratios(path)
        except Exception as err:
            log.warning("Skipping %s: %s", path, err)
            continue
        rows.append({"month": month, "file": str(path), **result})
        log.info(
            "%s  %s  x/rho=%.3e  y/rho=%.3e  z/rho=%.3e  "
            "xdot/nrho=%.3e  ydot/nrho=%.3e  zdot/nrho=%.3e",
            month.strftime("%Y-%m"), result["satellites"],
            *(result[c] for c in RATIO_COLUMNS),
        )

    return pd.DataFrame(rows).set_index("month").sort_index()


# ============================================================
# Plotting
# ============================================================

def break_gaps(series: pd.Series) -> pd.Series:
    """Insert NaNs between months that are far apart, so lines are not drawn."""
    gaps = series.index.to_series().diff() > MAX_GAP_FOR_LINE
    breaks = series.index[gaps] - pd.Timedelta(days=1)
    return pd.concat([series, pd.Series(np.nan, index=breaks)]).sort_index()


def plot_pair(ax, data: pd.DataFrame, col_x: str, col_z: str,
              label_x: str, label_z: str) -> None:
    c_x, c_z = "tab:blue", "tab:orange"
    ax2 = ax.twinx()

    sx, sz = break_gaps(data[col_x]), break_gaps(data[col_z])
    l1, = ax.plot(sx.index, sx.to_numpy(), "-o", color=c_x, markersize=3,
                  linewidth=1, label=label_x)
    l2, = ax2.plot(sz.index, sz.to_numpy(), "-s", color=c_z, markersize=3,
                   linewidth=1, label=label_z)

    ax.set_ylabel(label_x, fontsize=16, color=c_x)
    ax2.set_ylabel(label_z, fontsize=16, color=c_z)
    ax.tick_params(axis="y", colors=c_x)
    ax2.tick_params(axis="y", colors=c_z)
    for a in (ax, ax2):
        a.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.grid(True, alpha=0.3)
    ax.legend(handles=[l1, l2], fontsize=12, loc="upper right")
    ax2.set_yscale("log")



def plot_time_series(data: pd.DataFrame, output: Path | None = None) -> None:
    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    plot_pair(ax_top, data, "x_rho", "z_rho",
              r"median $|x|/\rho$ [-]", r"median $|z|/\rho$ [-]")
    plot_pair(ax_bottom, data, "xdot_nrho", "zdot_nrho",
              r"median $|\dot{x}|/(n\rho)$ [-]", r"median $|\dot{z}|/(n\rho)$ [-]")
    fig.autofmt_xdate()
    fig.tight_layout()

    if output is not None:
        fig.savefig(output, dpi=200)
        log.info("Saved figure to %s", output)
    plt.show()

def ratio_stats(values: np.ndarray) -> dict:
    """Mean, median, std, 5th and 95th percentile of the finite values."""
    v = values[np.isfinite(values)]
    return {
        "mean": np.mean(v),
        "median": np.median(v),
        "std": np.std(v, ddof=1) if v.size > 1 else np.nan,
        "p05": np.percentile(v, 5),
        "p95": np.percentile(v, 95),
        "n": v.size,
    }


def plot_histograms(data: pd.DataFrame, output: Path | None = None,
                    group_col: str | None = None, bins: int = 30) -> pd.DataFrame:
    """Histograms of the monthly ratios with summary statistics.

    :param data: output of compute_all
    :param output: optional figure path
    :param group_col: optional column to split by (e.g. mission); each group is overlaid
    :param bins: number of log-spaced bins
    :return: table of statistics per ratio (and group)
    """
    groups = [(None, data)] if group_col is None else list(data.groupby(group_col))
    colours = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    stats_rows = []
    for ax, col in zip(axes.ravel(), RATIO_COLUMNS):
        all_vals = data[col].to_numpy(dtype=float)
        if col == "y_rho":
            all_vals = 1.0 - all_vals
        pos = all_vals[np.isfinite(all_vals) & (all_vals > 0)]
        edges = np.logspace(np.log10(pos.min()), np.log10(pos.max()), bins + 1)

        text = []
        for (name, sub), c in zip(groups, colours):
            v = sub[col].to_numpy(dtype=float)
            if col == "y_rho":
                v = 1.0 - v
            s = ratio_stats(v)
            stats_rows.append({"ratio": col, "group": name, **s})
            ax.hist(v[np.isfinite(v) & (v > 0)], bins=edges, color=c, alpha=0.5,
                    edgecolor=c, label=name if name is not None else None)
            ax.axvline(s["median"], color=c, lw=1.5)
            ax.axvspan(s["p05"], s["p95"], color=c, alpha=0.08)
            prefix = f"{name}: " if name is not None else ""
            text.append(f"{prefix}mean {s['mean']:.2e}\nmedian {s['median']:.2e}\n"
                        f"std {s['std']:.2e}\nP05 {s['p05']:.2e}\nP95 {s['p95']:.2e}")

        ax.set_xscale("log")
        ax.set_xlabel(HIST_LABELS[col], fontsize=18)
        ax.set_ylabel("Number of months", fontsize=17)
        ax.grid(True, which="both", alpha=0.3)
        ax.text(0.98, 0.97, "\n\n".join(text), transform=ax.transAxes, ha="right", va="top",
                fontsize=10, family="monospace",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.7"))
        if group_col is not None:
            ax.legend(fontsize=9, loc="upper left")

    fig.tight_layout()
    if output is not None:
        fig.savefig(output, dpi=200)
        log.info("Saved figure to %s", output)
    plt.show()

    stats = pd.DataFrame(stats_rows).set_index(["ratio", "group"])
    log.info("Ratio statistics:\n%s", stats.to_string(float_format=lambda x: f"{x:.3e}"))
    return stats

# ============================================================
# Command line
# ============================================================

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directories", nargs="+", type=Path,
                        help="Directories with orbit_YYYY_MM.parquet files.")
    parser.add_argument("--csv", type=Path, default=Path("monthly_ratios.csv"),
                        help="Output table (default: monthly_ratios.csv).")
    parser.add_argument("--figure", type=Path, default=Path("monthly_ratios.png"),
                        help="Output figure (default: monthly_ratios.png).")
    parser.add_argument("--from-csv", action="store_true",
                        help="Only re-plot an existing --csv table.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    if args.from_csv:
        data = pd.read_csv(args.csv, index_col="month", parse_dates=["month"])
    else:
        data = compute_all(args.directories)
        data.to_csv(args.csv)
        log.info("Saved table to %s (%d months)", args.csv, len(data))

    plot_histograms(data, args.figure)
    plot_time_series(data, args.figure)



if __name__ == "__main__":
    main()
