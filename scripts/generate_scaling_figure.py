#!/usr/bin/env python3
"""Assemble entanglement scaling data from docs/large-bath-exact.json and generate figure.

All N=2--12 data comes from a single consistent parameter set (16 seeds each).

Usage:
    python3 -m scripts.generate_scaling_figure
"""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from nvcentre_spin_simulation.nonequilibrium_analysis import save_entanglement_scaling_plot

DOCS = Path("docs")


def _n_pairs(n: int) -> int:
    return n * (n - 1) // 2


def _make_point(n_bath: int, neg_traj: list, seed=None) -> dict:
    """Create a scaling point using peak (max over cycles) per-pair negativity.

    The paper reports per-pair negativity as the peak over cycles,
    and total negativity as peak_per_pair * N(N-1)/2.
    """
    peak_per_pair = float(np.max(neg_traj))
    n_p = _n_pairs(n_bath)
    point = {
        "n_bath": n_bath,
        "mean_per_pair_negativity": peak_per_pair,
        "total_negativity": peak_per_pair * n_p,
    }
    if seed is not None:
        point["seed"] = seed
    return point


def main():
    print("Assembling entanglement scaling data from large-bath-exact.json ...")

    path = DOCS / "large-bath-exact.json"
    if not path.exists():
        print(f"  Error: {path} not found!")
        return

    with open(path) as f:
        data = json.load(f)

    all_points = []
    for record in data.get("records", []):
        n_bath = int(record.get("n_bath", 0))
        neg_traj = record.get("negativity_trajectory", [])
        if not neg_traj or n_bath < 2:
            continue
        all_points.append(_make_point(n_bath, neg_traj, seed=record.get("seed")))

    if not all_points:
        print("No data found!")
        return

    print(f"  Total: {len(all_points)} points")

    # Summary
    by_n = {}
    for p in all_points:
        by_n.setdefault(p["n_bath"], []).append(p)
    print("\nSummary (peak per-pair negativity, total = peak x N(N-1)/2):")
    for n in sorted(by_n.keys()):
        pts = by_n[n]
        total_mean = np.mean([p["total_negativity"] for p in pts])
        total_std = np.std([p["total_negativity"] for p in pts])
        per_pair_mean = np.mean([p["mean_per_pair_negativity"] for p in pts])
        print(f"  N={n:2d}: {len(pts):2d} seeds, "
              f"total={total_mean:.3f}+/-{total_std:.3f}, per_pair={per_pair_mean:.4f}")

    # --- Model comparison: log vs power-law ---
    n_arr = np.array(sorted(by_n.keys()), dtype=float)
    means_arr = np.array([np.mean([p["total_negativity"] for p in by_n[int(n)]]) for n in n_arr])
    n_data = len(n_arr)

    # Log model: total = a*ln(N) + b
    log_coeffs = np.polyfit(np.log(n_arr), means_arr, 1)
    log_pred = log_coeffs[0] * np.log(n_arr) + log_coeffs[1]
    log_rss = float(np.sum((means_arr - log_pred) ** 2))
    log_ss_tot = float(np.sum((means_arr - np.mean(means_arr)) ** 2))
    log_r2 = 1.0 - log_rss / log_ss_tot

    # Power model: total = c * N^d
    def power_model(n, c, d):
        return c * n ** d
    try:
        popt, _ = curve_fit(power_model, n_arr, means_arr, p0=[0.1, 0.5], maxfev=10000)
        power_c, power_d = popt
        power_pred = power_model(n_arr, power_c, power_d)
        power_rss = float(np.sum((means_arr - power_pred) ** 2))
        power_r2 = 1.0 - power_rss / log_ss_tot
    except RuntimeError:
        power_c, power_d, power_rss, power_r2 = float('nan'), float('nan'), float('nan'), float('nan')

    # AIC and BIC (both models have k=2 parameters)
    k = 2
    log_aic = n_data * np.log(log_rss / n_data) + 2 * k
    log_bic = n_data * np.log(log_rss / n_data) + k * np.log(n_data)
    power_aic = n_data * np.log(power_rss / n_data) + 2 * k
    power_bic = n_data * np.log(power_rss / n_data) + k * np.log(n_data)

    print("\n--- Model Comparison: Log vs Power-Law ---")
    print(f"{'Model':<12} {'Params':>20} {'R²':>8} {'RSS':>10} {'AIC':>10} {'BIC':>10}")
    print("-" * 72)
    print(f"{'Log':<12} {'a=%.3f, b=%.3f' % (log_coeffs[0], log_coeffs[1]):>20} "
          f"{log_r2:8.4f} {log_rss:10.5f} {log_aic:10.3f} {log_bic:10.3f}")
    print(f"{'Power-law':<12} {'c=%.3f, d=%.3f' % (power_c, power_d):>20} "
          f"{power_r2:8.4f} {power_rss:10.5f} {power_aic:10.3f} {power_bic:10.3f}")
    delta_aic = power_aic - log_aic
    delta_bic = power_bic - log_bic
    preferred = "Log" if delta_aic > 0 else "Power-law"
    print(f"\nΔAIC (power - log) = {delta_aic:.3f}")
    print(f"ΔBIC (power - log) = {delta_bic:.3f}")
    print(f"Preferred model: {preferred}")

    # Store fit results for the plotting function
    fit_results = {
        "log": {"a": float(log_coeffs[0]), "b": float(log_coeffs[1]),
                "r2": log_r2, "rss": log_rss, "aic": log_aic, "bic": log_bic},
        "power": {"c": float(power_c), "d": float(power_d),
                  "r2": power_r2, "rss": power_rss, "aic": power_aic, "bic": power_bic},
        "delta_aic": delta_aic,
        "delta_bic": delta_bic,
    }

    # Generate figure
    out_path = Path("paper/figures/entanglement-scaling.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_entanglement_scaling_plot({"points": all_points, "fit_results": fit_results}, out_path)
    print(f"\nFigure saved to {out_path}")


if __name__ == "__main__":
    main()
