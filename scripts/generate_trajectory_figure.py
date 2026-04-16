#!/usr/bin/env python3
"""Plot cycle-by-cycle total negativity trajectories from large-bath-exact.json.

Usage:
    python3 -m scripts.generate_trajectory_figure
"""

import json
from pathlib import Path

from nvcentre_spin_simulation.nonequilibrium_analysis import save_negativity_trajectory_plot

DOCS = Path("docs")


def main():
    path = DOCS / "large-bath-exact.json"
    if not path.exists():
        print(f"Error: {path} not found!")
        return

    with open(path) as f:
        data = json.load(f)

    points = []
    for record in data.get("records", []):
        n_bath = int(record.get("n_bath", 0))
        neg_traj = record.get("negativity_trajectory", [])
        if not neg_traj or n_bath < 2:
            continue
        points.append({
            "n_bath": n_bath,
            "negativity_trajectory": neg_traj,
            "seed": record.get("seed"),
        })

    if not points:
        print("No trajectory data found!")
        return

    print(f"Loaded {len(points)} trajectories")
    by_n = {}
    for p in points:
        by_n.setdefault(p["n_bath"], []).append(p)
    for n in sorted(by_n.keys()):
        print(f"  N={n}: {len(by_n[n])} seeds")

    out_path = Path("paper/figures/negativity-trajectories.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_negativity_trajectory_plot({"points": points}, out_path)
    print(f"\nFigure saved to {out_path}")


if __name__ == "__main__":
    main()
