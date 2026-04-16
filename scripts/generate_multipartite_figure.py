#!/usr/bin/env python3
"""Plot three-tangle and min bipartite negativity from multipartite-entanglement.json.

Usage:
    python3 -m scripts.generate_multipartite_figure
"""

import json
from pathlib import Path

from nvcentre_spin_simulation.nonequilibrium_analysis import save_multipartite_entanglement_plot

DOCS = Path("docs")


def main():
    path = DOCS / "multipartite-entanglement.json"
    if not path.exists():
        print(f"Error: {path} not found!")
        print("Run 'python3 -m scripts.compute_multipartite' first.")
        return

    with open(path) as f:
        data = json.load(f)

    records = data.get("records", [])
    print(f"Loaded {len(records)} records")

    by_n = {}
    for r in records:
        by_n.setdefault(r["n_bath"], []).append(r)
    for n in sorted(by_n.keys()):
        recs = by_n[n]
        has_tt = sum(1 for r in recs if r.get("three_tangle_trajectory"))
        has_mbp = sum(1 for r in recs if r.get("min_bipartite_negativity_trajectory"))
        print(f"  N={n}: {len(recs)} seeds, three-tangle: {has_tt}, min-bip-neg: {has_mbp}")

    out_path = Path("paper/figures/multipartite-entanglement.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_multipartite_entanglement_plot(data, out_path)
    print(f"\nFigure saved to {out_path}")


if __name__ == "__main__":
    main()
