#!/usr/bin/env python3
"""Compute three-tangle (N=3) and min bipartite negativity (N=3,4) from exact cycles.

Uses the same parameters as large-bath-exact.json. Both N=3 and N=4 are
trivially fast (dim=24 and dim=48 respectively).

Usage:
    python3 -m scripts.compute_multipartite
"""

import json
import time
from pathlib import Path

import numpy as np

from nvcentre_spin_simulation.nonequilibrium_bath_model import (
    MeasurementProtocol,
    ResetProtocol,
    build_nonequilibrium_bath_model,
)
from nvcentre_spin_simulation.nonequilibrium_cycles import (
    run_exact_nonequilibrium_cycles,
)

DOCS = Path("docs")


def main():
    # Parameters matching large-bath-exact.json
    freq_unit_hz = 1e5
    lambda_bb = 1.0
    B_z = 0.0
    r_min = 5.0
    r_max = 15.0
    dt = 1e-2
    t_max = 1.0
    sequence = "ramsey"
    n_cycles = 12
    n_seeds = 16

    records = []

    for n_bath in [3, 4]:
        dim = 3 * (2 ** n_bath)
        print(f"\n=== N={n_bath} (dim={dim}) ===")
        for seed in range(n_seeds):
            model = build_nonequilibrium_bath_model(
                n_bath, r_min, r_max,
                B_z=B_z,
                seed=seed,
                dt=dt,
                t_max=t_max,
                freq_unit_hz=freq_unit_hz,
                sequence=sequence,
                lambda_bb=lambda_bb,
                cluster_max_size=n_bath,
                reset_protocol=ResetProtocol(reset_probability=1.0),
                measurement_protocol=MeasurementProtocol(
                    mode="conditioned_projective",
                    kept_outcome_label="ms0",
                ),
            )

            t0 = time.time()
            exact = run_exact_nonequilibrium_cycles(
                model,
                n_cycles=n_cycles,
                max_n_bath=max(n_bath, 12),
            )
            runtime_s = time.time() - t0

            record = {
                "n_bath": n_bath,
                "seed": seed,
                "runtime_s": round(runtime_s, 2),
                "negativity_trajectory": exact.post_cycle_bath_entanglement_negativity.tolist(),
            }

            # Three-tangle (only for N=3)
            if exact.post_cycle_three_tangle is not None:
                record["three_tangle_trajectory"] = exact.post_cycle_three_tangle.tolist()
                print(f"  seed={seed}: τ_max={np.nanmax(exact.post_cycle_three_tangle):.4f}, "
                      f"time={runtime_s:.2f}s")
            else:
                print(f"  seed={seed}: time={runtime_s:.2f}s")

            # Min bipartite negativity
            if exact.post_cycle_min_bipartite_negativity is not None:
                record["min_bipartite_negativity_trajectory"] = \
                    exact.post_cycle_min_bipartite_negativity.tolist()

            records.append(record)

    out_data = {
        "study": "multipartite-entanglement",
        "description": "Three-tangle (N=3) and min bipartite negativity (N=3,4)",
        "n_cycles": n_cycles,
        "n_seeds": n_seeds,
        "records": records,
    }

    out_path = DOCS / "multipartite-entanglement.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)
        f.write("\n")

    print(f"\nSaved {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()
