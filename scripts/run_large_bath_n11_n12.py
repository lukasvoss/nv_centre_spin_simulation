#!/usr/bin/env python3
"""Compute exact nonequilibrium cycle data for N=11 and N=12 bath spins.

Uses the same parameters as the N=8/10 runs in docs/large-bath-exact.json.
Results are appended to docs/large-bath-exact.json.

Usage:
    python3 -m scripts.run_large_bath_n11_n12
    python3 -m scripts.run_large_bath_n11_n12 --n-bath 11   # N=11 only
    python3 -m scripts.run_large_bath_n11_n12 --n-bath 12 --seeds 2  # N=12, 2 seeds
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from nvcentre_spin_simulation.nonequilibrium_bath_model import (
    MeasurementProtocol,
    ResetProtocol,
    build_nonequilibrium_bath_model,
)
from nvcentre_spin_simulation.nonequilibrium_cycles import (
    run_exact_nonequilibrium_cycles,
)


def main():
    parser = argparse.ArgumentParser(description="Run large-bath exact cycles")
    parser.add_argument("--n-bath", type=int, nargs="+", default=[11, 12])
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--n-cycles", type=int, default=12)
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: append to docs/large-bath-exact.json)")
    args = parser.parse_args()

    # Parameters matching N=8/10 generation
    freq_unit_hz = 1e5
    lambda_bb = 1.0
    B_z = 0.0
    r_min = 5.0
    r_max = 15.0
    dt = 1e-2
    t_max = 1.0
    sequence = "ramsey"

    new_records = []
    total_jobs = len(args.n_bath) * args.seeds

    with tqdm(total=total_jobs, desc="Overall", unit="run") as pbar_overall:
        for n_bath in args.n_bath:
            dim = 3 * (2 ** n_bath)
            print(f"\n=== N={n_bath} (dim={dim}) ===")
            for seed in range(args.seeds):
                pbar_overall.set_postfix(n_bath=n_bath, seed=seed)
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
                    n_cycles=args.n_cycles,
                    max_n_bath=max(n_bath, 12),
                )
                runtime_s = time.time() - t0

                neg = exact.post_cycle_bath_entanglement_negativity
                pol = exact.post_cycle_bath_polarization_z
                record = {
                    "n_bath": n_bath,
                    "seed": seed,
                    "runtime_s": round(runtime_s, 1),
                    "peak_negativity": float(np.max(neg)),
                    "polarization_span": float(np.max(pol) - np.min(pol)),
                    "total_negativity": float(np.sum(neg)),
                    "negativity_trajectory": neg.tolist(),
                    "polarization_trajectory": pol.tolist(),
                    "keep_probability": exact.keep_probability.tolist(),
                }
                new_records.append(record)
                pbar_overall.update(1)
                tqdm.write(f"  N={n_bath} seed={seed}: {runtime_s:.1f}s, "
                           f"peak_neg={record['peak_negativity']:.4f}, "
                           f"pol_span={record['polarization_span']:.3f}")

    # Save or append
    json_path = Path(args.output) if args.output else Path("docs/large-bath-exact.json")

    if json_path.exists() and args.output is None:
        # Append to existing file
        with open(json_path) as f:
            existing = json.load(f)
        existing["records"].extend(new_records)
        data = existing
    else:
        data = {"study": "large-bath-exact", "records": new_records}

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")

    print(f"\nSaved {len(new_records)} records to {json_path}")


if __name__ == "__main__":
    main()
