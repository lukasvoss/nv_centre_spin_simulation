#!/bin/bash
# Run N=12 exact computation overnight (est. 2-8 hours total)
# Usage: nohup bash scripts/run_n12_overnight.sh &
#
# With 2 seeds: ~2-4 hours
# With 4 seeds: ~4-8 hours

cd "$(dirname "$0")/.."

echo "Starting N=12 computation at $(date)"
echo "Working directory: $(pwd)"
echo ""

# Run with 4 seeds (change to --seeds 2 if you want faster)
python3 scripts/run_large_bath_n11_n12.py \
    --n-bath 12 \
    --seeds 4 \
    --n-cycles 12 \
    2>&1 | tee logs/n12_overnight_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "N=12 computation finished at $(date)"

# Regenerate scaling figure with new data
echo "Regenerating scaling figure..."
python3 scripts/generate_scaling_figure.py

echo "Done."
