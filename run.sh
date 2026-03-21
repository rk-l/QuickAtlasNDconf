#!/bin/bash
# Launch QuickAtlas with conda "quickatlas" environment

echo "Launching QuickAtlas (v12)..."
echo ""

cd "$(dirname "$0")"

conda run -n quickatlas python main.py \
    --ccf ../ccf_data \
    "$@"
