#!/bin/bash
# Create conda environment "quickatlas" for QuickAtlas

set -e
echo "=== Creating conda environment 'quickatlas' ==="

conda create -n quickatlas python=3.11 -y

echo "=== Installing dependencies ==="
conda run -n quickatlas pip install -r requirements.txt

echo ""
echo "=== Done! Run with: ./run.sh ==="
