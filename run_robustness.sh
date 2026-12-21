#!/usr/bin/env bash

set -euo pipefail

# Locate repositories
REPLICATION_DIR="$(cd "$(dirname "$0")" && pwd)"
DETECTIVESAM_DIR="$(cd "$REPLICATION_DIR/../DetectiveSAM" && pwd)"

# Python environment
PYTHON="$DETECTIVESAM_DIR/.venv/bin/python"

# Make DetectiveSAM importable
export PYTHONPATH="$DETECTIVESAM_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Dataset paths
ORIGINAL_DATASET="$DETECTIVESAM_DIR/datasets/cocoglide_renamed"
TEMP_DATASET="$DETECTIVESAM_DIR/datasets/robustness_temp"
OUTPUT_ROOT="$DETECTIVESAM_DIR/outputs/robustness"

# Verify environment and dataset
if [ ! -x "$PYTHON" ]; then
    echo "ERROR: Python environment not found."
    exit 1
fi

if [ ! -d "$ORIGINAL_DATASET/target" ]; then
    echo "ERROR: CocoGlide dataset not found."
    exit 1
fi

mkdir -p "$OUTPUT_ROOT"

# Only remove the dedicated temporary dataset
cleanup() {
    if [ -d "$TEMP_DATASET" ]; then
        echo "Removing temporary robustness dataset..."
        rm -rf -- "$TEMP_DATASET"
    fi
}

# Clean up on normal exit or error
trap cleanup EXIT

# Run one robustness experiment
run_experiment() {
    local type="$1"
    local value="$2"
    local name="${type}_${value}"
    local output_dir="$OUTPUT_ROOT/$name"

    echo "================================"
    echo "Experiment: $name"
    echo "================================"

    # Remove temporary data from a previous condition
    cleanup

    # Prepare transformed images
    echo "[1/3] Preparing transformed images..."

    cd "$REPLICATION_DIR"

    "$PYTHON" scripts/prepare_robustness.py \
        --type "$type" \
        --value "$value" \
        --input "$ORIGINAL_DATASET" \
        --output "$TEMP_DATASET"

    # Evaluate using official DetectiveSAM
    echo "[2/3] Evaluating DetectiveSAM..."

    cd "$DETECTIVESAM_DIR"

    "$PYTHON" -m detectivesam_inference.evaluate \
        --checkpoint detective_sam \
        --dataset-root "$TEMP_DATASET" \
        --output-dir "$output_dir" \
        --threshold 0.5 \
        --num-visualizations 0

    # Verify results were saved
    if [ ! -f "$output_dir/summary.json" ]; then
        echo "ERROR: Evaluation results missing for $name"
        exit 1
    fi

    echo "[3/3] Evaluation completed."

    # Remove temporary images
    cleanup

    echo "Results saved to: $output_dir/summary.json"
}

START_TIME=$(date +%s)

echo "================================"
echo "DetectiveSAM Robustness Evaluation"
echo "================================"

# JPEG re-compression
for quality in 90 60; do
    run_experiment "jpeg" "$quality"
done

# Resizing
for scale in 0.75 0.50; do
    run_experiment "resize" "$scale"
done

# Gaussian blur
for sigma in 1.5 3.0; do
    run_experiment "blur" "$sigma"
done

# Gaussian noise
for sigma in 10 20; do
    run_experiment "noise" "$sigma"
done

# Prediction threshold sensitivity
for threshold in 0.3 0.5 0.7; do
    echo "Evaluating prediction threshold: $threshold"

    cd "$DETECTIVESAM_DIR"

    "$PYTHON" -m detectivesam_inference.evaluate \
        --checkpoint detective_sam \
        --dataset-root "$ORIGINAL_DATASET" \
        --output-dir "$OUTPUT_ROOT/threshold_${threshold}" \
        --threshold "$threshold" \
        --num-visualizations 0
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================"
echo "Robustness evaluation completed!"
echo "Total runtime: ${ELAPSED} seconds"
echo "================================"
