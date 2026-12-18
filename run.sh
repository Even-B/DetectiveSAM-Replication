#!/usr/bin/env bash

set -euo pipefail

# Locate both repositories
REPLICATION_DIR="$(cd "$(dirname "$0")" && pwd)"
DETECTIVESAM_DIR="$(cd "$REPLICATION_DIR/../DetectiveSAM" && pwd)"

# Use the official DetectiveSAM environment
PYTHON="$DETECTIVESAM_DIR/.venv/bin/python"

# Check if environment is available
if [ ! -x "$PYTHON" ]; then
    echo "ERROR: DetectiveSAM virtual environment not found."
    echo "Please follow the installation instructions in README.md."
    exit 1
fi

echo "Python version:"
"$PYTHON" --version

echo "PyTorch version and CUDA availability:"
"$PYTHON" -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"

echo "scikit-learn version:"
"$PYTHON" -c "import sklearn; print('scikit-learn:', sklearn.__version__)"

# Make DetectiveSAM importable
export PYTHONPATH="$DETECTIVESAM_DIR:$REPLICATION_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Run from the official DetectiveSAM directory
cd "$DETECTIVESAM_DIR"

# Make the official package and replication scripts importable
export PYTHONPATH="$DETECTIVESAM_DIR:$REPLICATION_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Keep existing dataset and output paths working
cd "$DETECTIVESAM_DIR"

START_TIME=$(date +%s)

echo "================================"
echo "DetectiveSAM Reproduction"
echo "================================"

echo "[1/5] Preparing CocoGlide dataset..."
"$PYTHON" "$REPLICATION_DIR/scripts/rename_cocoglide.py"

echo "[2/5] Verifying ground-truth masks..."
"$PYTHON" "$REPLICATION_DIR/scripts/verify_masks.py"

echo "[3/5] Evaluating DetectiveSAM..."
"$PYTHON" -m detectivesam_inference.evaluate \
    --checkpoint detective_sam \
    --dataset-root datasets/cocoglide_renamed \
    --output-dir outputs/cocoglide_renamed_eval \
    --num-visualizations 5

echo "[4/5] Running logistic regression baseline..."
"$PYTHON" "$REPLICATION_DIR/scripts/baseline_logistic.py"

echo "[5/5] Comparing models..."
"$PYTHON" "$REPLICATION_DIR/scripts/compare_results.py"

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "================================"
echo "Reproduction completed!"
echo "Total elapsed time: ${ELAPSED} seconds"
echo "================================"
