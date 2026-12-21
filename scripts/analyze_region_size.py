from pathlib import Path
from PIL import Image
import numpy as np
import json
import re

# Paths
mask_dir = Path("../DetectiveSAM/datasets/cocoglide_renamed/mask")
summary_path = Path(
    "../DetectiveSAM/outputs/cocoglide_renamed_eval/summary.json"
)

# Load DetectiveSAM evaluation results
with open(summary_path) as f:
    results = json.load(f)


def extract_id(name):
    """Extract COCO image ID from filename."""
    match = re.search(r"_(\d+)(?:_up)?$", Path(name).stem)

    if match is None:
        raise ValueError(f"Cannot extract ID from {name}")

    return match.group(1)


# Index evaluation results by COCO ID
scores = {}

for sample in results["samples"]:
    image_id = extract_id(sample["name"])

    if image_id in scores:
        raise ValueError(f"Duplicate COCO ID: {image_id}")

    scores[image_id] = sample


# Store results by edited-region size
groups = {
    "Small (<5%)": [],
    "Medium (5-25%)": [],
    "Large (>=25%)": []
}

for mask_path in sorted(mask_dir.glob("*.png")):

    # Load ground-truth mask
    mask = np.array(Image.open(mask_path).convert("L"))

    edited_fraction = np.mean(mask == 255)

    # Determine size group
    if edited_fraction < 0.05:
        group = "Small (<5%)"

    elif edited_fraction < 0.25:
        group = "Medium (5-25%)"

    else:
        group = "Large (>=25%)"

    # Match mask to evaluation results
    image_id = extract_id(mask_path.name)

    if image_id not in scores:
        raise ValueError(
            f"Missing DetectiveSAM result for {mask_path.name}"
        )

    sample = scores[image_id]

    groups[group].append({
        "iou": sample["iou"],
        "f1": sample["f1"],
        "edited_fraction": edited_fraction
    })


# Print results
print("\n===== EDITED-REGION SIZE ANALYSIS =====")

total = 0

for group_name, samples in groups.items():

    count = len(samples)
    total += count

    if count == 0:
        print(f"\n{group_name}: No images")
        continue

    # Calculate mean metrics for this group
    mean_iou = np.mean([s["iou"] for s in samples])
    mean_f1 = np.mean([s["f1"] for s in samples])
    mean_fraction = np.mean(
        [s["edited_fraction"] for s in samples]
    )

    print(f"\n{group_name}")
    print(f"Images: {count}")
    print(f"Mean edited fraction: {mean_fraction:.2%}")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Mean F1: {mean_f1:.4f}")


# Verify that all 512 images were analyzed
print(f"\nTotal images analyzed: {total}")

if total != results["summary"]["num_samples_with_gt"]:
    raise ValueError(
        "Number of analyzed images does not match evaluation summary"
    )