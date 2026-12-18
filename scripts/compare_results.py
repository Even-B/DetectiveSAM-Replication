import json
import re
from pathlib import Path

# Load DetectiveSAM evaluation results
with open("outputs/cocoglide_renamed_eval/summary.json") as f:
    detective_results = json.load(f)

# Load baseline test filenames
with open("baseline_test_images.txt") as f:
    test_names = [line.strip() for line in f if line.strip()]

# 
def extract_id(name):
    """Extract COCO image ID from filename."""
    stem = Path(name).stem
    match = re.search(r"_(\d+)(?:_up)?$", stem)

    if match is None:
        raise ValueError(f"Cannot extract COCO ID from {name}")

    return match.group(1)


# Index DetectiveSAM results by COCO ID
detective_by_id = {}

for sample in detective_results["samples"]:
    image_id = extract_id(sample["name"])

    if image_id in detective_by_id:
        raise ValueError(f"Duplicate COCO ID: {image_id}")

    detective_by_id[image_id] = sample

# Collect results for baseline test images
matched = []

for name in test_names:
    image_id = extract_id(name)

    if image_id not in detective_by_id:
        raise ValueError(f"Missing DetectiveSAM result for {name}")

    matched.append(detective_by_id[image_id])

# Calculate mean scores
mean_iou = sum(s["iou"] for s in matched) / len(matched)
mean_f1 = sum(s["f1"] for s in matched) / len(matched)

print(f"Matched test images: {len(matched)}")
print(f"DetectiveSAM Mean IoU: {mean_iou:.4f}")
print(f"DetectiveSAM Mean F1:  {mean_f1:.4f}")
