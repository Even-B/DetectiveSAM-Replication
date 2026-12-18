from pathlib import Path
from PIL import Image
import cv2
import numpy as np

from detectivesam_inference.dataset import create_combined_mask

mask_dir = Path("datasets/cocoglide_renamed/mask")

total = 0
matching = 0
different = 0

for mask_path in sorted(mask_dir.glob("*.png")):

    # DetectiveSAM preprocessing
    pil_mask = Image.open(mask_path)
    detective_mask = create_combined_mask(
        np.array(pil_mask)
    )

    # Logistic regression preprocessing
    cv_mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    baseline_mask = (cv_mask > 127).astype(np.uint8)

    total += 1

    if (
        detective_mask.shape == baseline_mask.shape
        and np.array_equal(detective_mask, baseline_mask)
    ):
        matching += 1
    else:
        different += 1
        print(f"Different mask: {mask_path.name}")

print()
print(f"Total masks: {total}")
print(f"Matching masks: {matching}")
print(f"Different masks: {different}")
