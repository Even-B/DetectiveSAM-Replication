from pathlib import Path
import re
import shutil

# Original dataset
input_root = Path("datasets/cocoglide")

# Folder where the renamed datasets with matching filenames is placed
output_root = Path("datasets/cocoglide_renamed")

source_dir = input_root / "source"
target_dir = input_root / "target"
mask_dir = input_root / "mask"

# Create output folders
for folder in ["source", "target", "mask"]:
    (output_root / folder).mkdir(parents=True, exist_ok=True)

# Extract the matching COCO image ID
def extract_id(filename):
    """Extract COCO image ID from filename."""
    match = re.search(r"_(\d+)(?:_up|_mask)?$", Path(filename).stem)
    return match.group(1) if match else None


def index_images(directory):
    """Create a dictionary mapping COCO IDs to image paths."""
    images = {}

    for path in directory.iterdir():
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue

        image_id = extract_id(path.name)

        if image_id is None:
            continue

        if image_id in images:
            raise ValueError(f"Duplicate COCO ID: {image_id}")

        images[image_id] = path

    return images


# Find corresponding images using COCO IDs
sources = index_images(source_dir)
targets = index_images(target_dir)
masks = index_images(mask_dir)

# Verify all target images have matching source and mask
for image_id in targets:
    if image_id not in sources:
        raise FileNotFoundError(f"Missing source for ID {image_id}")

    if image_id not in masks:
        raise FileNotFoundError(f"Missing mask for ID {image_id}")

# Copy files with matching filenames
for image_id, target_path in targets.items():
    source_path = sources[image_id]
    mask_path = masks[image_id]

    # Use the original source filename
    new_name = source_path.name

    shutil.copy2(
        source_path,
        output_root / "source" / new_name
    )

    shutil.copy2(
        target_path,
        output_root / "target" / new_name
    )

    shutil.copy2(
        mask_path,
        output_root / "mask" / new_name
    )

print(f"Successfully prepared {len(targets)} image triplets.")
print(f"Saved to: {output_root}")
