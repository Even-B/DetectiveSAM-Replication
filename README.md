# DetectiveSAM Reproduction on CocoGlide
Reproduction of the released DetectiveSAM checkpoint on CocoGlide (512 GLIDE-inpainted COCO images), with a simple per-pixel logistic regression baseline on noise residuals. The project uses the authors' evaluation code without modifying it and runs the experiment through one command after setup.

# Results:
CocoGlide evaluation:
| Model | Evaluation images  | Mean IoU  | Mean F1 |
| ------- | --- | --- | --- |
| DetectiveSAM, released checkpoint | 512 | 0.4446 | 0.5386 |
| DetectiveSAM, matched held-out subset | 103 | 0.4485 | 0.5421 |
| Noise-residual | 103 | 0.2415+-0.0003 | 0.3498 +- 0.0005 |

The same 103 images for both methods. The baseline was trained on the other 409 images. Its reported standard deviations reflect different training-pixel samples with a fixed image split, not different test splits. These are per-image mean IoU and F1 scores, not pooled pixel-level scores.


MagicBrush evaluation:
| Model | Evaluation images  | Mean IoU | 95% IoU CI | Mean F1 | 95% F1 CI |
| ------- | --- | --- | --- | --- | --- |
| DetectiveSAM, released checkpoint | 1053 | 0.4095 | [0.3938, 0.4256] | 0.5288 | [0.5121, 0.5454] |


Robustness against image perturbations:
| Perturbations | Setting  | Mean IoU | Mean F1 | 
| ------- | --- | --- | --- | 
| Clean | None | 0.4446 | 0.5386 |
| JPEG | QUality 90 | 0.3837 | 0.4691 |
| JPEG | Quality 60 | 0.3563 | 0.4419 |
| Rezie 75 | 75% | 0.3903 | 0.4894 |
| Rezie 50 | 50% | 0.3515 | 0.4480 |
| Blur | 1.5 | 0.3378 | 0.4321 |
| Blur | 3.0 | 0.3007 | 0.3944 |
| Noise | 10 | 0.2202 | 0.2848 |
| Noise | 20 | 0.2397 | 0.3178 |


Prediction-mask treshold results:
| Threshold | Mean IoU | Mean F1 | 
| ------- | --- | --- | 
| 0.3 | 0.4454 | 0.5496 |
| 0.5 | 0.4446 | 0.5386 |
| 0.7 | 0.3956 | 0.4324 |


Edited-region size results:
| Edited-region size | Images | Mean edited fraction | Mean IoU | Mean F1 | 
| ------- | --- | --- | --- | --- |
| Small(<5%) | 93 | 3.48% | 0.1682 | 0.2324 |
| Medium(5-25%) | 222 | 12.44% | 0.3876 | 0.4937 |
| Small(<5%) | 197 | 49.88% | 0.6396 | 0.7338 |

93/512=0.18, 222/512=0.43, 197/512=0.38

18% of images had a small edited region.
43% of images had a medium sized edited region.
38% of images had a large sized edited region.
(roughly, togheter they filled the missing 1%)




# Repository layout
```text
DetectiveSAM-Replication/
├── run.sh
├── run_robustness.sh
├── requirements.txt
├── README.md
└── scripts/
    ├── rename_cocoglide.py
    ├── bootstrap_ci.py
    ├── download_magicbrush.py
    ├── prepare_robustness.py
    ├── analyze_region_size.py
    ├── inspect_magicbrush.py
    ├── prepare_magicbrush.py
    ├── verify_masks.py
    ├── baseline_logistic.py
    └── compare_results.py
```
The official model repository is kept separate and unmodified. This project's current `run.sh` expects these sibling directories:
```text
parent-directory/
├── DetectiveSAM/                # Official repository, checkpoint, .venv, datasets
│   ├── detectivesam_inference/
│   ├── checkpoints/
│   ├── datasets/cocoglide/
|   ├── datasets/magicbrush/
│   └── .venv/
└── DetectiveSAM-Replication/    # This repository
    ├── run.sh
    ├── run_robustness.sh
    └── scripts/
```

# Prerequisites and installation
- Linux with Bash and Python 3.11 (the successful run used Python 3.11.18).
- Official [DetectiveSAM](https://huggingface.co/Gertlek/DetectiveSAM) release, including the bundled checkpoint and SAM2 configuration/weights. Install Git LFS before cloning if needed.
- CocoGlide dataset with source images, GLIDE-edited target images, and ground-truth masks. (Not included in this repository, get at: [trufor github](https://github.com/grip-unina/TruFor).
- MagicBrush dataset consisting of 1053 images (30 GB) (Not included in this repository, get at: [Huggingface-MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush))
- A CUDA-capable GPU is recommended for DetectiveSAM inference. The baseline uses scikit-learn on CPU.


From the parent directory:
```bash
# Install Git LFS first if it is not installed
git lfs install
git clone https://huggingface.co/Gertlek/DetectiveSAM

cd DetectiveSAM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Clone or place this replication repository next to (alongside) `DetectiveSAM`
python -m pip install -r ../DetectiveSAM-Replication/requirements.txt
```
For exact reproducibility, utilize PyTorch 2.7.1+cu126 and scikit-learn 1.9.1.

# Dataset layout
Place the original CocoGlide files in the official repository as:
```text
DetectiveSAM/datasets/cocoglide/
├── real/   # e.g. dining table_100582.png
├── fake/   # e.g. glide_inpainting_val2017_100582_up.png
└── mask/     # e.g. dining table_100582_mask.png
```

MagicBrush is done automatically

Preparation script will copy the images to `DetectiveSAM/datasets/cocoglide_renamed/`, match them using their shared numeric COCO ID, rename the images to match the naming of the real images. The folders will be renamed to work with DetectiveSAM. Matching name is required, and real, fake and mask, needs to be source, target and mask.

# One-command reproduction
```bash
cd DetectiveSAM-Replication/
chmod +x run_robustness.sh
chmod +x run.sh
./run.sh
```

The script uses `../DetectiveSAM/.venv/bin/python` directly to automatically activate a virtual environment. It does the following:
1. Prepare the images for use.
2. Verifies that the official `create_combined_mask()` and baseline grayscale-threshold mask preprocessing agree.
3. Evaluates the released `detective_sam` checkpoint with `python -m detectivesam_inference.evaluate`.
4. Train and evaluate the noise-residual logistic regression baseline for three fixed seeds.
5. Match the held-out image IDs and compare mean IoU and F1 on the same 103 images.
The official evaluation writes `DetectiveSAM/outputs/cocoglide_renamed_eval/summary.json`. The baseline writes `baseline_test_images.txt` to the working directory used by `run.sh`; `compare_results.py` uses it to select the same 103 images from the official per-image results.
6. MagicBrush dataset is downloaded and prepared, if not already prepared.
7. Evalutes the released `detective_sam` checkpoint with `python -m detectivesam_inference.evaluate`.
8. Calculates the 95% bootstrap confidence intervals 

# Observed successful run:
512/512 images evaluated, 512/512 masks matched, and all five steps completed in 57-70 seconds. This includes: preparation, verification, model inference, baseline training/evaluation, and comparison.


# Tools and versions:
- Python: 3.11.18
- PyTorch: 2.7.1+cu126
- scikit-learn: 1.9.1
- CUDA available: Yes
- GPU model: NVIDIA GeForce RTX 4060 Ti
- VRAM: 8188 MiB
- CPU model: 12th Gen Intel(R) Core(TM) i5-12600KF
- SSD with 100 GB free space