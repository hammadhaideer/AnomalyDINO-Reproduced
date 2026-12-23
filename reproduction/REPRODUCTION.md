# AnomalyDINO (WACV 2025) - reproduction report

Independent reproduction. Paper: Damm, Laszkiewicz, Lederer, Fischer, *AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2*, WACV 2025 ([proceedings page](https://openaccess.thecvf.com/content/WACV2025/html/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.html)). Official code: [dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO), Apache-2.0, commit `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`.

## What was run
The authors' unmodified `run_anomalydino.py` with frozen DINOv2 ViT-S/14 and the 'agnostic' preprocessing of the paper. The method has no training. Seed 0, 1, 2 means the first, second and third block of K training images, as in the authors' code. Planned are 1, 2 and 4 shots at 448 and 672 pixels on MVTec AD and VisA (12 settings, 36 runs).

**Finished so far: 6 of 12 settings** (all three seeds each): 1-shot and 2-shot at 448, and 4-shot at 672, on both datasets. Still open: 4-shot at 448, and 1-shot and 2-shot at 672. Single seeds of open settings are in `results/metrics/` but enter no table. `results/commands.txt` lists all started runs, including runs that were stopped before the end because the shared GPU was needed; those have no metrics file.

## Results (paper Table 2 for MVTec AD, Table 3 for VisA; mean and standard deviation over three seeds, in %)
The table is in the README and in [tables/summary.csv](tables/summary.csv).
- **Reproduced.** All 36 values of the six finished settings are within 0.15 points of the paper, and the standard deviations agree to within 0.1.
- The largest differences are the three VisA pixel AUROC values (-0.12, -0.14, -0.15). All other values are within 0.10.

![](../figures/results.png)

## Gaps
VisA pixel AUROC is slightly lower in every finished setting, while pixel F1-max and PRO on the same maps are within 0.08. The cause was not investigated. Everything else is at the level of rounding.

## Deviations from the authors' setup (all listed)
1. **Fixed random state.** The PCA of the background masking uses a randomised solver that the released code never seeds; `shims.py` seeds NumPy, so that a run can be repeated exactly.
2. **DINOv2 code from a local copy.** The GPU machine cannot reach GitHub, so `torch.hub` loads the same DINOv2 code (commit `e1277af`) from disk. The weights are the official ones ([SHA-256](provenance/checkpoints.sha256)).
3. **VisA preparation.** `scripts/prepare_visa.py` arranges VisA with its official 1-class split; images are links, masks are binarised to 0/255.
4. **Environment.** `requirements.txt` and `provenance/pip_freeze.txt`; OpenCV is the authors' pinned 4.11.0.86.
5. **Memory limit** for the shared GPU; it does not change any result.
6. **Not reproduced:** 8 and 16 shots, the full-shot and batched zero-shot settings, larger DINOv2 models, and the ablations.

Nothing was tuned, and no test label was used to choose a setting.

## What I learned
- The method is exactly repeatable from the released code: not only the means but also the spread over seeds is recovered.
- The dataset averages hide how much a single class depends on its reference image. With one shot at 448, image AUROC of VisA `pcb4` varies by 26 points between the three seeds and MVTec AD `capsule` by 12, while the dataset means vary by a standard deviation of only 1.5 and 0.4.
- More shots and a higher resolution help the hard dataset most: VisA image AUROC rises from 85.65 (1-shot, 448) to 92.50 (4-shot, 672), MVTec AD from 96.52 to 97.68.

## Limitations I observed
- **Masking is chosen per class by hand.** For MVTec AD, `src/utils.py` (lines 129-144) lists which classes get background masking; for VisA it is on for all classes. A new dataset gets none unless the user decides.
- **Small objects in many copies stay hard.** VisA `macaroni2` reaches only 60.2 (1-shot, 448) to 69.4 (4-shot, 672) image AUROC.
- **Wrong position is not detected well.** MVTec AD `transistor` has the lowest PRO in every finished setting (64.4 to 70.6). The nearest-neighbour search ignores where a patch lies in the image, which fits its misplaced parts, though this was not tested separately.
- **No pixel AP** is reported by the paper or its code, so the maps can only be compared by AUROC, F1-max and PRO.
