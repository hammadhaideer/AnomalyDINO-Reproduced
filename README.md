# AnomalyDINO-Reproduced: AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2

**Reproduction** of the paper [AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2](https://openaccess.thecvf.com/content/WACV2025/html/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.html) (WACV 2025). This is **not** the official implementation. It is a fork of the authors' code ([dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO), Apache-2.0, commit `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`) plus a reproduction layer, released under the same licence. The authors' code files are unchanged; their README is kept as [README_original.md](README_original.md).

## Introduction
AnomalyDINO detects anomalies from a few normal reference images without any training. Patch features of a frozen DINOv2 ViT-S/14 are stored in a memory bank (references are also rotated), background patches are removed with a PCA-based mask, and each test patch is scored by the cosine distance to its nearest reference patch. The image score is the mean of the highest 1% of patch distances.

In this reproduction the 1-, 2- and 4-shot settings of the paper's Tables 2 and 3 are re-run on MVTec AD and VisA at both resolutions (448 and 672) with three seeds. Status: **reproduced in the 6 of 12 settings finished so far** (all values within 0.15 points of the paper); the other settings are listed as open and are added when their three seeds are finished. Details: [reproduction/REPRODUCTION.md](reproduction/REPRODUCTION.md).

## Results
Mean and standard deviation over three seeds, in %. Paper: Table 2 (MVTec AD) and Table 3 (VisA).

| Dataset | Resolution | Metric | Shots | Paper | Reproduced | Diff |
|---|---|---|---|---|---|---|
| MVTec AD | 448 | I-AUROC | 1 | 96.5±0.4 | 96.52±0.40 | +0.02 |
| MVTec AD | 448 | I-F1max | 1 | 96.0±0.2 | 95.96±0.22 | -0.04 |
| MVTec AD | 448 | I-AP | 1 | 98.1±0.3 | 98.14±0.25 | +0.04 |
| MVTec AD | 448 | P-AUROC | 1 | 96.3±0.1 | 96.26±0.14 | -0.04 |
| MVTec AD | 448 | P-F1max | 1 | 57.9±0.8 | 57.94±0.78 | +0.04 |
| MVTec AD | 448 | PRO | 1 | 91.7±0.1 | 91.72±0.06 | +0.02 |
| MVTec AD | 448 | I-AUROC | 2 | 96.7±0.8 | 96.73±0.82 | +0.03 |
| MVTec AD | 448 | I-F1max | 2 | 96.5±0.4 | 96.46±0.43 | -0.04 |
| MVTec AD | 448 | I-AP | 2 | 98.1±0.7 | 98.11±0.65 | +0.01 |
| MVTec AD | 448 | P-AUROC | 2 | 96.5±0.2 | 96.45±0.23 | -0.05 |
| MVTec AD | 448 | P-F1max | 2 | 58.5±0.5 | 58.52±0.51 | +0.02 |
| MVTec AD | 448 | PRO | 2 | 92.0±0.2 | 92.02±0.22 | +0.02 |
| MVTec AD | 672 | I-AUROC | 4 | 97.7±0.2 | 97.68±0.20 | -0.02 |
| MVTec AD | 672 | I-F1max | 4 | 96.6±0.0 | 96.61±0.03 | +0.01 |
| MVTec AD | 672 | I-AP | 4 | 98.7±0.1 | 98.67±0.13 | -0.03 |
| MVTec AD | 672 | P-AUROC | 4 | 97.2±0.1 | 97.21±0.08 | +0.01 |
| MVTec AD | 672 | P-F1max | 4 | 61.8±0.1 | 61.80±0.14 | +0.00 |
| MVTec AD | 672 | PRO | 4 | 93.4±0.1 | 93.41±0.08 | +0.01 |
| VisA | 448 | I-AUROC | 1 | 85.6±1.5 | 85.65±1.49 | +0.05 |
| VisA | 448 | I-F1max | 1 | 83.1±1.1 | 83.14±1.11 | +0.04 |
| VisA | 448 | I-AP | 1 | 86.6±1.3 | 86.60±1.34 | +0.00 |
| VisA | 448 | P-AUROC | 1 | 97.5±0.1 | 97.38±0.12 | -0.12 |
| VisA | 448 | P-F1max | 1 | 41.9±0.5 | 41.92±0.53 | +0.02 |
| VisA | 448 | PRO | 1 | 90.7±0.5 | 90.67±0.50 | -0.03 |
| VisA | 448 | I-AUROC | 2 | 88.3±1.8 | 88.31±1.73 | +0.01 |
| VisA | 448 | I-F1max | 2 | 84.8±1.2 | 84.85±1.22 | +0.05 |
| VisA | 448 | I-AP | 2 | 89.2±1.3 | 89.23±1.26 | +0.03 |
| VisA | 448 | P-AUROC | 2 | 97.8±0.1 | 97.66±0.06 | -0.14 |
| VisA | 448 | P-F1max | 2 | 44.2±0.3 | 44.17±0.28 | -0.03 |
| VisA | 448 | PRO | 2 | 91.7±0.5 | 91.68±0.45 | -0.02 |
| VisA | 672 | I-AUROC | 4 | 92.6±0.9 | 92.50±0.92 | -0.10 |
| VisA | 672 | I-F1max | 4 | 88.8±0.9 | 88.88±0.91 | +0.08 |
| VisA | 672 | I-AP | 4 | 92.9±0.7 | 92.85±0.75 | -0.05 |
| VisA | 672 | P-AUROC | 4 | 98.2±0.0 | 98.05±0.01 | -0.15 |
| VisA | 672 | P-F1max | 4 | 49.4±0.3 | 49.35±0.30 | -0.05 |
| VisA | 672 | PRO | 4 | 94.1±0.1 | 94.02±0.14 | -0.08 |

![](figures/results.png)

## Running AnomalyDINO (reproduced)

### Environment Installation
```
git clone https://github.com/hammadhaideer/AnomalyDINO-Reproduced.git
cd AnomalyDINO-Reproduced
pip install -r reproduction/requirements.txt
```
The authors warn that OpenCV 5 rotates images slightly differently, so their pinned `opencv-python==4.11.0.86` is used.

### Prepare pretrained checkpoints
Nothing to do by hand: DINOv2 ViT-S/14 is downloaded by `torch.hub` at the first run ([SHA-256](reproduction/provenance/checkpoints.sha256)). On a machine without access to GitHub, set `DINOV2_CODE=<local copy of facebookresearch/dinov2>`.

### Prepare data
#### MVTec AD
Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).
#### VisA
Download [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) with the official `split_csv/1cls.csv`, then
```
python reproduction/scripts/prepare_visa.py --visa /path/VisA --out data/VisA_pytorch/1cls
```

### Run the test script
```
MVTEC=/path/MVTec-AD VISA=data/VisA_pytorch/1cls GPU=0 bash reproduction/scripts/run_reproduction.sh
python reproduction/scripts/parse_results.py
```
`SMOKE=1` runs one setting only. Each setting (dataset, resolution, shots, seed) is a separate process and finished ones are skipped, so the script can be restarted. As in the paper, seed 0/1/2 means the first/second/third K training images. On a shared GPU, `GPU_MEM_GB=4` limits the PyTorch memory of the process.

## Common evaluation interface
`eval_protocol.py` scores any folder of query images with K reference images:
```
python eval_protocol.py --ref_dir <ref folder> --query_dir <query folder> --out_dir <out folder> \
    --category <name> --shots 1 --seed 0 --device cuda:0 --img_size 448
```
- `--shots` must be at least 1 (few-shot method). If `--ref_dir` holds more images, K are drawn with the seed.
- `--category` selects the authors' background-masking setting for MVTec AD and VisA classes; for any other name masking is off, the authors' default for new datasets.
- `--img_size` is the smaller image edge (paper: 448 or 672).
- Queries are scored independently; labels and masks are never read.

Output listing:
```
out/
├── scores.csv      filename,image_score   (higher = more anomalous)
├── maps/<stem>.npy float16 anomaly map, size of the query image, higher = more anomalous
└── run_info.json   method, official repo + commit, checkpoint SHA-256, image size, shots, seed, torch/cuda versions, wall-clock time
```
Pixel maps: **yes**. Tests: `python reproduction/tests/smoke_test.py --mvtec <MVTec AD root>` (1 category, 2 reference images, 10 queries, finite scores, anomalous > normal on average, same seed twice gives identical scores), log in [logs/smoke_test.log](logs/smoke_test.log). The authors' own unit tests (`pytest tests`) pass as well: [logs/authors_unit_tests.log](logs/authors_unit_tests.log).

## Citation:
If you found AnomalyDINO useful, please cite the original paper (this repository only reproduces it):
```
@inproceedings{damm2025anomalydino,
  title={AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2},
  author={Damm, Simon and Laszkiewicz, Mike and Lederer, Johannes and Fischer, Asja},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2025}
}
```

## Acknowledgement
All credit for the method and code goes to the authors of AnomalyDINO ([dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO)).
